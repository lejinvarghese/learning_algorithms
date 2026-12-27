"""
DeviantArt favourites scraper.

Incremental: images are named by deviation id and listed in manifest.json together with
their title, tags and description. Each run downloads only new favourites, and the
manifest always mirrors the current favourites list.
"""
import asyncio
import html
import json
import logging
import os
import re
from pathlib import Path

import aiohttp

from src.config import Config

logger = logging.getLogger(__name__)

API = "https://www.deviantart.com/api/v1/oauth2"
MANIFEST = "manifest.json"
METADATA_BATCH = 40  # the API allows at most 50 ids per request
MAX_ATTEMPTS = 6


class DeviantArtScraper:
    """Mirrors a user's favourites into a directory."""

    def __init__(self, config: Config):
        self.config = config
        self.session = None
        self.access_token = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        try:
            await self._authenticate()
        except BaseException:
            await self.session.close()
            raise
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def _authenticate(self):
        data = {
            "grant_type": "client_credentials",
            "client_id": self.config.deviant_client_id,
            "client_secret": self.config.deviant_client_secret,
        }
        async with self.session.post("https://www.deviantart.com/oauth2/token", data=data) as response:
            if response.status != 200:
                raise RuntimeError(f"DeviantArt authentication failed: HTTP {response.status}")
            self.access_token = (await response.json())["access_token"]

    def _extract_username(self, url: str) -> str:
        """https://www.deviantart.com/<username>/favourites -> <username>"""
        parts = url.strip("/").split("/")
        for i, part in enumerate(parts):
            if part == "www.deviantart.com" and i + 1 < len(parts):
                return parts[i + 1]
        raise ValueError(f"Can't extract username from: {url}")

    async def _fetch(self, url: str, params=None, auth: bool = True, as_json: bool = True):
        """GET with backoff on rate limits and server errors. Raises if it never succeeds."""
        headers = {"Authorization": f"Bearer {self.access_token}"} if auth else {}
        error = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                async with self.session.get(url, headers=headers, params=params) as response:
                    if response.status == 200:
                        return await (response.json() if as_json else response.read())
                    error = f"HTTP {response.status}"
                    if response.status != 429 and response.status < 500:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                error = type(exc).__name__
            await asyncio.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"Request to {url.split('?')[0]} failed: {error}")

    async def list_favourites(self, username: str) -> list[dict]:
        """All favourites that are images, newest first, up to max_images (0 = no limit)."""
        limit = self.config.max_images
        items, offset = [], 0
        while True:
            page = await self._fetch(f"{API}/collections/all",
                                     {"username": username, "offset": offset, "limit": 24})
            results = page.get("results") or []
            items += [i for i in results if (i.get("content") or {}).get("src")]
            if limit > 0 and len(items) >= limit:
                return items[:limit]
            if not results or not page.get("has_more"):
                return items
            offset = page.get("next_offset") or offset + len(results)
            await asyncio.sleep(0.5)

    async def fetch_metadata(self, ids: list[str]) -> dict[str, dict]:
        """Tags and plain-text descriptions, keyed by deviation id."""
        out = {}
        for start in range(0, len(ids), METADATA_BATCH):
            params = [("deviationids[]", i) for i in ids[start:start + METADATA_BATCH]]
            page = await self._fetch(f"{API}/deviation/metadata", params)
            for m in page.get("metadata", []):
                text = html.unescape(re.sub(r"<[^>]+>", " ", m.get("description") or ""))
                out[m["deviationid"]] = {
                    "tags": [t["tag_name"] for t in m.get("tags") or []],
                    "description": " ".join(text.split()),
                }
            await asyncio.sleep(0.5)
        return out

    async def scrape_favorites(self, output_dir: str) -> int:
        """Bring output_dir up to date. Returns the number of images available."""
        if not self.config.deviantart_url:
            raise ValueError("deviantart_url is not configured")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / MANIFEST
        previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

        # Raises on any API failure, so a partial listing never replaces the manifest.
        items = await self.list_favourites(self._extract_username(self.config.deviantart_url))
        metadata = await self.fetch_metadata(
            [i["deviationid"] for i in items if f"{i['deviationid']}.jpg" not in previous])

        manifest, downloaded, failed = {}, 0, 0
        for item in items:
            deviation_id = item["deviationid"]
            name = f"{deviation_id}.jpg"
            path = out / name
            if not path.exists():
                try:
                    data = await self._fetch(item["content"]["src"], auth=False, as_json=False)
                except RuntimeError as exc:
                    # Left out of the manifest, so the next run tries it again.
                    logger.error(f"Skipping {item.get('title')!r}: {exc}")
                    failed += 1
                    continue
                partial = path.with_suffix(".part")
                partial.write_bytes(data)
                os.replace(partial, path)
                downloaded += 1
            manifest[name] = previous.get(name) or {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                **metadata.get(deviation_id, {"tags": [], "description": ""}),
            }

        partial = manifest_path.with_suffix(".part")
        partial.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
        os.replace(partial, manifest_path)
        logger.info(f"{len(manifest)} favourites: {downloaded} new, {failed} failed, "
                    f"{len(set(previous) - set(manifest))} no longer listed")
        return len(manifest)


async def scrape_deviantart(config: Config) -> int:
    """Convenience function to scrape DeviantArt."""
    async with DeviantArtScraper(config) as scraper:
        return await scraper.scrape_favorites(config.data_dir)
