"""Data, checkpoint and comparison stages of the weekly pipeline. No network, GPU or models.

Run from vision/: python -m pytest tests/test_pipeline.py
"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.captioner import QwenCaptioner, build_captions  # noqa: E402
from src.config import Config  # noqa: E402
from src.evaluate import make_grid, select_checkpoints  # noqa: E402
from src.processor import DataProcessor  # noqa: E402
from src.scraper import DeviantArtScraper  # noqa: E402


@pytest.mark.parametrize("short,detailed,tags,expected", [
    ("Cyberpunk Girl", "A cyberpunk character with pink hair, exuding a sense of mystery.", [],
     ["a woman", "a woman", "A cyberpunk character with pink hair."]),
    ("Cyborg", "An armored figure in the rain.", ["cyborggirl", "samurai"],
     ["a woman", "a cyborg", "An armored figure in the rain, samurai."]),
    ("a futuristic city", "A cityscape at night.", [], ["a city", "a city", "A cityscape at night."]),
    ("A man in armor", "A figure with blonde hair. He holds a", [],
     ["a man", "a man in armor", "A figure with blonde hair."]),
])
def test_build_captions(short, detailed, tags, expected):
    assert build_captions(short, detailed, tags) == expected


class FakeDeviantArt(DeviantArtScraper):
    def __init__(self, config, ids, broken=()):
        super().__init__(config)
        self.ids, self.broken, self.downloads = ids, broken, []

    async def _fetch(self, url, params=None, auth=True, as_json=True):
        if url.endswith("collections/all"):
            if "listing" in self.broken:
                raise RuntimeError("HTTP 500")
            return {"has_more": False, "results": [
                {"deviationid": i, "title": i, "url": i, "content": {"src": f"img/{i}"}} for i in self.ids]}
        if url.endswith("deviation/metadata"):
            return {"metadata": [{"deviationid": i, "tags": [{"tag_name": "elf"}], "description": "<b>hi</b>"}
                                 for _, i in params]}
        i = url.split("/")[-1]
        if i in self.broken:
            raise RuntimeError("HTTP 404")
        self.downloads.append(i)
        return b"image"


def scrape(tmp_path, ids, broken=()):
    s = FakeDeviantArt(Config(deviantart_url="https://www.deviantart.com/me/favourites", max_images=0), ids, broken)
    count = asyncio.run(s.scrape_favorites(str(tmp_path)))
    return count, s.downloads, json.loads((tmp_path / "manifest.json").read_text())


def test_scrape_is_incremental_and_mirrors_favourites(tmp_path):
    assert scrape(tmp_path, ["a", "b"])[:2] == (2, ["a", "b"])
    count, downloads, manifest = scrape(tmp_path, ["c", "b"])  # a unfavourited, c added
    assert (count, downloads, set(manifest)) == (2, ["c"], {"c.jpg", "b.jpg"})
    assert manifest["b.jpg"]["tags"] == ["elf"] and manifest["b.jpg"]["description"] == "hi"


def test_scrape_retries_failed_downloads_and_keeps_manifest_on_api_failure(tmp_path):
    assert set(scrape(tmp_path, ["a", "b"], broken=["b"])[2]) == {"a.jpg"}
    assert scrape(tmp_path, ["a", "b"])[1] == ["b"]
    with pytest.raises(RuntimeError):
        scrape(tmp_path, ["a"], broken=["listing"])
    assert set(json.loads((tmp_path / "manifest.json").read_text())) == {"a.jpg", "b.jpg"}


def test_process_filters_blur_and_stale_images(tmp_path, monkeypatch):
    raw, train = tmp_path / "raw", tmp_path / "train"
    raw.mkdir(), train.mkdir()
    noise = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    for name in ("sharp", "unfavourited"):
        Image.fromarray(noise).save(raw / f"{name}.jpg")
    Image.new("RGB", (128, 128), "gray").save(raw / "blurred.jpg")
    (raw / "manifest.json").write_text(json.dumps({"sharp.jpg": {"tags": ["elf"]}, "blurred.jpg": {}}))
    (train / "old.jpg").write_bytes(b""), (train / "old.txt").write_text("x")

    def fake_caption(self, paths):
        self.cache = {p.name: {"short": "Woman", "detailed": "A person."} for p in paths}
    monkeypatch.setattr(QwenCaptioner, "caption_all", fake_caption)

    assert DataProcessor(Config(caption_mode="qwen")).process_directory(str(raw), str(train)) == 1
    assert sorted(p.name for p in train.iterdir()) == ["sharp.jpg", "sharp.txt"]
    assert (train / "sharp.txt").read_text().splitlines() == ["a woman", "a woman", "A person, elf."]


def test_select_checkpoints(tmp_path):
    for name in ("step_100", "step_200", "step_300", "step_1000", "final", "epoch_1"):
        (tmp_path / name).mkdir()
    assert [p.name for p in select_checkpoints(tmp_path, 3)] == ["step_200", "step_1000", "final"]
    assert len(select_checkpoints(tmp_path, 10)) == 5


def test_final_checkpoint_replaces_an_identical_last_step(tmp_path):
    for name, weights in (("step_4", b"a"), ("step_8", b"b"), ("final", b"b")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "adapter_model.safetensors").write_bytes(weights)
    assert [p.name for p in select_checkpoints(tmp_path, 3)] == ["step_4", "final"]


def test_grid_has_one_cell_per_image():
    cell = Image.new("RGB", (64, 64), "red")
    assert make_grid([[cell] * 3] * 2, ["base", "a", "b"], ["p", "q"], size=100).size == (300, 48 + 2 * 136)


def test_weekly_config_is_valid():
    config = Config.from_yaml(str(ROOT / "runpod_weekly.yaml"))
    assert config.caption_mode == "qwen" and config.save_every_n_steps and config.eval_prompts


def test_parallel_download_preserves_order(tmp_path, monkeypatch):
    import base64
    import random
    import time

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    api = pytest.importorskip("runpod_api")
    data = np.random.default_rng(0).bytes(3_000_001)

    def fake_exec(pod_id, command, **_):
        if command[0] == "sh":
            return {"stdout": f"{len(data)}\n"}
        time.sleep(random.random() / 50)
        offset = int(command[-1])
        return {"stdout": base64.b64encode(data[offset:offset + 700_000]).decode()}
    monkeypatch.setattr(api, "exec_command", fake_exec)
    api.download("pod", "/remote", tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == data


def test_download_survives_rate_limits_and_short_reads(tmp_path, monkeypatch):
    """A finished run was lost when RunPod answered one download request with a rate limit error."""
    pytest.importorskip("runpod")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import base64
    import hashlib
    import threading
    import time

    import runpod_api as api
    import runpod_full_pipeline as pipeline
    from runpod.error import RateLimitError

    data = np.random.default_rng(0).bytes(5_000_000)
    calls, lock = [], threading.Lock()

    def request(method, path, json):
        with lock:
            calls.append(1)
            n = len(calls)
        if n % 3 == 0:
            raise RateLimitError("Upstream rate limit exceeded", path, retry_after=1)
        command = json["command"]
        if command[0] == "python3":
            chunk = data[int(command[-1]):][:700_000]
            return {"stdout": base64.b64encode(chunk[:100] if n % 7 == 0 else chunk).decode()}
        if "sha256sum" in command[-1]:
            return {"stdout": hashlib.sha256(data).hexdigest() + "  file", "exitCode": 0}
        return {"stdout": str(len(data))}

    monkeypatch.setattr(api, "request", request)
    now = time.time()
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    pod = object.__new__(pipeline.Pod)
    pod.id, pod.deadline = "pod", now + 60
    pod.download("/remote/file", tmp_path / "out" / "file")
    assert (tmp_path / "out" / "file").read_bytes() == data
    assert len(calls) > 10

    # Past the time limit it stops instead of billing forever.
    pod.deadline = now - 1
    with pytest.raises(RuntimeError, match="time limit"):
        pod.download("/remote/file", tmp_path / "file")
