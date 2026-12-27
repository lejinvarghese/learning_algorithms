#!/usr/bin/env python3
"""Small, repeatable RunPod REST client for this repository.

The helper deliberately uses the pod exec API rather than SSH. Credentials are
read from RUNPOD_API_KEY in the environment (vision/.env is loaded when run
from this checkout) and are never written to the pod archive.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

try:
    from runpod.api.rest import run_rest_request
    from runpod.error import RateLimitError
except ImportError as exc:  # pragma: no cover - exercised by setup, not tests
    raise SystemExit("Install the local helper dependency with: pip install runpod python-dotenv") from exc


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def api_key() -> str:
    key = os.getenv("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("RUNPOD_API_KEY is not set")
    return key


def request(method: str, path: str, **kwargs):
    return run_rest_request(method, path, api_key=api_key(), **kwargs)


def exec_command(
    pod_id: str,
    command: list[str],
    env: dict[str, str] | None = None,
    timeout: int = 25,
    retries: int = 18,
):
    body = {"command": command, "timeoutSeconds": timeout}
    if env:
        body["env"] = env
    for attempt in range(retries):
        try:
            return request("POST", f"/v2/pods/{pod_id}/exec", json=body)
        except RateLimitError as exc:  # refused before running, so always safe to repeat
            if attempt == retries - 1:
                raise
            time.sleep(max(exc.retry_after or 0, 5))
        except Exception as exc:
            message = str(exc).lower()
            if any(marker in message for marker in ("starting", "503", "not available")) and attempt < retries - 1:
                time.sleep(10)
                continue
            raise
    raise RuntimeError("pod did not become exec-ready")


def upload(pod_id: str, local_path: Path, remote_path: str) -> None:
    encoded = base64.b64encode(local_path.read_bytes()).decode("ascii")
    pieces = [encoded[i:i + 4000] for i in range(0, len(encoded), 4000)]
    exec_command(pod_id, ["rm", "-f", remote_path + ".b64"], timeout=15)
    for offset in range(0, len(pieces), 180):
        batch = pieces[offset:offset + 180]
        code = "import sys;open(sys.argv[1],'ab').write(''.join(sys.argv[2:]).encode())"
        result = exec_command(pod_id, ["python3", "-c", code, remote_path + ".b64", *batch])
        if result.get("exitCode") != 0:
            raise RuntimeError(json.dumps(result))
    code = "import sys,base64;d=open(sys.argv[1],'rb').read();open(sys.argv[2],'wb').write(base64.b64decode(d))"
    exec_command(pod_id, ["python3", "-c", code, remote_path + ".b64", remote_path])
    result = exec_command(pod_id, ["sh", "-c", f"wc -c {remote_path}; rm -f {remote_path}.b64"], timeout=15)
    print(result.get("stdout", ""), end="")


def download(pod_id: str, remote_path: str, local_path: Path) -> None:
    result = exec_command(pod_id, ["sh", "-c", f"wc -c < '{remote_path}'"], timeout=15)
    size = int(result["stdout"].strip())
    code = (
        "import sys,base64;f=open(sys.argv[1],'rb');f.seek(int(sys.argv[2]));"
        "sys.stdout.write(base64.b64encode(f.read(700000)).decode())"
    )

    def fetch(offset: int) -> bytes:
        for attempt in range(6):
            try:
                result = exec_command(pod_id, ["python3", "-c", code, remote_path, str(offset)])
                chunk = base64.b64decode(result["stdout"])
                if len(chunk) != min(700_000, size - offset):
                    raise RuntimeError(f"incomplete chunk at {offset} of {remote_path}")
                return chunk
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(5)

    with ThreadPoolExecutor(4) as pool, local_path.open("wb") as out:
        for chunk in pool.map(fetch, range(0, size, 700_000)):  # results arrive in order
            out.write(chunk)
    print(f"Downloaded {size} bytes to {local_path}")


def parse_env(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--env requires KEY=VALUE, got {value!r}")
        key, val = value.split("=", 1)
        result[key] = val
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    create = sub.add_parser("create")
    create.add_argument("--name", default="flux2-full-pipeline-one-epoch")
    create.add_argument("--gpu", default="NVIDIA A40")
    create.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY", "ALL"])
    create.add_argument("--image", default="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
    create.add_argument("--disk", type=int, default=80)

    wait = sub.add_parser("wait")
    wait.add_argument("pod_id")
    wait.add_argument("--timeout", type=int, default=300)

    run = sub.add_parser("exec")
    run.add_argument("pod_id")
    run.add_argument("--env", action="append", default=[])
    run.add_argument("--timeout", type=int, default=25)
    run.add_argument("command", nargs=argparse.REMAINDER)

    up = sub.add_parser("upload")
    up.add_argument("pod_id")
    up.add_argument("local_path", type=Path)
    up.add_argument("remote_path")

    down = sub.add_parser("download")
    down.add_argument("pod_id")
    down.add_argument("remote_path")
    down.add_argument("local_path", type=Path)

    terminate = sub.add_parser("terminate")
    terminate.add_argument("pod_id")

    args = parser.parse_args()
    if args.action == "create":
        import runpod
        runpod.api_key = api_key()
        pod = runpod.create_pod(
            name=args.name, image_name=args.image, gpu_type_id=args.gpu,
            cloud_type=args.cloud, gpu_count=1, container_disk_in_gb=args.disk,
            min_vcpu_count=4, min_memory_in_gb=32, ports="22/tcp",
        )
        print(pod["id"])
    elif args.action == "wait":
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            try:
                result = exec_command(args.pod_id, ["echo", "ready"], timeout=10, retries=1)
                print("pod ready")
                print(result.get("stdout", ""), end="")
                return
            except Exception:
                time.sleep(10)
        raise SystemExit("Timed out waiting for pod readiness")
    elif args.action == "exec":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        result = exec_command(args.pod_id, command, parse_env(args.env), args.timeout)
        print(json.dumps(result, indent=2))
        raise SystemExit(result.get("exitCode", 0) or 0)
    elif args.action == "upload":
        upload(args.pod_id, args.local_path, args.remote_path)
    elif args.action == "download":
        download(args.pod_id, args.remote_path, args.local_path)
    elif args.action == "terminate":
        import runpod
        runpod.api_key = api_key()
        runpod.terminate_pod(args.pod_id)
        print(f"terminated {args.pod_id}")


if __name__ == "__main__":
    main()
