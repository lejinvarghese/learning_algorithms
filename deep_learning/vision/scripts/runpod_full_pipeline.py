#!/usr/bin/env python3
"""End-to-end weekly run.

1. Here:       scrape new favourites, drop blurred previews, caption (free, incremental)
2. RunPod A40: train, then render base vs. checkpoints with the same prompts and seed
3. Download the comparison, the compared checkpoints and the log to runs/<date>/

The pod is terminated however the run ends. This machine must stay awake and online.

    venv/bin/python scripts/runpod_full_pipeline.py                 # the full run
    venv/bin/python scripts/runpod_full_pipeline.py --prepare-only  # step 1 only, no cost
    venv/bin/python scripts/runpod_full_pipeline.py --max-steps 4   # cheap end-to-end check
"""
import argparse
import fcntl
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import runpod_api as api  # noqa: E402  (also loads .env)
from src.config import Config  # noqa: E402

IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
REMOTE = "/workspace/vision"
CODE = ["src", "main.py", "scripts/runpod_setup.sh"]
CHUNK = 24 * 1024 * 1024
START = time.time()


def log(message: str) -> None:
    print(f"[{(time.time() - START) / 60:6.1f}m] {message}", flush=True)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Pod:
    def __init__(self, gpu: str, deadline: float):
        import runpod
        runpod.api_key = api.api_key()
        self.runpod, self.deadline = runpod, deadline
        self.id = runpod.create_pod(
            name="flux2-weekly", image_name=IMAGE, gpu_type_id=gpu, cloud_type="SECURE", gpu_count=1,
            container_disk_in_gb=80, min_vcpu_count=4, min_memory_in_gb=32, ports="22/tcp")["id"]
        log(f"pod {self.id} created")

    def terminate(self) -> None:
        for _ in range(10):
            try:
                self.runpod.terminate_pod(self.id)
                log(f"pod {self.id} terminated")
                return
            except Exception as exc:
                log(f"terminate failed ({type(exc).__name__}), retrying")
                time.sleep(15)
        log(f"COULD NOT TERMINATE POD {self.id}: stop it in the RunPod console, it is still billing")

    def check_deadline(self) -> None:
        if time.time() > self.deadline:
            raise RuntimeError("time limit reached")

    def sh(self, command: str, env: dict | None = None, check: bool = True) -> str:
        for attempt in range(6):
            try:
                result = api.exec_command(self.id, ["sh", "-c", command], env)
                break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(10)
        if check and result.get("exitCode"):
            raise RuntimeError(f"command failed on pod: {result.get('stderr', '')[-500:]}")
        return result.get("stdout", "").strip()

    def wait_ready(self) -> None:
        limit = time.time() + 900
        while time.time() < limit:
            try:
                api.exec_command(self.id, ["true"], timeout=10, retries=1)
                return
            except Exception:
                time.sleep(10)
        raise RuntimeError("pod did not become ready within 15 minutes")

    def start(self, name: str, command: str, env: dict | None = None) -> None:
        log(f"{name}: started")
        self.sh(f"mkdir -p {REMOTE}; cd {REMOTE}; rm -f /workspace/{name}.rc; "
                f"nohup sh -c '({command}) > /workspace/{name}.log 2>&1; echo $? > /workspace/{name}.rc' "
                f">/dev/null 2>&1 &", env)

    def wait(self, name: str) -> None:
        reported = time.time()
        while True:
            self.check_deadline()
            code = self.sh(f"cat /workspace/{name}.rc 2>/dev/null", check=False)
            if code == "0":
                log(f"{name}: done")
                return
            tail = f"tail -c {{}} /workspace/{name}.log | tr '\\r' '\\n'"
            if code:
                raise RuntimeError(f"{name} failed (exit {code}):\n{self.sh(tail.format(4000), check=False)}")
            if time.time() - reported > 300:
                reported = time.time()
                log(f"{name}: {self.sh(tail.format(200) + ' | tail -1', check=False)}")
            time.sleep(20)

    def upload(self, local: Path, remote: str) -> None:
        """Upload in parallel parts and verify the checksum."""
        with tempfile.TemporaryDirectory() as tmp, local.open("rb") as f:
            parts = []
            while chunk := f.read(CHUNK):
                part = Path(tmp) / f"{len(parts):04d}"
                part.write_bytes(chunk)
                parts.append(part)
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda p: api.upload(self.id, p, f"{remote}.{p.name}"), parts))
        self.sh(f"cat {remote}.[0-9]* > {remote} && rm {remote}.[0-9]*")
        if self.sh(f"sha256sum {remote}").split()[0] != sha256(local):
            raise RuntimeError("upload was corrupted")

    def download(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        while True:  # the pod holds the only copy, so keep trying until the time limit
            self.check_deadline()
            try:
                api.download(self.id, remote, local)
                if self.sh(f"sha256sum '{remote}'").split()[0] == sha256(local):
                    return
                log(f"{local.name}: checksum mismatch, downloading again")
            except Exception as exc:
                log(f"{local.name}: download failed ({type(exc).__name__}), trying again")
            time.sleep(30)


def train_on_pod(args, config: Config, config_path: Path, run_dir: Path) -> None:
    hf = {"HF_TOKEN": os.environ["HF_TOKEN"]}
    pod = Pod(args.gpu, time.time() + args.max_hours * 3600)
    try:
        pod.wait_ready()
        pod.sh(f"mkdir -p {REMOTE}")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle.tar"
            with tarfile.open(bundle, "w") as tar:
                for item in CODE:
                    tar.add(ROOT / item, item, filter=lambda t: None if "__pycache__" in t.name else t)
                tar.add(config_path, "run.yaml")
                tar.add(ROOT / config.data_dir / "train", f"{config.data_dir}/train")
            pod.upload(bundle, "/workspace/bundle.tar")
        pod.sh(f"tar xf /workspace/bundle.tar -C {REMOTE} && rm /workspace/bundle.tar")
        log("code and images uploaded")

        for name, command in (("setup", "bash scripts/runpod_setup.sh"),
                              ("train", "python3 main.py --mode train --config run.yaml"),
                              ("compare", "python3 main.py --mode compare --config run.yaml")):
            pod.start(name, command, None if name == "setup" else hf)
            pod.wait(name)

        output = f"{REMOTE}/{config.output_dir}"
        pod.download("/workspace/train.log", run_dir / "train.log")
        for name in pod.sh(f"ls {output}/comparison").split():
            pod.download(f"{output}/comparison/{name}", run_dir / "comparison" / name)
        for checkpoint in reversed((run_dir / "comparison" / "checkpoints.txt").read_text().split()):  # final first
            for name in ("adapter_config.json", "adapter_model.safetensors", "training_config.yaml"):
                pod.download(f"{output}/checkpoints/{checkpoint}/{name}",
                             run_dir / "checkpoints" / checkpoint / name)
    finally:
        pod.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "runpod_weekly.yaml")
    parser.add_argument("--gpu", default="NVIDIA A40")
    parser.add_argument("--max-hours", type=float, default=5, help="terminate the pod after this long")
    parser.add_argument("--max-steps", type=int, default=0, help="stop training early and compare on one prompt; for checks")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true", help="train on the existing training set")
    args = parser.parse_args()
    os.chdir(ROOT)

    # Turn SIGTERM/SIGHUP into an exception so the pod is always terminated.
    def interrupted(*_):
        raise SystemExit("interrupted")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    lock = (runs / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another run is in progress")

    needed = ["DEVIANTART_CLIENT_ID", "DEVIANTART_CLIENT_SECRET"] if not args.skip_prepare else []
    needed += [] if args.prepare_only else ["RUNPOD_API_KEY", "HF_TOKEN"]
    missing = [k for k in needed if not os.getenv(k)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in the environment or .env")
    if shutil.disk_usage(ROOT).free < 5e9:
        raise SystemExit("Less than 5 GB of disk space free")

    config = Config.from_yaml(str(args.config))
    if not args.skip_prepare:
        subprocess.run([sys.executable, "main.py", "--mode", "prepare", "--config", str(args.config)], check=True)
    count = len(list((ROOT / config.data_dir / "train").glob("*.jpg")))
    log(f"training set: {count} images")
    if args.prepare_only:
        return
    if not count:
        raise SystemExit("training set is empty")

    run_dir = runs / datetime.now().strftime("%Y-%m-%d_%H%M")
    run_dir.mkdir()
    if args.max_steps:
        config.max_train_steps = config.save_every_n_steps = args.max_steps
        config.eval_prompts = config.eval_prompts[:1]
    # Credentials come from the environment and must not be written to the run folder.
    config.deviant_client_id = config.deviant_client_secret = ""
    config.save_yaml(str(run_dir / "config.yaml"))
    train_on_pod(args, config, run_dir / "config.yaml", run_dir)
    log(f"finished: {run_dir / 'comparison' / 'comparison.png'}")


if __name__ == "__main__":
    main()
