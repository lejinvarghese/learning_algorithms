#!/usr/bin/env python3
"""Export a training checkpoint as one portable LoRA file, e.g. for mflux on a Mac.

Uses the standard "transformer." layer names and bakes in the trained rsLoRA strength, so
other tools reproduce the trained LoRA at scale 1.0.

    venv/bin/python scripts/export_lora.py runs/<date>/checkpoints/final my_lora.safetensors
"""
import argparse
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import trained_lora_scale  # noqa: E402

PREFIX = "base_model.model."


def export(checkpoint: Path, output: Path) -> int:
    scale = trained_lora_scale(str(checkpoint))
    tensors = {}
    for key, value in load_file(checkpoint / "adapter_model.safetensors").items():
        if not key.startswith(PREFIX):
            raise ValueError(f"Unexpected layer name in checkpoint: {key}")
        value = value * scale if ".lora_B." in key else value
        tensors["transformer." + key.removeprefix(PREFIX)] = value.contiguous()
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, output, metadata={"format": "pt"})
    return len(tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Exported {export(args.checkpoint, args.output)} tensors to {args.output}")
