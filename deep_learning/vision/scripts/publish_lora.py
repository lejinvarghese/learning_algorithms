#!/usr/bin/env python3
"""Publish a checkpoint from a pipeline run to Hugging Face, replacing the current version.

The LoRA is exported with its trained strength baked in, so it works at weight 1.0 with
plain diffusers. The version being replaced stays available under a tag.

    venv/bin/python scripts/publish_lora.py runs/<date>                      # preview in runs/<date>/publish
    venv/bin/python scripts/publish_lora.py runs/<date> --upload             # publish
    venv/bin/python scripts/publish_lora.py runs/<date> --upload --card-only # model card and image only
"""
import argparse
import re
import shutil
import tempfile
from pathlib import Path

from export_lora import export  # also puts the project root on sys.path
from src.config import Config

DEFAULT_REPO = "lv12/flux2-klein-aesthetic-lora"
WEIGHTS = "pytorch_lora_weights.safetensors"
# Superseded files of the older layout. Leaving them would make loading ambiguous.
OLD_FILES = ["adapter_model.safetensors", "adapter_config.json", "training_config.yaml"]

CARD = """---
base_model: {base_model}
library_name: diffusers
pipeline_tag: text-to-image
tags:
- lora
- flux.2
- flux.2-klein
- image-generation
---

# FLUX.2 Klein Aesthetic LoRA

A personal-taste style LoRA for [{base_model}](https://huggingface.co/{base_model}), trained on a
curated collection of mostly cyberpunk, sci-fi and fantasy character art.

There is **no trigger word**: the style is meant to apply to ordinary prompts such as "a woman".

## Base model vs this LoRA

Same prompts and seed in every column. **"base"** is FLUX.2 Klein without the LoRA and
**"{checkpoint}"** is the published version.

![Base model compared with the LoRA, same prompts and seed](comparison.png)

## How to run

You need an NVIDIA GPU and access to the base model: accept its terms on the
[model page](https://huggingface.co/{base_model}), then log in.

```bash
pip install -U torch diffusers transformers accelerate peft
hf auth login
```

```python
import torch
from diffusers import Flux2KleinPipeline

pipe = Flux2KleinPipeline.from_pretrained("{base_model}", torch_dtype=torch.bfloat16)
pipe.load_lora_weights("{repo}", adapter_name="aesthetic")
pipe.set_adapters(["aesthetic"], adapter_weights=[1.0])
pipe.to("cuda")  # short on GPU memory? use pipe.enable_model_cpu_offload() instead

image = pipe(
    "a woman",
    num_inference_steps=28,
    guidance_scale=4.0,
    height=1024,
    width=1024,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("output.png")
```

1.0 is the trained strength. Lower it for a subtler effect. To see the base model on the same seed,
call `pipe.disable_lora()` and generate again.

## Training

| | |
|---|---|
| Steps | {steps} optimizer steps, effective batch size {batch} |
| Learning rate | {lr} |
| LoRA rank | {rank}, rank-stabilized, scaling already included in the weights |
| Layers | Image attention and feed-forward in the double-stream blocks; all single-stream blocks |
| Captions | One of a plain, a short or a detailed caption per image, picked at random |
| Resolution | {resolution}px, aspect-ratio buckets |

## Limitations

Most training images show women, so the effect is likely strongest there and weaker for other subjects.

Images can occasionally show faint, meaningless signature or watermark text near the edges, picked up from
the training artwork.

Versions from before this layout (tag `{old_tag}`) were trained with an incorrect objective and
produce noise. Do not use them.
"""


def trained_steps(run: Path, checkpoint: str) -> int:
    """Optimizer steps behind a checkpoint: from its name, or for `final` from the training log."""
    if match := re.fullmatch(r"step_(\d+)", checkpoint):
        return int(match.group(1))
    batches = [int(b) for b in re.findall(r"\| (\d+)/\d+ \[[^\]]*loss=", (run / "train.log").read_text())]
    accumulation = Config.from_yaml(str(run / "config.yaml")).gradient_accumulation_steps
    epochs = {int(e) for e in re.findall(r"Epoch (\d+) completed", (run / "train.log").read_text())}
    if len(epochs) != 1:
        raise SystemExit("Can't derive the step count of a multi-epoch run; pass --steps")
    return -(-max(batches) // accumulation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--steps", type=int, help="optimizer steps, if they can't be read from the run")
    parser.add_argument("--old-tag", default="v1-broken", help="tag for the version being replaced")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--card-only", action="store_true", help="leave the published weights alone")
    args = parser.parse_args()

    config = Config.from_yaml(str(args.run / "config.yaml"))
    out = args.run / "publish"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    export(args.run / "checkpoints" / args.checkpoint, out / WEIGHTS)
    shutil.copyfile(args.run / "comparison" / "comparison.png", out / "comparison.png")
    (out / "README.md").write_text(CARD.format(
        base_model=config.model_name, repo=args.repo, checkpoint=args.checkpoint, old_tag=args.old_tag,
        steps=args.steps or trained_steps(args.run, args.checkpoint),
        batch=config.batch_size * config.gradient_accumulation_steps, lr=config.learning_rate,
        rank=config.lora_rank, resolution=config.resolution))
    print(f"Built {out}")
    if not args.upload:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    if args.card_only:
        commit = api.upload_folder(repo_id=args.repo, folder_path=out, allow_patterns=["README.md", "comparison.png"],
                                   commit_message="Update model card")
        shutil.rmtree(out)
        print(f"Model card updated: {commit.commit_url}")
        return
    if args.old_tag not in {t.name for t in api.list_repo_refs(args.repo).tags}:
        api.create_tag(args.repo, tag=args.old_tag)
    commit = api.upload_folder(repo_id=args.repo, folder_path=out, delete_patterns=OLD_FILES,
                               commit_message=f"Publish {args.checkpoint} from run {args.run.resolve().name}")
    with tempfile.TemporaryDirectory() as tmp:
        published = Path(api.hf_hub_download(args.repo, WEIGHTS, local_dir=tmp))
        if published.read_bytes() != (out / WEIGHTS).read_bytes():
            raise SystemExit("The published file differs from the local one")
    shutil.rmtree(out)  # a copy of what is now on Hugging Face
    print(f"Published and verified: {commit.commit_url}")


if __name__ == "__main__":
    main()
