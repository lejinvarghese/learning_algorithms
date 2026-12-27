#!/usr/bin/env python3
"""Generate an image with a FLUX.2 Klein LoRA checkpoint."""

import argparse
import random

import torch
from diffusers import Flux2KleinPipeline

from src.evaluate import trained_lora_scale


DEFAULT_BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-9B"
DEFAULT_LORA_REPO = "lv12/flux2-klein-aesthetic-lora"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora", help="Local LoRA checkpoint directory (overrides --lora-repo)")
    parser.add_argument("--lora-repo", default=DEFAULT_LORA_REPO,
                        help="Hugging Face LoRA repo (default: %(default)s)")
    parser.add_argument("--no-lora", action="store_true", help="Run the base model without an adapter")
    parser.add_argument("--lora-scale", type=float, default=1.0,
                        help="Strength relative to training; 1.0 = as trained")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", default="generated.png")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("FLUX.2 Klein inference requires a CUDA GPU")

    dtype = torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(args.base_model, torch_dtype=dtype)
    if args.lora and args.no_lora:
        parser.error("--lora and --no-lora cannot be used together")

    lora_source = None if args.no_lora else (args.lora or args.lora_repo)
    if lora_source:
        pipe.load_lora_weights(lora_source, adapter_name="default")
        pipe.set_adapters(["default"], adapter_weights=[args.lora_scale * trained_lora_scale(lora_source)])
    pipe.to("cuda")

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        random.seed(args.seed)

    image = pipe(
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        height=args.height,
        width=args.width,
        generator=generator,
    ).images[0]
    image.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
