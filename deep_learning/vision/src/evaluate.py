"""
Compare LoRA checkpoints with the base model: same prompts, same seed, same settings.
"""
import filecmp
import json
import logging
import math
import re
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from PIL import Image, ImageDraw, ImageFont

from src.config import Config

logger = logging.getLogger(__name__)

STEPS = 28
GUIDANCE_SCALE = 4.0


def trained_lora_scale(lora_source: str) -> float:
    """LoRA scaling used in training, read from the checkpoint's adapter_config.json.

    Diffusers ignores that file and always loads these checkpoints with a scaling of
    1.0. With rsLoRA the trained scaling is alpha / sqrt(r), e.g. 5.66 for r = alpha = 32,
    so the adapter would otherwise run far weaker than it was trained.

    Exported LoRAs (scripts/export_lora.py) have no such file: their scaling is baked in.
    """
    config_path = Path(lora_source) / "adapter_config.json"
    if not Path(lora_source).is_dir():
        try:
            config_path = Path(hf_hub_download(lora_source, "adapter_config.json"))
        except EntryNotFoundError:
            return 1.0
    if not config_path.exists():
        return 1.0
    config = json.loads(config_path.read_text())
    rank = config["r"]
    return config["lora_alpha"] / (math.sqrt(rank) if config.get("use_rslora") else rank)


def select_checkpoints(checkpoint_dir: Path, limit: int) -> list[Path]:
    """Up to `limit` step_N checkpoints, evenly spaced and always including the last."""
    steps = sorted((p for p in Path(checkpoint_dir).glob("step_*") if re.fullmatch(r"step_\d+", p.name)),
                   key=lambda p: int(p.name.split("_")[1]))
    final = Path(checkpoint_dir) / "final"
    if final.is_dir():
        weights = "adapter_model.safetensors"
        if steps and (final / weights).exists() and (steps[-1] / weights).exists() \
                and filecmp.cmp(final / weights, steps[-1] / weights, shallow=False):
            steps.pop()  # training ended exactly on a saved step: same weights twice
        steps.append(final)
    if len(steps) <= limit:
        return steps
    return [steps[math.ceil(len(steps) * (i + 1) / limit) - 1] for i in range(limit)]


def make_grid(rows: list[list[Image.Image]], columns: list[str], prompts: list[str], size: int = 512) -> Image.Image:
    """Labelled grid: one row per prompt, one column per model."""
    header, caption = 48, 36
    grid = Image.new("RGB", (size * len(columns), header + (size + caption) * len(rows)), "white")
    draw = ImageDraw.Draw(grid)
    for x, name in enumerate(columns):
        draw.text((x * size + 10, 10), name, fill="black", font=ImageFont.load_default(26))
    for y, (images, prompt) in enumerate(zip(rows, prompts)):
        top = header + y * (size + caption)
        draw.text((10, top + 8), prompt, fill="black", font=ImageFont.load_default(18))
        for x, image in enumerate(images):
            grid.paste(image.resize((size, size), Image.Resampling.LANCZOS), (x * size, top + caption))
    return grid


def compare_checkpoints(config: Config) -> Path:
    """Render every eval prompt with the base model and the selected checkpoints."""
    import torch
    from diffusers import Flux2KleinPipeline

    checkpoints = select_checkpoints(Path(config.output_dir) / "checkpoints", config.eval_max_checkpoints)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {config.output_dir}/checkpoints")
    out = Path(config.output_dir) / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    pipe = Flux2KleinPipeline.from_pretrained(config.model_name, torch_dtype=torch.bfloat16).to("cuda")
    columns, by_model = ["base"] + [c.name for c in checkpoints], []
    for name, checkpoint in zip(columns, [None, *checkpoints]):
        if checkpoint is not None:
            pipe.load_lora_weights(str(checkpoint), adapter_name=name)
            pipe.set_adapters([name], adapter_weights=[trained_lora_scale(str(checkpoint))])
        images = []
        for i, prompt in enumerate(config.eval_prompts):
            image = pipe(
                prompt=prompt, num_inference_steps=STEPS, guidance_scale=GUIDANCE_SCALE,
                height=config.resolution, width=config.resolution,
                generator=torch.Generator(device="cuda").manual_seed(config.eval_seed),
            ).images[0]
            image.save(out / f"{i}_{name}.png")
            images.append(image)
        by_model.append(images)
        if checkpoint is not None:
            pipe.unload_lora_weights()
        logger.info(f"Rendered {name}")

    grid_path = out / "comparison.png"
    make_grid([list(r) for r in zip(*by_model)], columns, config.eval_prompts).save(grid_path)
    (out / "checkpoints.txt").write_text("\n".join(c.name for c in checkpoints) + "\n")
    logger.info(f"Saved {grid_path}")
    return grid_path
