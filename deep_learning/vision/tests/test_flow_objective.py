"""The training objective must agree with what Flux2KleinPipeline does at inference.

Runs on CPU in seconds with a tiny random VAE; no model download needed.
Run from vision/: python -m pytest tests/test_flow_objective.py
"""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Not needed by compute_loss, and not always installed on a dev machine.
for name in ("bitsandbytes", "torchvision", "torchvision.transforms"):
    try:
        importlib.import_module(name)
    except ImportError:
        sys.modules[name] = MagicMock()

from src.trainer import LoRATrainer  # noqa: E402

# PEFT probes for bitsandbytes itself, so don't leave the stand-ins behind.
for name in ("bitsandbytes", "torchvision", "torchvision.transforms"):
    if isinstance(sys.modules.get(name), MagicMock):
        del sys.modules[name]


@pytest.fixture
def setup():
    torch.manual_seed(0)
    vae = AutoencoderKLFlux2(
        block_out_channels=(8, 8), layers_per_block=1, latent_channels=4, norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
    ).eval()
    # Clearly non-trivial statistics, so skipping normalization cannot pass.
    vae.bn.running_mean.copy_(torch.linspace(-1, 1, 16))
    vae.bn.running_var.copy_(torch.linspace(2, 5, 16))

    pixels = torch.rand(1, 3, 32, 32) * 2 - 1
    with torch.no_grad():
        raw = Flux2KleinPipeline._patchify_latents(vae.encode(pixels).latent_dist.mode())
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    x0 = Flux2KleinPipeline._pack_latents((raw - mean) / std)

    def oracle(hidden_states, timestep, **_):
        """Ideal velocity model for a one-image dataset."""
        return ((hidden_states - x0) / timestep.view(-1, 1, 1),)

    return SimpleNamespace(vae=vae, pixels=pixels, raw=raw, mean=mean, std=std, oracle=oracle)


def test_oracle_generates_the_image_through_the_real_scheduler(setup):
    """Establishes that `oracle` is what inference needs from the transformer."""
    scheduler = FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / 28, 28))
    latents = torch.randn_like(Flux2KleinPipeline._pack_latents(setup.raw))
    for t in scheduler.timesteps:
        pred = setup.oracle(latents, t.expand(1) / 1000)[0]
        latents = scheduler.step(pred, t, latents, return_dict=False)[0]
    # Same denormalization the pipeline applies immediately before VAE decode.
    decoded_input = latents * setup.std.flatten() + setup.mean.flatten()
    expected = Flux2KleinPipeline._pack_latents(setup.raw)
    torch.testing.assert_close(decoded_input, expected, atol=1e-3, rtol=1e-3)


def test_training_loss_is_zero_for_the_model_inference_needs(setup):
    trainer = LoRATrainer.__new__(LoRATrainer)
    trainer.device = torch.device("cpu")
    trainer.vae = setup.vae
    trainer.pipeline = Flux2KleinPipeline
    trainer.transformer = setup.oracle
    trainer.encode_prompt = lambda captions: (torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))
    for _ in range(10):
        loss = trainer.compute_loss({"pixel_values": setup.pixels, "caption": ["x"]})
        assert loss.item() < 1e-4


@pytest.mark.parametrize("rslora,expected", [(True, 32**0.5), (False, 1.0)])
def test_infer_restores_trained_lora_scale(tmp_path, rslora, expected):
    from src.evaluate import trained_lora_scale

    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": 32, "lora_alpha": 32.0, "use_rslora": rslora})
    )
    assert trained_lora_scale(str(tmp_path)) == pytest.approx(expected)


def test_saved_checkpoint_reproduces_the_trained_model(tmp_path):
    """Train-time layers, save_checkpoint, diffusers loading and the rsLoRA scale agree."""
    import copy

    from diffusers import Flux2Transformer2DModel
    from peft import LoraConfig, get_peft_model

    from src.config import Config
    from src.evaluate import trained_lora_scale
    from src.trainer import LORA_TARGET_MODULES

    torch.manual_seed(0)
    base = Flux2Transformer2DModel(
        patch_size=1, in_channels=16, num_layers=2, num_single_layers=2, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=24, timestep_guidance_channels=32,
        axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False).eval()
    inputs = dict(
        hidden_states=torch.randn(1, 16, 16), encoder_hidden_states=torch.randn(1, 5, 24),
        timestep=torch.tensor([0.5]), img_ids=torch.zeros(1, 16, 4), txt_ids=torch.zeros(1, 5, 4),
        guidance=None, return_dict=False)

    model = get_peft_model(copy.deepcopy(base), LoraConfig(
        r=32, lora_alpha=32, use_rslora=True, target_modules=LORA_TARGET_MODULES)).eval()
    names = {n.split(".lora_A")[0].split("blocks.")[1][2:] for n, _ in model.named_parameters() if "lora_A" in n}
    assert names == {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.linear_in", "ff.linear_out",
                     "attn.to_qkv_mlp_proj", "attn.to_out"}
    for name, p in model.named_parameters():
        if "lora_" in name:  # bf16-representable, as save_checkpoint stores bf16
            p.data = (p.data if "lora_A" in name else torch.randn_like(p) * 0.002).bfloat16().float()

    trainer = LoRATrainer.__new__(LoRATrainer)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
    trainer.transformer, trainer.config = model, Config()
    trainer.save_checkpoint(str(tmp_path), upload_to_cloud=False)

    class Pipe(Flux2KleinPipeline):
        def __init__(self, transformer):
            self.transformer = transformer

        components = property(lambda self: {"transformer": self.transformer})

    loaded = copy.deepcopy(base)
    pipe = Pipe(loaded)
    pipe.load_lora_weights(str(tmp_path), adapter_name="x")
    loaded.set_adapters(["x"], [trained_lora_scale(str(tmp_path))])
    with torch.no_grad():
        before, trained, after = base(**inputs)[0], model(**inputs)[0], loaded(**inputs)[0]
    assert (trained - before).abs().max() > 1e-3
    torch.testing.assert_close(after, trained, atol=1e-5, rtol=1e-4)

    # The exported file must give the same result at plain scale 1.0.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_lora import export

    export(tmp_path, tmp_path / "exported" / "lora.safetensors")
    exported = copy.deepcopy(base)
    Pipe(exported).load_lora_weights(str(tmp_path / "exported"), weight_name="lora.safetensors", adapter_name="x")
    with torch.no_grad():
        torch.testing.assert_close(exported(**inputs)[0], trained, atol=1e-5, rtol=1e-4)
