"""
Configuration for FLUX LoRA training.
"""

import os
from dataclasses import dataclass, field
import yaml
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Configuration for FLUX LoRA aesthetic training."""

    # Project
    project_name: str = "flux-aesthetic-lora"
    output_dir: str = "outputs"
    data_dir: str = "data"

    # Model - FLUX only
    model_name: str = "black-forest-labs/FLUX.2-klein-base-9B"
    max_sequence_length: int = 512  # Qwen3 text encoder context length

    # LoRA settings (optimized for 2025)
    lora_rank: int = 16
    lora_alpha: float = 16.0
    lora_dropout: float = 0.1

    # Training
    learning_rate: float = 1e-4
    batch_size: int = 1
    num_epochs: int = 10
    gradient_accumulation_steps: int = 4
    mixed_precision: str = "bf16"  # bf16, fp16, or no
    save_every_n_steps: int = 0  # extra checkpoint every N optimizer steps; 0 disables
    max_train_steps: int = 0  # stop after N optimizer steps; 0 trains for num_epochs

    # DeviantArt scraping
    deviantart_url: str = ""
    deviant_client_id: str = field(default_factory=lambda: os.getenv("DEVIANTART_CLIENT_ID", ""))
    deviant_client_secret: str = field(default_factory=lambda: os.getenv("DEVIANTART_CLIENT_SECRET", ""))
    max_images: int = 200

    # Image processing
    resolution: int = 1024
    use_bucketing: bool = True  # Preserve aspect ratios
    bucket_step: int = 64

    # Captioning strategy: "qwen" (plain + short + detailed, no trigger word),
    # "blip" (BLIP + triggers) or "trigger" (generic phrases only, ignores the image)
    caption_mode: str = "qwen"

    # Evaluation: base model vs. checkpoints with identical prompts and seed
    validate_every_epoch: bool = True
    eval_seed: int = 42
    eval_max_checkpoints: int = 3
    eval_prompts: list[str] = field(default_factory=lambda: [
        "a woman",
        "a man",
        "a city",
        "a cyberpunk city street after rain, neon lights, cinematic composition",
    ])

    # Monitoring
    use_wandb: bool = False
    wandb_project: str = "flux-lora-training"

    # Cloud storage for checkpoints
    use_gcs: bool = False
    gcs_bucket: str = ""
    gcs_prefix: str = "lora-checkpoints"
    gcs_credentials_path: str = ""  # Path to GCS credentials JSON (optional)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def save_yaml(self, path: str):
        """Save to YAML file."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(self.__dict__, f, default_flow_style=False)

    def validate(self):
        """Validate configuration."""
        errors = []

        # Check required fields for scraping
        if not self.deviantart_url and not os.path.exists(os.path.join(self.data_dir, "raw")):
            errors.append("deviantart_url is required if no existing data")

        if not self.deviant_client_id or not self.deviant_client_secret:
            if not os.path.exists(os.path.join(self.data_dir, "raw")):
                errors.append("DeviantArt credentials required for scraping")

        # Check model name
        if "flux" not in self.model_name.lower():
            errors.append(f"Only FLUX models supported, got: {self.model_name}")

        # Check mixed precision
        if self.mixed_precision not in ["bf16", "fp16", "no"]:
            errors.append(f"mixed_precision must be 'bf16', 'fp16', or 'no', got: {self.mixed_precision}")

        # Check caption mode
        if self.caption_mode not in ["qwen", "trigger", "blip"]:
            errors.append(f"caption_mode must be 'qwen', 'trigger' or 'blip', got: {self.caption_mode}")

        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

        return True
