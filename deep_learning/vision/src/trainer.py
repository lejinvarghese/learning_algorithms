"""
FLUX.2 Klein LoRA trainer using proper diffusers APIs.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm
from accelerate import Accelerator
from diffusers import Flux2KleinPipeline
from peft import LoraConfig, get_peft_model
import bitsandbytes as bnb

from src.config import Config
from src.dataset import LoRADataset
from src.cloud_storage import create_cloud_storage_from_config

logger = logging.getLogger(__name__)

# Qwen3 text encoder layers whose hidden states are concatenated for conditioning,
# matching Flux2KleinPipeline's own convention.
TEXT_ENCODER_OUT_LAYERS = (9, 18, 27)

LORA_TARGET_MODULES = (
    r"transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0)|ff\.linear_(in|out))"
    r"|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out)"
)


class LoRATrainer:
    """FLUX.2 Klein LoRA trainer for aesthetic fine-tuning."""

    def __init__(self, config: Config):
        self.config = config

        # Accelerate owns gradient accumulation, mixed precision, and device
        # placement - this replaces the hand-rolled accumulate/backward/step
        # logic that previously had a loss-scaling bug (forgot to divide by
        # gradient_accumulation_steps before backward).
        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            mixed_precision=config.mixed_precision if config.mixed_precision in ("fp16", "bf16") else "no",
        )
        self.device = self.accelerator.device
        self.use_amp = config.mixed_precision in ["fp16", "bf16"]
        self.amp_dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16

        # Initialize components
        self.tokenizer = None  # Qwen2Tokenizer
        self.text_encoder = None  # Qwen3ForCausalLM
        self.transformer = None
        self.vae = None
        self.pipeline = None

        # Training state
        self.global_step = 0
        self.epoch = 0

        # Cloud storage for checkpoints
        self.cloud_storage = create_cloud_storage_from_config(config)

    def setup_model(self):
        """Load and setup FLUX.2 Klein model components."""
        logger.info(f"Loading FLUX.2 Klein model: {self.config.model_name}")

        self.pipeline = Flux2KleinPipeline.from_pretrained(
            self.config.model_name,
            torch_dtype=self.amp_dtype if self.use_amp else torch.float32,
        )

        self.tokenizer = self.pipeline.tokenizer
        self.text_encoder = self.pipeline.text_encoder
        self.transformer = self.pipeline.transformer
        self.vae = self.pipeline.vae

        logger.info("Model components loaded successfully")
        self._setup_lora()

    def _setup_lora(self):
        """Setup LoRA configuration for the FLUX.2 transformer."""
        logger.info("Setting up LoRA adapters...")

        # FLUX.2 names, matched in full (PEFT treats a string as a regex). FLUX.1's
        # "ff.net.*" names match nothing here, and most blocks are single-stream.
        target_modules = LORA_TARGET_MODULES

        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            use_rslora=True
        )

        self.transformer = get_peft_model(self.transformer, lora_config)
        self.transformer.print_trainable_parameters()

        # Frozen components move to device directly; the trainable transformer
        # goes through accelerator.prepare() later (in setup_optimizer).
        self.transformer.to(self.device)
        self.text_encoder.to(self.device)
        self.vae.to(self.device)

        self.transformer.train()
        self.text_encoder.eval()
        self.vae.eval()

        for param in self.text_encoder.parameters():
            param.requires_grad = False
        for param in self.vae.parameters():
            param.requires_grad = False

        if hasattr(self.transformer, "enable_gradient_checkpointing"):
            self.transformer.enable_gradient_checkpointing()

        logger.info("LoRA setup complete")

    def setup_optimizer(self, num_training_steps: int):
        """Setup optimizer and scheduler, then hand transformer/optimizer/scheduler to Accelerate."""
        trainable_params = [p for p in self.transformer.parameters() if p.requires_grad]

        num_trainable = sum(p.numel() for p in trainable_params)
        logger.info(f"Trainable parameters: {num_trainable:,}")

        self.optimizer = bnb.optim.AdamW8bit(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8
        )

        from torch.optim.lr_scheduler import CosineAnnealingLR
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=num_training_steps,
            eta_min=self.config.learning_rate * 0.1
        )

        self.transformer, self.optimizer, self.scheduler = self.accelerator.prepare(
            self.transformer, self.optimizer, self.scheduler
        )

        logger.info(f"Optimizer configured for {num_training_steps} training steps")

    def setup_dataloader(self) -> DataLoader:
        """Setup training dataloader."""
        dataset = LoRADataset(
            data_dir=self.config.data_dir,
            resolution=self.config.resolution
        )

        if len(dataset) == 0:
            raise ValueError(f"No images found in {self.config.data_dir}")

        logger.info(f"Dataset size: {len(dataset)} images")

        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        return self.accelerator.prepare(dataloader)

    def encode_prompt(self, captions: list[str]):
        """Encode captions with the Qwen3 text encoder, matching Flux2KleinPipeline's convention."""
        with torch.no_grad():
            texts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": caption}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for caption in captions
            ]
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.config.max_sequence_length,
            )
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            output = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

            out = torch.stack([output.hidden_states[k] for k in TEXT_ENCODER_OUT_LAYERS], dim=1)
            out = out.to(dtype=self.text_encoder.dtype, device=self.device)

            batch_size, num_layers, seq_len, hidden_dim = out.shape
            prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_layers * hidden_dim)

            text_ids = self.pipeline._prepare_text_ids(prompt_embeds).to(self.device)

        return prompt_embeds, text_ids

    def compute_loss(self, batch: dict) -> torch.Tensor:
        """Compute training loss for FLUX.2 flow matching."""
        pixel_values = batch["pixel_values"].to(self.device)
        captions = batch["caption"]
        batch_size = pixel_values.shape[0]

        # Encode images to latents (deterministic mode + 2x2 patchify), then normalize
        # with the VAE's BatchNorm statistics. The transformer denoises in this
        # normalized space: Flux2KleinPipeline undoes it (latents * std + mean) right
        # before VAE decode.
        with torch.no_grad():
            raw_latents = self.vae.encode(pixel_values.to(self.vae.dtype)).latent_dist.mode()
            latents = self.pipeline._patchify_latents(raw_latents).float()
            bn = self.vae.bn
            bn_mean = bn.running_mean.view(1, -1, 1, 1).to(latents)
            bn_var = bn.running_var.view(1, -1, 1, 1).to(latents)
            latents = (latents - bn_mean) / torch.sqrt(bn_var + self.vae.config.batch_norm_eps)

        # Text conditioning (Qwen3 sequence embeddings; no pooled projection)
        prompt_embeds, text_ids = self.encode_prompt(captions)

        # Flow matching in the convention of FlowMatchEulerDiscreteScheduler, where the
        # transformer's timestep is sigma: 1 = pure noise, 0 = clean image, and the
        # predicted velocity is d(x)/d(sigma) = noise - latents. Reversing either one
        # still gives a decreasing loss, but teaches the LoRA to undo the base model.
        noise = torch.randn_like(latents)
        timesteps = torch.rand(batch_size, device=self.device)

        sigmas = timesteps.view(-1, 1, 1, 1)
        noisy_latents = (1 - sigmas) * latents + sigmas * noise
        target = noise - latents

        packed_noisy_latents = self.pipeline._pack_latents(noisy_latents)
        packed_target = self.pipeline._pack_latents(target)
        latent_image_ids = self.pipeline._prepare_latent_ids(noisy_latents).to(self.device)

        # FLUX.2 Klein base is not guidance-distilled - real CFG is used instead,
        # so no guidance embedding is needed during training.
        model_pred = self.transformer(
            hidden_states=packed_noisy_latents,
            timestep=timesteps,
            encoder_hidden_states=prompt_embeds,
            img_ids=latent_image_ids,
            txt_ids=text_ids,
            guidance=None,
            return_dict=False
        )[0]

        loss = F.mse_loss(model_pred.float(), packed_target.float(), reduction="mean")

        return loss

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch."""
        self.transformer.train()
        total_loss = 0.0

        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {self.epoch + 1}/{self.config.num_epochs}",
            disable=not self.accelerator.is_local_main_process,
        )

        for step, batch in enumerate(progress_bar):
            with self.accelerator.accumulate(self.transformer):
                with self.accelerator.autocast():
                    loss = self.compute_loss(batch)

                # accelerator.backward() divides the loss by
                # gradient_accumulation_steps internally - no manual scaling needed.
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.transformer.parameters(), 1.0)

                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

            if self.accelerator.sync_gradients:
                self.global_step += 1

                if (
                    self.config.save_every_n_steps
                    and self.global_step % self.config.save_every_n_steps == 0
                ):
                    step_path = os.path.join(
                        self.config.output_dir, "checkpoints", f"step_{self.global_step}"
                    )
                    self.save_checkpoint(step_path, upload_to_cloud=False)

            # Logging
            total_loss += loss.item()
            avg_loss = total_loss / (step + 1)

            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "avg_loss": f"{avg_loss:.4f}",
                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"
            })

            # W&B logging
            if self.config.use_wandb and self.global_step % 10 == 0:
                import wandb
                wandb.log({
                    "train/loss": loss.item(),
                    "train/avg_loss": avg_loss,
                    "train/lr": self.scheduler.get_last_lr()[0],
                    "train/epoch": self.epoch,
                    "train/step": self.global_step
                })

            if self._reached_max_steps():
                break

        return total_loss / (step + 1)

    def _reached_max_steps(self) -> bool:
        return bool(self.config.max_train_steps) and self.global_step >= self.config.max_train_steps

    def save_checkpoint(self, save_path: str, upload_to_cloud: bool = True):
        """Save LoRA checkpoint locally and optionally upload to cloud."""
        os.makedirs(save_path, exist_ok=True)

        # Unwrap in case Accelerate wrapped the model (e.g. DDP) - a no-op
        # in the single-process case, but always correct to call.
        unwrapped = self.accelerator.unwrap_model(self.transformer)
        # bf16 halves the file size and is the precision the adapter runs at anyway.
        lora_weights = {k: v.to(torch.bfloat16) for k, v in unwrapped.state_dict().items() if "lora_" in k}
        unwrapped.save_pretrained(save_path, state_dict=lora_weights)

        # Save config
        config_path = os.path.join(save_path, "training_config.yaml")
        self.config.save_yaml(config_path)

        logger.info(f"Saved checkpoint to {save_path}")

        # Upload to cloud storage if enabled
        if upload_to_cloud and self.cloud_storage.use_gcs:
            logger.info("Uploading checkpoint to GCS...")
            # Only upload important files (LoRA weights and config)
            success = self.cloud_storage.upload_directory(
                local_dir=save_path,
                remote_path=os.path.basename(save_path),
                include_patterns=["*.safetensors", "*.bin", "*.yaml", "*.json"]
            )
            if success:
                gcs_url = self.cloud_storage.get_gcs_url(os.path.basename(save_path))
                logger.info(f"✓ Checkpoint uploaded to: {gcs_url}")
            else:
                logger.warning("Failed to upload checkpoint to GCS")

    def generate_validation_images(self, prompts: list[str], save_dir: str):
        """Generate validation images to check LoRA quality.

        Uses merge_adapter()/unmerge_adapter() to fold the adapter into the base
        weights in place for inference, then fold it back out. Unlike
        merge_and_unload() + get_peft_model(), this never creates new adapter
        parameters, so self.transformer and self.optimizer's parameter
        references stay valid across validation calls - no extra model copy,
        no disconnected optimizer state.
        """
        logger.info("Generating validation images...")

        os.makedirs(save_dir, exist_ok=True)

        transformer = self.accelerator.unwrap_model(self.transformer)
        was_training = transformer.training
        merged = False

        try:
            transformer.eval()
            transformer.merge_adapter()
            merged = True

            self.pipeline.transformer = transformer

            # merge_adapter() folds the LoRA delta (float32, PEFT's default
            # autocast_adapter_dtype) into the bf16 base weight, silently
            # promoting merged layers to float32. autocast() lets ops reconcile
            # that mix the same way it already does for training's forward pass.
            with torch.no_grad(), self.accelerator.autocast():
                for i, prompt in enumerate(prompts):
                    image = self.pipeline(
                        prompt=prompt,
                        num_inference_steps=28,
                        height=self.config.resolution,
                        width=self.config.resolution,
                    ).images[0]

                    image_path = os.path.join(save_dir, f"val_epoch{self.epoch}_img{i}.png")
                    image.save(image_path)

                    if self.config.use_wandb:
                        import wandb
                        wandb.log({f"validation/image_{i}": wandb.Image(image, caption=prompt)})
        finally:
            if merged:
                transformer.unmerge_adapter()

            self.pipeline.transformer = transformer

            if was_training:
                transformer.train()

    def train(self):
        """Main training loop."""
        logger.info("Starting FLUX.2 Klein LoRA training...")

        # Setup
        self.setup_model()
        dataloader = self.setup_dataloader()

        # Calculate total training steps
        num_update_steps_per_epoch = len(dataloader) // self.config.gradient_accumulation_steps
        num_training_steps = num_update_steps_per_epoch * self.config.num_epochs
        if self.config.max_train_steps:
            num_training_steps = min(num_training_steps, self.config.max_train_steps)

        self.setup_optimizer(num_training_steps)

        # W&B setup
        if self.config.use_wandb:
            import wandb
            wandb.init(
                project=self.config.wandb_project,
                name=self.config.project_name,
                config=self.config.__dict__
            )

        # Validation prompts
        validation_prompts = [
            "a beautiful landscape",
            "a portrait of a person",
            "an abstract artwork"
        ]

        # Training loop
        for epoch in range(self.config.num_epochs):
            self.epoch = epoch
            logger.info(f"Starting epoch {epoch + 1}/{self.config.num_epochs}")

            # Train epoch
            avg_loss = self.train_epoch(dataloader)

            logger.info(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")

            # Save checkpoint before validation, so a validation-time crash/OOM
            # never costs an already-completed epoch's checkpoint.
            checkpoint_path = os.path.join(
                self.config.output_dir,
                "checkpoints",
                f"epoch_{epoch + 1}"
            )
            self.save_checkpoint(checkpoint_path)

            # Generate validation images
            if self.config.validate_every_epoch:
                val_dir = os.path.join(self.config.output_dir, "validation", f"epoch_{epoch + 1}")
                self.generate_validation_images(validation_prompts, val_dir)

            if self._reached_max_steps():
                logger.info(f"Reached max_train_steps={self.config.max_train_steps}, stopping")
                break

        # Save final checkpoint
        final_path = os.path.join(self.config.output_dir, "checkpoints", "final")
        self.save_checkpoint(final_path)

        logger.info("Training completed!")

        if self.config.use_wandb:
            import wandb
            wandb.finish()
