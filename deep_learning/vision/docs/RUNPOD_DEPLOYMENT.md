# RunPod Deployment Guide for FLUX LoRA Training

Complete guide to deploy and run the FLUX LoRA training pipeline on RunPod with automatic checkpoint saving to Google Cloud Storage.

---

## Prerequisites

### 1. Google Cloud Storage Setup

**Create a GCS bucket:**
```bash
# Using gcloud CLI
gcloud storage buckets create gs://your-lora-checkpoints \
    --location=us-central1 \
    --uniform-bucket-level-access

# Or create via GCP Console:
# https://console.cloud.google.com/storage
```

**Create service account and download credentials:**
```bash
# Create service account
gcloud iam service-accounts create runpod-lora-training \
    --display-name="RunPod LoRA Training"

# Grant storage admin permissions
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
    --member="serviceAccount:runpod-lora-training@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/storage.objectAdmin"

# Download credentials
gcloud iam service-accounts keys create gcs-credentials.json \
    --iam-account=runpod-lora-training@YOUR_PROJECT_ID.iam.gserviceaccount.com
```

### 2. DeviantArt API Setup

1. Go to https://www.deviantart.com/developers/
2. Create a new application
3. Note your `client_id` and `client_secret`
4. Get your favorites URL: `https://www.deviantart.com/YOUR_USERNAME/favourites`

### 3. Weights & Biases (Optional)

1. Sign up at https://wandb.ai/
2. Get your API key from https://wandb.ai/authorize

---

## Method 1: Quick Deploy with RunPod Template

### Step 1: Upload Code to GitHub

```bash
# Initialize git if not already done
git init
git add .
git commit -m "Initial commit for RunPod deployment"

# Push to GitHub
git remote add origin https://github.com/YOUR_USERNAME/flux-lora-training.git
git push -u origin main
```

### Step 2: Create RunPod Pod

1. Go to https://www.runpod.io/console/pods
2. Click "Deploy" → "GPU Pod"
3. Select GPU:
   - **Recommended:** RTX A6000 (48GB) or A100 (40/80GB)
   - **Minimum:** RTX 4090 (24GB)
4. Choose template: "RunPod PyTorch 2.1"
5. Set container disk size: **50GB**
6. Set volume disk size: **100GB** (optional, for persistent storage)

### Step 3: Configure Environment Variables

In RunPod pod settings, add these environment variables:

```bash
# DeviantArt credentials
DEVIANTART_URL=https://www.deviantart.com/YOUR_USERNAME/favourites
DEVIANTART_CLIENT_ID=your_client_id
DEVIANTART_CLIENT_SECRET=your_client_secret

# GCS bucket
GCS_BUCKET=your-lora-checkpoints

# W&B (optional)
WANDB_API_KEY=your_wandb_key

# HuggingFace token (optional, for gated models)
HF_TOKEN=your_hf_token
```

### Step 4: Start Pod and Setup

Once pod is running, connect via SSH or Web Terminal:

```bash
# Clone your repository
cd /workspace
git clone https://github.com/YOUR_USERNAME/flux-lora-training.git
cd flux-lora-training

# Upload GCS credentials (from your local machine)
# Option A: Use RunPod web interface to upload gcs-credentials.json
# Option B: Use scp (replace POD_ID and SSH_PORT)
scp -P SSH_PORT gcs-credentials.json root@POD_ID.runpod.io:/workspace/gcs-credentials.json

# Run setup script
bash setup_cloud.sh
```

### Step 5: Start Training

```bash
# Run full pipeline
python main.py --mode full --config /workspace/runtime_config.yaml

# Or run stages separately
python main.py --mode scrape --config /workspace/runtime_config.yaml
python main.py --mode process --config /workspace/runtime_config.yaml
python main.py --mode train --config /workspace/runtime_config.yaml
```

---

## Method 2: Using Docker (Advanced)

### Build and Push Docker Image

```bash
# Build Docker image
docker build -t your-dockerhub-username/flux-lora-training:latest .

# Push to Docker Hub
docker push your-dockerhub-username/flux-lora-training:latest
```

### Deploy on RunPod

1. Select "Custom Docker Image" when creating pod
2. Enter: `your-dockerhub-username/flux-lora-training:latest`
3. Set environment variables (same as above)
4. Start pod

---

## Monitoring Training

### View Logs in Real-time

```bash
# In RunPod terminal
python main.py --mode full --config /workspace/runtime_config.yaml 2>&1 | tee training.log
```

### Monitor with Weights & Biases

If you enabled W&B, view training at:
```
https://wandb.ai/YOUR_USERNAME/flux-lora-runpod
```

### Check GPU Usage

```bash
watch -n 1 nvidia-smi
```

---

## Accessing Checkpoints

### From Google Cloud Storage

```bash
# List checkpoints
gsutil ls gs://your-lora-checkpoints/lora-checkpoints/

# Download final checkpoint
gsutil -m cp -r gs://your-lora-checkpoints/lora-checkpoints/final/ ./my-lora-weights/

# Download specific epoch
gsutil -m cp -r gs://your-lora-checkpoints/lora-checkpoints/epoch_3/ ./my-lora-weights/
```

### From RunPod Volume

If using persistent storage:
```bash
# Checkpoints are saved to:
/workspace/outputs/checkpoints/

# Download via RunPod web interface or scp
scp -P SSH_PORT -r root@POD_ID.runpod.io:/workspace/outputs/checkpoints/final ./
```

---

## Cost Estimation

### GPU Costs (as of 2026)

| GPU          | VRAM  | RunPod Cost/hr | Training Time (200 images, 3 epochs) | Total Cost |
|--------------|-------|----------------|--------------------------------------|------------|
| RTX 4090     | 24GB  | $0.50          | ~2-3 hours                          | $1.50      |
| RTX A6000    | 48GB  | $0.80          | ~2 hours                            | $1.60      |
| A100 (40GB)  | 40GB  | $1.20          | ~1.5 hours                          | $1.80      |
| A100 (80GB)  | 80GB  | $1.60          | ~1.5 hours                          | $2.40      |

### Storage Costs

- **RunPod Container Disk:** Free (50GB included)
- **RunPod Volume:** $0.10/GB/month (optional)
- **GCS Storage:** $0.02/GB/month
- **GCS Egress:** $0.12/GB (download)

**Estimated Storage:** ~5-10GB per checkpoint

---

## Configuration Options

### Performance Tuning

**For faster training (if you have VRAM):**
```yaml
batch_size: 2  # or 4 if you have 48GB+ VRAM
gradient_accumulation_steps: 2
```

**For better quality:**
```yaml
num_epochs: 5
caption_mode: "blip"  # Use BLIP for detailed captions
```

**Memory optimization:**
```yaml
batch_size: 1
gradient_accumulation_steps: 8
mixed_precision: "bf16"
```

### Caption Modes

- `trigger`: Fast, uses only aesthetic triggers (no BLIP needed)
- `blip`: Slower, generates detailed captions + aesthetic triggers

---

## Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size
batch_size: 1

# Enable gradient checkpointing (already enabled)
# Use lower resolution
resolution: 768  # instead of 1024
```

### GCS Upload Fails

```bash
# Verify credentials
export GOOGLE_APPLICATION_CREDENTIALS=/workspace/gcs-credentials.json
gsutil ls gs://your-lora-checkpoints/

# Check bucket permissions
gsutil iam get gs://your-lora-checkpoints/
```

### DeviantArt Scraping Fails

```bash
# Test credentials
python3 << EOF
from src.config import Config
from src.scraper import DeviantArtScraper
import asyncio

config = Config.from_yaml('/workspace/runtime_config.yaml')
async def test():
    async with DeviantArtScraper(config) as scraper:
        print("✓ Authentication successful")
asyncio.run(test())
EOF
```

### Model Download Slow

```bash
# Use HuggingFace mirror (if available in your region)
export HF_ENDPOINT=https://hf-mirror.com

# Pre-download model
python3 << EOF
from diffusers import Flux2KleinPipeline
print("Downloading FLUX model...")
Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-base-9B")
print("✓ Model cached")
EOF
```

---

## Post-Training: Using Your LoRA

### Download from GCS

```bash
gsutil -m cp -r gs://your-lora-checkpoints/lora-checkpoints/final/ ./my-lora/
```

### Load in Python

```python
from diffusers import Flux2KleinPipeline
import torch

# Load base model
pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-base-9B",
    torch_dtype=torch.bfloat16
).to("cuda")

# Load your LoRA
pipe.load_lora_weights("./my-lora")

# Generate images with your style
image = pipe(
    prompt="aesthetic style, beautiful landscape at sunset",
    num_inference_steps=28,
    guidance_scale=4.0,
    height=1024,
    width=1024
).images[0]

image.save("output.png")
```

### Adjust LoRA Strength

```python
# Load with custom strength (0.0 to 1.0)
pipe.load_lora_weights("./my-lora", adapter_name="my_style")
pipe.set_adapters("my_style", adapter_weights=[0.7])  # 70% strength
```

---

## Best Practices

### Dataset Quality

- **Size:** 50-200 images (sweet spot for personal style)
- **Diversity:** Mix of subjects, compositions, colors
- **Quality:** High resolution, clear subjects
- **Consistency:** Similar aesthetic/style throughout

### Training Parameters

- **Start conservative:** 3 epochs, then increase if needed
- **Monitor validation images:** Check for overfitting
- **Use aesthetic triggers:** Helps LoRA learn style
- **Save frequently:** Save every epoch in case of interruption

### Cost Optimization

- **Use spot instances:** RunPod offers cheaper spot/interruptible instances
- **Stop pod when done:** Don't leave running
- **Use trigger-only mode:** Faster than BLIP captioning
- **Test locally first:** Validate config before cloud deployment

---

## Security Notes

**⚠️ Important:**

1. **Never commit credentials to git:**
   ```bash
   # Add to .gitignore
   echo "gcs-credentials.json" >> .gitignore
   echo "*.secret" >> .gitignore
   echo "config.yaml" >> .gitignore  # if it has real credentials
   ```

2. **Use environment variables** for sensitive data
3. **Rotate GCS credentials** periodically
4. **Limit GCS permissions** to specific buckets only

---

## Support

**Issues with the code:**
- GitHub Issues: https://github.com/YOUR_USERNAME/flux-lora-training/issues

**RunPod support:**
- Discord: https://discord.gg/runpod
- Docs: https://docs.runpod.io/

**GCS support:**
- Docs: https://cloud.google.com/storage/docs

---

## Quick Reference

### Essential Commands

```bash
# Setup
bash setup_cloud.sh

# Train
python main.py --mode full --config /workspace/runtime_config.yaml

# Monitor
nvidia-smi
tail -f training.log

# Download checkpoint
gsutil -m cp -r gs://BUCKET/lora-checkpoints/final/ ./

# Stop pod (save money!)
# Use RunPod web interface
```

### File Locations

- **Config:** `/workspace/runtime_config.yaml`
- **Checkpoints:** `/workspace/outputs/checkpoints/`
- **Training data:** `/workspace/data/train/`
- **Raw images:** `/workspace/data/raw/`
- **Logs:** `/workspace/training.log`

---

**Happy Training! 🚀**
