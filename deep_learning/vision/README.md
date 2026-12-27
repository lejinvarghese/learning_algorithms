# FLUX LoRA Personal Taste Training Pipeline

Train personalized FLUX LoRA adapters from your DeviantArt favorites. Optimized for RunPod deployment with automatic GCS checkpoint saving.

## ✨ Features

- 🎨 **DeviantArt Scraping** - Automatically download images from your favorites
- 🤖 **Captioning** - Plain, short and detailed captions from Qwen2-VL
- 🚀 **FLUX.2 Training** - Flow matching with the Qwen3 text encoder
- ☁️ **Cloud Ready** - One-command RunPod deployment
- 💾 **GCS Integration** - Automatic checkpoint upload to Google Cloud Storage
- 📊 **W&B Monitoring** - Track training progress in real-time

## 🔁 Weekly pipeline

**First time only**, from this folder (`deep_learning/vision`):

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

Then put `DEVIANTART_CLIENT_ID`, `DEVIANTART_CLIENT_SECRET`, `RUNPOD_API_KEY` and `HF_TOKEN`
(with write access, to publish) in `.env`.

**Every week:**

```bash
# 1. Download favourites, caption, train on RunPod, compare with the base model
venv/bin/python scripts/runpod_full_pipeline.py

# 2. Look at runs/<date>/comparison/comparison.png

# 3. If you like it, publish to Hugging Face
venv/bin/python scripts/publish_lora.py runs/<date> --upload
```

Training and comparing took about 75 minutes for 690 images on an A40. Keep this machine awake and
online throughout (on a Mac, put `caffeinate -i` in front of the first command).

Latest published result, same prompts and seed ("final" is the published LoRA):

![Base model compared with the LoRA](https://huggingface.co/lv12/flux2-klein-aesthetic-lora/resolve/main/comparison.png)

What step 1 does:

| Stage | Where | What it does |
|---|---|---|
| Scrape | this machine | Downloads new favourites, with their tags, into `data/raw` |
| Filter | this machine | Skips the blurred previews DeviantArt serves for restricted posts |
| Caption | this machine | Qwen2-VL: a plain, a short and a detailed caption per image; cached |
| Train | RunPod | Trains a new LoRA from the base model on all current favourites |
| Compare | RunPod | Renders the base model and up to three checkpoints with the same prompts and seed |
| Download | this machine | `runs/<date>/`: comparison grid, compared checkpoints, log, config |

Only two folders hold generated files, and git ignores both:

```
data/raw/            your favourites and manifest.json
data/train/          resized images with captions; rebuilt every run
data/captions.jsonl  caption cache, so only new images are captioned
runs/<date>/         one folder per training run; delete old ones freely
```

All settings are in `runpod_weekly.yaml`. The pod is terminated when the run
ends, fails or passes `--max-hours`, but only while this machine stays awake and online.

```bash
venv/bin/python scripts/runpod_full_pipeline.py --prepare-only   # data stages only, free
venv/bin/python scripts/runpod_full_pipeline.py --max-steps 4    # cheap end-to-end check
venv/bin/python -m pytest tests/test_pipeline.py tests/test_flow_objective.py
```

Update only the Hugging Face model card, or export a LoRA as a single file for tools such as mflux:

```bash
venv/bin/python scripts/publish_lora.py runs/<date> --upload --card-only
venv/bin/python scripts/export_lora.py runs/<date>/checkpoints/final my_lora.safetensors
```

Captions use no trigger word, so the style applies to ordinary prompts such as "a woman".
Diffusers ignores the rsLoRA setting in these checkpoints; `infer.py` and the comparison correct
for it, so use them (or multiply the adapter weight by `sqrt(rank)`) to get the trained strength.

## 🚀 Quick Start

### Local Development

```bash
# Clone repository
git clone <your-repo-url>
cd vision

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Configure (edit with your credentials)
cp config.yaml my_config.yaml

# Run full pipeline
python main.py --mode full --config my_config.yaml
```

### RunPod Deployment (Recommended)

**5-Minute Setup:**

1. **Create RunPod Pod**
   - GPU: RTX 4090 (24GB) or A100 (40GB+)
   - Template: RunPod PyTorch 2.1
   - Container Disk: 50GB

2. **Set Environment Variables** in RunPod:
   ```bash
   DEVIANTART_URL=https://www.deviantart.com/YOUR_USERNAME/favourites
   DEVIANTART_CLIENT_ID=your_client_id
   DEVIANTART_CLIENT_SECRET=your_client_secret
   GCS_BUCKET=your-bucket-name
   WANDB_API_KEY=your_wandb_key  # optional
   ```

3. **Deploy**:
   ```bash
   cd /workspace
   git clone <your-repo-url> flux-lora-training
   cd flux-lora-training

   # Upload gcs-credentials.json to /workspace/

   # Run quick start
   bash runpod_quickstart.sh
   ```

**That's it!** The script will install dependencies, configure everything, and give you a menu to start training.

**Cost:** ~$1.50 for a complete training run (200 images, 3 epochs, ~2 hours)

## 📋 Prerequisites

### For DeviantArt Scraping
1. Create app at https://www.deviantart.com/developers/
2. Get `client_id` and `client_secret`

### For GCS Checkpoint Saving
1. Create GCS bucket: https://console.cloud.google.com/storage
2. Create service account with Storage Admin role
3. Download credentials JSON

**Detailed GCS setup:**
```bash
# Create bucket
gcloud storage buckets create gs://your-lora-checkpoints --location=us-central1

# Create service account
gcloud iam service-accounts create runpod-lora --display-name="RunPod LoRA"

# Grant permissions
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
    --member="serviceAccount:runpod-lora@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/storage.objectAdmin"

# Download credentials
gcloud iam service-accounts keys create gcs-credentials.json \
    --iam-account=runpod-lora@YOUR_PROJECT_ID.iam.gserviceaccount.com
```

## 📁 Project Structure

```
flux-lora-training/
├── main.py                    # Main entry point
├── requirements.txt           # Python dependencies
├── config.yaml               # Configuration template
├── runpod_config.yaml        # RunPod-optimized config
│
├── src/
│   ├── config.py            # Configuration management
│   ├── scraper.py           # DeviantArt OAuth2 scraper
│   ├── processor.py         # Image processing & blur filter
│   ├── captioner.py         # Qwen2-VL captions
│   ├── evaluate.py          # Same-seed checkpoint comparison
│   ├── dataset.py           # PyTorch dataset with bucketing
│   ├── trainer.py           # FLUX LoRA trainer
│   └── cloud_storage.py     # GCS integration
│
├── docs/
│   ├── RUNPOD_DEPLOYMENT.md # Complete deployment guide
│   └── VALIDATION_REPORT.md # Code validation results
│
├── tests/
│   ├── test_code.py         # Module tests
│   ├── validate_pipeline.py # End-to-end validation
│   └── test_config.yaml     # Test configuration
│
├── setup_cloud.sh           # Cloud environment setup
├── runpod_quickstart.sh     # Interactive quick start
└── Dockerfile               # Container definition
```

## 🎯 Usage Modes

```bash
# Full pipeline on one GPU machine (scrape → process → train → compare)
python main.py --mode full --config config.yaml

# Individual stages
python main.py --mode scrape --config config.yaml   # Download images
python main.py --mode process --config config.yaml  # Process & caption
python main.py --mode train --config config.yaml    # Train LoRA
python main.py --mode compare --config config.yaml  # Base vs. checkpoints
```

## ⚙️ Configuration

Key settings in `config.yaml`:

```yaml
# Model
model_name: "black-forest-labs/FLUX.2-klein-base-9B"
lora_rank: 16
lora_alpha: 16.0

# Training
num_epochs: 3
batch_size: 1
learning_rate: 0.0001
mixed_precision: "bf16"

# Data
max_images: 200
resolution: 1024
caption_mode: "qwen"  # or "blip", "trigger"

# Cloud Storage
use_gcs: true
gcs_bucket: "your-bucket-name"
```

## 🎨 Using Your Trained LoRA

### Download from GCS

```bash
gsutil -m cp -r gs://your-bucket/lora-checkpoints/final/ ./my-lora/
```

### Generate Images

The published adapter is available at [lv12/flux2-klein-aesthetic-lora](https://huggingface.co/lv12/flux2-klein-aesthetic-lora). By default, `infer.py` downloads that adapter automatically:

```bash
python infer.py \
  --prompt "a woman" \
  --output output.png \
  --steps 28 \
  --guidance-scale 4.0
```

Use `--lora ./my-lora` for a local adapter, or `--no-lora` for a base-model comparison.

## 📚 Documentation

- **[RunPod Deployment Guide](docs/RUNPOD_DEPLOYMENT.md)** - Complete deployment walkthrough
- **[Validation Report](docs/VALIDATION_REPORT.md)** - Code testing and validation results
- **[Test Scripts](tests/)** - Validation and testing utilities

## 💡 Next Steps

### 1. First-Time Setup
```bash
# Validate codebase
python tests/validate_pipeline.py

# Test with small dataset
# Edit tests/test_config.yaml
python main.py --mode full --config tests/test_config.yaml
```

### 2. Production Training
```bash
# Option A: Local (requires GPU)
python main.py --mode full --config config.yaml

# Option B: RunPod (recommended)
# Follow RunPod Quick Start above
bash runpod_quickstart.sh
```

### 3. After Training
```bash
# Download checkpoints from GCS
gsutil -m cp -r gs://your-bucket/lora-checkpoints/final/ ./my-lora/

# Test the published LoRA with the exact FLUX.2 Klein base used for training
python infer.py --prompt "a woman" --output test.png
```

### 4. Iterate & Improve
- Adjust LoRA rank (8, 16, 32)
- Experiment with learning rate and epochs
- Train on different image collections

## 🔧 Troubleshooting

### Out of Memory
```yaml
batch_size: 1
resolution: 768  # reduce from 1024
```

### GCS Upload Fails
```bash
# Verify credentials
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/gcs-credentials.json
gsutil ls gs://your-bucket/
```

## 💰 Cost Estimate

| Item | Cost |
|------|------|
| RunPod RTX 4090 (2.5 hrs) | $1.25 |
| GCS Storage (10GB/month) | $0.20 |
| **Total per training run** | **~$1.50** |

## 🤝 Contributing

Contributions welcome! Please check the issues and submit PRs.

## 📜 License

MIT License - See LICENSE file for details.

## 🙏 Credits

- **Black Forest Labs** - FLUX models
- **Stability AI** - Diffusion technology
- **HuggingFace** - diffusers, transformers, PEFT
- **DeviantArt** - API access
- **Google Cloud** - Cloud storage

---

**Ready to train?** See [RunPod Deployment Guide](docs/RUNPOD_DEPLOYMENT.md) for detailed instructions.

**Questions?** Check [Validation Report](docs/VALIDATION_REPORT.md) or open an issue.
