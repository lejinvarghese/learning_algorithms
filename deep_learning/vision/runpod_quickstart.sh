#!/bin/bash
# RunPod Quick Start Script
# Run this in your RunPod terminal to get started quickly

set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║     FLUX LoRA Training - RunPod Quick Start             ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Check if we're in the right directory
if [ ! -f "main.py" ]; then
    echo "❌ Error: main.py not found. Please cd to the project directory first."
    exit 1
fi

# Step 1: Run setup
echo "📦 Step 1/4: Running setup script..."
bash setup_cloud.sh

echo ""
echo "🔑 Step 2/4: Checking credentials..."

# Check DeviantArt credentials
if [ -z "$DEVIANTART_URL" ] || [ -z "$DEVIANTART_CLIENT_ID" ] || [ -z "$DEVIANTART_CLIENT_SECRET" ]; then
    echo "⚠️  DeviantArt credentials not found in environment variables"
    echo ""
    echo "Please set these environment variables in RunPod:"
    echo "  DEVIANTART_URL=https://www.deviantart.com/YOUR_USERNAME/favourites"
    echo "  DEVIANTART_CLIENT_ID=your_client_id"
    echo "  DEVIANTART_CLIENT_SECRET=your_client_secret"
    echo ""
    echo "Or set them now:"
    read -p "DeviantArt URL: " DEVIANTART_URL
    read -p "Client ID: " DEVIANTART_CLIENT_ID
    read -p "Client Secret: " DEVIANTART_CLIENT_SECRET

    export DEVIANTART_URL
    export DEVIANTART_CLIENT_ID
    export DEVIANTART_CLIENT_SECRET
fi

# Check GCS credentials
if [ -z "$GCS_BUCKET" ]; then
    echo "⚠️  GCS_BUCKET not set. Checkpoint upload will be disabled."
    read -p "Enter GCS bucket name (or press Enter to skip): " GCS_BUCKET
    if [ ! -z "$GCS_BUCKET" ]; then
        export GCS_BUCKET
    fi
fi

if [ ! -f "/workspace/gcs-credentials.json" ] && [ -z "$GOOGLE_APPLICATION_CREDENTIALS" ]; then
    echo "⚠️  GCS credentials not found. Upload will be disabled."
    echo "To enable GCS upload, upload gcs-credentials.json to /workspace/"
fi

echo ""
echo "📝 Step 3/4: Creating runtime configuration..."

# Create runtime config
cat > /workspace/runtime_config.yaml << EOF
project_name: "flux-lora-runpod-$(date +%Y%m%d-%H%M)"
output_dir: "/workspace/outputs"
data_dir: "/workspace/data"

model_name: "black-forest-labs/FLUX.2-klein-base-9B"

lora_rank: 16
lora_alpha: 16.0
lora_dropout: 0.1

learning_rate: 0.0001
batch_size: 1
num_epochs: 3
gradient_accumulation_steps: 4
mixed_precision: "bf16"

deviantart_url: "$DEVIANTART_URL"
deviant_client_id: "$DEVIANTART_CLIENT_ID"
deviant_client_secret: "$DEVIANTART_CLIENT_SECRET"
max_images: 200

resolution: 1024
use_bucketing: true
bucket_step: 64

caption_mode: "trigger"

use_wandb: ${WANDB_API_KEY:+true}
wandb_project: "flux-lora-runpod"

use_gcs: ${GCS_BUCKET:+true}
gcs_bucket: "${GCS_BUCKET:-}"
gcs_prefix: "lora-checkpoints"
gcs_credentials_path: "/workspace/gcs-credentials.json"
EOF

echo "✓ Configuration saved to /workspace/runtime_config.yaml"

echo ""
echo "🚀 Step 4/4: Ready to start training!"
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║                   Training Options                       ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Choose what to do:"
echo ""
echo "1) Run full pipeline (scrape + process + train)"
echo "2) Scrape images only"
echo "3) Process images only"
echo "4) Train only"
echo "5) Show configuration"
echo "6) Test GPU"
echo "7) Exit"
echo ""
read -p "Enter choice [1-7]: " choice

case $choice in
    1)
        echo ""
        echo "▶️  Starting full pipeline..."
        python main.py --mode full --config /workspace/runtime_config.yaml 2>&1 | tee /workspace/training.log
        ;;
    2)
        echo ""
        echo "▶️  Starting scraper..."
        python main.py --mode scrape --config /workspace/runtime_config.yaml
        ;;
    3)
        echo ""
        echo "▶️  Starting processor..."
        python main.py --mode process --config /workspace/runtime_config.yaml
        ;;
    4)
        echo ""
        echo "▶️  Starting training..."
        python main.py --mode train --config /workspace/runtime_config.yaml 2>&1 | tee /workspace/training.log
        ;;
    5)
        echo ""
        echo "Current configuration:"
        cat /workspace/runtime_config.yaml
        ;;
    6)
        echo ""
        echo "GPU Information:"
        nvidia-smi
        echo ""
        echo "Testing PyTorch CUDA:"
        python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
        ;;
    7)
        echo "Exiting..."
        exit 0
        ;;
    *)
        echo "Invalid choice. Run this script again to start."
        exit 1
        ;;
esac

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║                    Process Complete!                     ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# If GCS is enabled, show how to download
if [ ! -z "$GCS_BUCKET" ]; then
    echo "📦 Checkpoints uploaded to GCS:"
    echo "   gs://$GCS_BUCKET/lora-checkpoints/"
    echo ""
    echo "Download with:"
    echo "   gsutil -m cp -r gs://$GCS_BUCKET/lora-checkpoints/final/ ./my-lora/"
    echo ""
fi

# Show local checkpoint location
if [ -d "/workspace/outputs/checkpoints/final" ]; then
    echo "💾 Local checkpoints:"
    echo "   /workspace/outputs/checkpoints/final/"
    echo ""
    echo "Download via RunPod web interface or scp"
    echo ""
fi

echo "Happy generating! 🎨"
