#!/bin/bash
# Cloud GPU Setup Script for RunPod/Vast.ai/Lambda Labs
# This script sets up the environment for FLUX LoRA training

set -e  # Exit on error

echo "========================================"
echo "FLUX LoRA Training - Cloud Setup"
echo "========================================"

# Update system packages
echo "Updating system packages..."
apt-get update -qq
apt-get install -y git wget curl jq

# Install Python dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip setuptools wheel

# Install PyTorch (adjust for your CUDA version if needed)
echo "Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
echo "Installing other dependencies..."
pip install -r requirements.txt

# Install GCS library
echo "Installing Google Cloud Storage library..."
pip install google-cloud-storage

# Create workspace directories
echo "Creating workspace directories..."
mkdir -p /workspace/data/raw
mkdir -p /workspace/data/train
mkdir -p /workspace/outputs/checkpoints
mkdir -p /workspace/outputs/validation

# Load environment variables from RunPod secrets/env
echo "Setting up configuration from environment..."

# Create config from environment variables
python3 << 'EOF'
import os
import yaml

# Load base config
with open('runpod_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Override with environment variables
if os.getenv('DEVIANTART_URL'):
    config['deviantart_url'] = os.getenv('DEVIANTART_URL')
if os.getenv('DEVIANTART_CLIENT_ID'):
    config['deviant_client_id'] = os.getenv('DEVIANTART_CLIENT_ID')
if os.getenv('DEVIANTART_CLIENT_SECRET'):
    config['deviant_client_secret'] = os.getenv('DEVIANTART_CLIENT_SECRET')
if os.getenv('GCS_BUCKET'):
    config['gcs_bucket'] = os.getenv('GCS_BUCKET')
if os.getenv('WANDB_API_KEY'):
    config['use_wandb'] = True

# Save runtime config
with open('/workspace/runtime_config.yaml', 'w') as f:
    yaml.dump(config, f)

print("✓ Configuration created at /workspace/runtime_config.yaml")
EOF

# Setup GCS credentials if provided
if [ ! -z "$GOOGLE_APPLICATION_CREDENTIALS" ]; then
    echo "✓ GCS credentials found at: $GOOGLE_APPLICATION_CREDENTIALS"
elif [ -f "/workspace/gcs-credentials.json" ]; then
    export GOOGLE_APPLICATION_CREDENTIALS="/workspace/gcs-credentials.json"
    echo "✓ Using GCS credentials from /workspace/gcs-credentials.json"
else
    echo "⚠ No GCS credentials found. Cloud upload will be disabled."
fi

# Setup W&B if API key is provided
if [ ! -z "$WANDB_API_KEY" ]; then
    wandb login "$WANDB_API_KEY"
    echo "✓ Logged into Weights & Biases"
else
    echo "⚠ WANDB_API_KEY not set. W&B logging disabled."
fi

# Display GPU info
echo ""
echo "========================================"
echo "GPU Information:"
echo "========================================"
nvidia-smi

# Display configuration summary
echo ""
echo "========================================"
echo "Configuration Summary:"
echo "========================================"
python3 << 'EOF'
import yaml
try:
    with open('/workspace/runtime_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    print(f"Project: {config['project_name']}")
    print(f"Model: {config['model_name']}")
    print(f"Resolution: {config['resolution']}")
    print(f"Epochs: {config['num_epochs']}")
    print(f"Batch Size: {config['batch_size']}")
    print(f"GCS Upload: {'Enabled' if config.get('use_gcs') else 'Disabled'}")
    print(f"W&B Logging: {'Enabled' if config.get('use_wandb') else 'Disabled'}")
except Exception as e:
    print(f"Error reading config: {e}")
EOF

echo ""
echo "========================================"
echo "Setup Complete!"
echo "========================================"
echo ""
echo "To start training, run:"
echo "  python main.py --mode full --config /workspace/runtime_config.yaml"
echo ""
echo "Or run individual stages:"
echo "  python main.py --mode scrape --config /workspace/runtime_config.yaml"
echo "  python main.py --mode process --config /workspace/runtime_config.yaml"
echo "  python main.py --mode train --config /workspace/runtime_config.yaml"
echo ""
