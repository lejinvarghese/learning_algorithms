#!/usr/bin/env bash
set -euo pipefail

# Install the known-good CUDA 12.4 pair first. Installing the unconstrained
# project requirements can replace these with incompatible Torch builds.
python3 -m pip install --no-cache-dir --force-reinstall \
  torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu124

python3 -m pip install --no-cache-dir \
  diffusers==0.43.0 transformers==5.27.1 accelerate==1.16.0 \
  peft==0.22.0 safetensors==0.8.0 huggingface_hub==2.8.0 \
  python-dotenv aiohttp

python3 - <<'PY'
import torch
import torchvision
import diffusers
import transformers
print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
print(f"torchvision={torchvision.__version__}")
print(f"diffusers={diffusers.__version__} transformers={transformers.__version__}")
PY

touch /workspace/setup.done
