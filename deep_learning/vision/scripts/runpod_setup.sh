#!/usr/bin/env bash
set -euo pipefail
trap 'touch /workspace/setup.failed' ERR

# The RunPod PyTorch image already contains a compatible CUDA Torch/TorchVision
# pair. Do not let pip replace it while installing the model libraries.
python3 -m pip install --no-cache-dir --no-deps \
  diffusers==0.43.0 transformers==5.27.1 accelerate==1.16.0 \
  peft==0.22.0 safetensors==0.8.0 huggingface_hub==2.8.0 \
  tokenizers==0.23.3 kernels==0.19.3
python3 -m pip install --no-cache-dir python-dotenv aiohttp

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
