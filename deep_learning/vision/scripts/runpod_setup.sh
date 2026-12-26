#!/usr/bin/env bash
set -euo pipefail
trap 'touch /workspace/setup.failed' ERR

# Pin the known-good CUDA 12.4 pair used by the successful FLUX.2 inference
# pod. The image's older TorchVision build can fail while registering nms.
python3 -m pip install --no-cache-dir --force-reinstall \
  torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124

python3 -m pip install --no-cache-dir --no-deps \
  diffusers==0.43.0 transformers==5.27.1 accelerate==1.16.0 \
  peft==0.22.0 safetensors==0.8.0 huggingface_hub==2.8.0 \
  tokenizers==0.23.3 kernels==0.19.3 bitsandbytes==0.50.2
python3 -m pip install --no-cache-dir \
  python-dotenv aiohttp tqdm pyyaml numpy requests packaging filelock fsspec pillow \
  click hf-xet httpx2 regex typer anyio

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
