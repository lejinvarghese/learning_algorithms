#!/usr/bin/env bash
set -euo pipefail

# Run from vision/ after installing the local helper dependency:
#   python -m pip install runpod python-dotenv
#   export HF_TOKEN=... DEVIANTART_CLIENT_ID=... DEVIANTART_CLIENT_SECRET=...
#   bash scripts/runpod_full_pipeline.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
: "${RUNPOD_API_KEY:?Set RUNPOD_API_KEY before starting}"
: "${HF_TOKEN:?Set HF_TOKEN before starting}"
: "${DEVIANTART_CLIENT_ID:?Set DEVIANTART_CLIENT_ID before starting}"
: "${DEVIANTART_CLIENT_SECRET:?Set DEVIANTART_CLIENT_SECRET before starting}"

API=(python3 scripts/runpod_api.py)
POD_ID="${POD_ID:-$(${API[@]} create --name flux2-full-pipeline-one-epoch)}"
KEEP_POD="${KEEP_POD:-0}"

cleanup() {
  if [[ "$KEEP_POD" != "1" ]]; then
    "${API[@]}" terminate "$POD_ID" || true
  else
    echo "Keeping pod $POD_ID (set POD_ID=$POD_ID to reuse it)."
  fi
}
trap cleanup EXIT

"${API[@]}" wait "$POD_ID" --timeout 600

COPYFILE_DISABLE=1 tar czf /tmp/vision-runpod.tar.gz \
  -C "$ROOT" src main.py infer.py requirements.txt scripts
"${API[@]}" upload "$POD_ID" /tmp/vision-runpod.tar.gz /workspace/vision-runpod.tar.gz
"${API[@]}" upload "$POD_ID" "$ROOT/runpod_one_epoch.yaml" /workspace/runpod_one_epoch.yaml
"${API[@]}" exec "$POD_ID" -- sh -c \
  'mkdir -p /workspace/vision && tar xzf /workspace/vision-runpod.tar.gz -C /workspace/vision'

"${API[@]}" exec "$POD_ID" -- sh -c \
  'nohup bash /workspace/vision/scripts/runpod_setup.sh > /workspace/setup.log 2>&1 &'
echo "Installing pinned runtime dependencies..."
while true; do
  if "${API[@]}" exec "$POD_ID" -- test -f /workspace/setup.done >/dev/null 2>&1; then
    break
  fi
  if "${API[@]}" exec "$POD_ID" -- test -f /workspace/setup.failed >/dev/null 2>&1; then
    echo "RunPod setup failed; inspect /workspace/setup.log on pod $POD_ID" >&2
    "${API[@]}" exec "$POD_ID" -- tail -80 /workspace/setup.log >&2 || true
    exit 1
  fi
  sleep 15
done

DA_ID="$DEVIANTART_CLIENT_ID" DA_SECRET="$DEVIANTART_CLIENT_SECRET" HF_TOKEN="$HF_TOKEN" \
  "${API[@]}" exec \
  --env "DEVIANTART_CLIENT_ID=$DEVIANTART_CLIENT_ID" \
  --env "DEVIANTART_CLIENT_SECRET=$DEVIANTART_CLIENT_SECRET" \
  --env "HF_TOKEN=$HF_TOKEN" "$POD_ID" -- sh -c \
  'cd /workspace/vision && nohup sh -c "python3 main.py --mode full --config /workspace/runpod_one_epoch.yaml > /workspace/pipeline.log 2>&1; code=\$?; if [ \$code -eq 0 ]; then touch /workspace/pipeline.done; else touch /workspace/pipeline.failed; fi; exit \$code" >/dev/null 2>&1 &'

echo "Running fresh scrape/process/one-epoch training on pod $POD_ID..."
while true; do
  if "${API[@]}" exec "$POD_ID" -- test -f /workspace/outputs_fresh/checkpoints/final/adapter_model.safetensors >/dev/null 2>&1; then
    break
  fi
  if "${API[@]}" exec "$POD_ID" -- test -f /workspace/pipeline.failed >/dev/null 2>&1; then
    echo "Pipeline failed; recent log:" >&2
    "${API[@]}" exec "$POD_ID" -- tail -100 /workspace/pipeline.log >&2 || true
    exit 1
  fi
  sleep 30
done

echo "Training complete; running LoRA inference..."
DA_ID="$DEVIANTART_CLIENT_ID" DA_SECRET="$DEVIANTART_CLIENT_SECRET" HF_TOKEN="$HF_TOKEN" \
  "${API[@]}" exec --env "HF_TOKEN=$HF_TOKEN" "$POD_ID" -- sh -c \
  'cd /workspace/vision && nohup python3 infer.py --lora /workspace/outputs_fresh/checkpoints/final --prompt "aesthetic style, a cyberpunk city street after rain, neon lights, cinematic composition" --output /workspace/fresh-lora.png --steps 28 --guidance-scale 4.0 --seed 42 > /workspace/infer.log 2>&1 &'

until "${API[@]}" exec "$POD_ID" -- test -f /workspace/fresh-lora.png >/dev/null 2>&1; do
  sleep 15
done
"${API[@]}" download "$POD_ID" /workspace/fresh-lora.png "$ROOT/fresh-lora.png"
echo "Saved $ROOT/fresh-lora.png"
