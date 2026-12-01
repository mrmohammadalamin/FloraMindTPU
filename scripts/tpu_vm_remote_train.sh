#!/usr/bin/env bash
set -euo pipefail

echo "=================================================================="
echo " FloraMind TPU — Native Google Cloud TPU v6e Trillium Execution"
echo " Hostname: $(hostname) | Date: $(date -u)"
echo "=================================================================="

mkdir -p ~/FloraMindTPU
cd ~/FloraMindTPU

echo "[1/5] Downloading FloraMind TPU source from GCS..."
gcloud storage cp gs://my-project-45563-tpusprint-floramind/src/floramind_src.tar.gz .
tar -xzf floramind_src.tar.gz

echo "[2/5] Installing matching PyTorch 2.9.0 + TorchTPU (torch_xla[tpu]==2.9.0) & dependencies..."
python3 -m pip install --upgrade pip -q
python3 -m pip install -q --force-reinstall "torch==2.9.0" "torch_xla[tpu]==2.9.0" -f https://storage.googleapis.com/libtpu-releases/index.html
python3 -m pip install -q numpy pillow opencv-python-headless pyyaml fastapi uvicorn pydantic httpx pytest google-genai
echo "Checking installed TPU packages..."
python3 -m pip list | grep -iE 'torch|tpu|xla|litert' || true

echo "[3/5] Verifying live Google Cloud TPU PJRT device..."
export GOOGLE_CLOUD_PROJECT="my-project-45563-tpusprint"
export FLORAMIND_TPU_ZONE="us-east1-d"
export FLORAMIND_TPU_NAME="floramind-tpu-v6e"
export FLORAMIND_GCS_BUCKET="gs://my-project-45563-tpusprint-floramind"
export PJRT_DEVICE="TPU"
export XLA_USE_BF16="1"

python3 -c "
from floramind_tpu.tpu import TPUDeviceManager
dm = TPUDeviceManager(prefer_bf16=True, target_tpu_topology='v6e-1')
print('LIVE TPU METADATA:', dm.get_hardware_metadata())
assert dm.is_tpu, 'Expected live TPU_XLA device!'
"

echo "[4/5] Running native Cloud TPU v6e Multi-Task Training, Distillation, Temporal Forecast & Benchmarks..."
python3 scripts/train_and_benchmark_tpu.py \
  --epochs 8 \
  --batch-size 32 \
  --samples 256

echo "[5/5] Syncing TPU-trained checkpoints, LiteRT artifacts & benchmarks to GCS..."
gcloud storage cp -r artifacts/checkpoints artifacts/litert_edge artifacts/benchmarks artifacts/demo_media \
  gs://my-project-45563-tpusprint-floramind/tpu_v6e_run/

echo "=================================================================="
echo " COMPLETE! Real Cloud TPU v6e Trillium artifacts saved to:"
echo "   gs://my-project-45563-tpusprint-floramind/tpu_v6e_run/"
echo "=================================================================="
