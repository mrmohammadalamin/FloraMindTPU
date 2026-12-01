#!/usr/bin/env bash
# ==============================================================================
# FloraMind TPU — Google Cloud TPU VM (`v5litepod-4` / `v6e-4 Trillium`)
# Provisioning, TorchTPU (`torch_xla` PJRT) Training, XProf & LiteRT Runbook
# ==============================================================================
set -euo pipefail

export GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:-my-project-45563-tpusprint}"
export FLORAMIND_GCS_BUCKET="${FLORAMIND_GCS_BUCKET:-gs://my-project-45563-tpusprint-floramind}"
export PJRT_DEVICE=TPU
export XLA_USE_BF16=1
export FLORAMIND_XPROF_PORT="${FLORAMIND_XPROF_PORT:-9012}"

echo "=================================================================="
echo " FloraMind TPU — Native PyTorch + TorchTPU (torch_xla PJRT) Run"
echo " PJRT_DEVICE=${PJRT_DEVICE} | XLA_USE_BF16=${XLA_USE_BF16}"
echo "=================================================================="

# 1. Install PyTorch + TorchTPU (torch_xla[tpu]) & LiteRT Torch on Cloud TPU VM
# Uncomment on a fresh Cloud TPU VM (Ubuntu / TPU VM runtime):
# pip install --upgrade pip
# pip install torch torch_xla[tpu] -f https://storage.googleapis.com/libtpu-releases/index.html
# pip install ai-edge-torch -r requirements.txt

# 2. Verify TPU topology & PJRT runtime visibility
python3 -c "
from floramind_tpu.tpu import TPUDeviceManager
dm = TPUDeviceManager(prefer_bf16=True)
print('Hardware Metadata:', dm.get_hardware_metadata())
"

# 3. Execute Multi-Task Vision Teacher Training, Teacher->Student Distillation,
#    Temporal Forecaster Training, LiteRT Export, and XProf/Cost Benchmarking
python3 scripts/train_and_benchmark_tpu.py \
  --epochs 8 \
  --batch-size 64 \
  --samples 256

# 4. Run full automated verification suite
python3 -m pytest -v

echo "✅ FloraMind TPU training, LiteRT export, and benchmarks complete."
echo "   Benchmarks: artifacts/benchmarks/tpu_sprint_benchmarks.json"
echo "   LiteRT Edge: artifacts/litert_edge/"
echo "   Start Web/PWA Studio: uvicorn floramind_tpu.api.app:app --host 0.0.0.0 --port 8000"
