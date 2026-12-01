# FloraMind TPU — Production Google Cloud TPU VM Deployment & Sprint Submission Guide

This guide walks you through provisioning a real **Google Cloud TPU VM (`v5litepod-4` or `v6e-4 Trillium`)**, running native **PyTorch + TorchTPU (`torch_xla` PJRT)** training & teacher-student distillation, capturing **XProf** traces, exporting **LiteRT (`.tflite`)** edge models, and deploying the live **FloraMind TPU** production demo for your **Google Cloud TPU Sprint** submission.

---

## 1. Provision a Google Cloud TPU VM (`v5e` or `v6e Trillium`)

Set your Google Cloud project and zone:
```bash
export PROJECT_ID="my-project-45563-tpusprint"
export ZONE="us-central1-a"        # or us-east1-d / europe-west4-b depending on TPU quota
export TPU_NAME="floramind-tpu-v5e"
export BUCKET_NAME="gs://my-project-45563-tpusprint-floramind"
export ACCELERATOR_TYPE="v5litepod-4"   # or v6e-4 for Trillium
export RUNTIME_VERSION="v2-alpha-tpuv5-lite"  # or v2-alpha-tpuv6e for Trillium

gcloud config set project "${PROJECT_ID}"
gcloud services enable tpu.googleapis.com storage.googleapis.com run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# Create Cloud Storage bucket for checkpoints, LiteRT edge artifacts & XProf traces
gcloud storage buckets create "${BUCKET_NAME}" --location=us-central1 || true

# Create the Cloud TPU VM (add --spot for 65-70% lower Spot/Preemptible training cost)
gcloud compute tpus tpu-vm create "${TPU_NAME}" \
  --zone="${ZONE}" \
  --accelerator-type="${ACCELERATOR_TYPE}" \
  --version="${RUNTIME_VERSION}"
```

SSH into the Cloud TPU VM with port forwarding for both the **FloraMind 6-Studio Web/PWA (`8000`)** and **XProf / TensorBoard (`6006` & `9012`)**:
```bash
gcloud compute tpus tpu-vm ssh "${TPU_NAME}" \
  --zone="${ZONE}" \
  -- -L 8000:localhost:8000 -L 6006:localhost:6006 -L 9012:localhost:9012
```

---

## 2. Install Native PyTorch + TorchTPU (`torch_xla[tpu]`) & LiteRT Torch

Inside the Cloud TPU VM:
```bash
# Clone or upload the FloraMindTPU repository, then enter the directory
cd FloraMindTPU

# Install native PyTorch + TorchTPU (PJRT) + LiteRT Torch + FastAPI dependencies
pip install --upgrade pip
pip install torch torch_xla[tpu] -f https://storage.googleapis.com/libtpu-releases/index.html
pip install ai-edge-torch tensorboard tensorboard-plugin-profile
pip install -r requirements.txt

# Optional: Enable live Google Gemini 2.5 Flash grounding in Studio 5 (Assistant)
export GEMINI_API_KEY="your-google-ai-studio-api-key"
```

Verify that `TPUDeviceManager` detects Google Cloud TPU natively:
```bash
export PJRT_DEVICE=TPU
python3 -c "from floramind_tpu.tpu import TPUDeviceManager; dm = TPUDeviceManager(); print(dm.get_hardware_metadata())"
```
Expected output shows `"is_tpu": true`, `"device_type": "TPU_XLA"`, `"precision_mode": "bfloat16"`, and `"xla_zero_recompilation_enforced": true`.

---

## 3. Run Native TorchTPU Training, Distillation, XProf & LiteRT Export

### Option A: One-Command Cloud TPU Sprint Runbook
```bash
bash scripts/run_cloud_tpu_vm.sh
```

### Option B: Custom Scale Training on Real Agricultural Datasets (PlantVillage / PlantDoc / Field Crops)
Place any labeled `ImageFolder`-style dataset under `data/plant_dataset/<species_or_disease>/` and pass `--real-data-dir` (or run with our multi-crop synthetic + longitudinal generator):
```bash
export PJRT_DEVICE=TPU
export XLA_USE_BF16=1

python3 scripts/train_and_benchmark_tpu.py \
  --epochs 10 \
  --batch-size 64 \
  --samples 512
```

This produces:
1. **TPU-Trained Checkpoints & SHA-256 Manifest:** `artifacts/checkpoints/` (`floramind_teacher_vision.pt`, `floramind_student_distilled.pt`, `floramind_temporal_forecaster.pt`, `checkpoint_manifest.json`)
2. **LiteRT Edge Mobile Artifacts:** `artifacts/litert_edge/` (`floramind_student_litert.tflite` via `ai-edge-torch`, plus FP16 and INT8 quantized bundles)
3. **Real Recovery Time-Lapse GIFs & Homography Filmstrips:** `artifacts/demo_media/`
4. **TPU Sprint Observatory Benchmark Report:** `artifacts/benchmarks/tpu_sprint_benchmarks.json`

### Inspect Live XProf Traces in TensorBoard
```bash
tensorboard --logdir=./artifacts/benchmarks --port=6006 --bind_all
```
Open `http://localhost:6006/#profile` and capture a profile from `localhost:9012` while `train_and_benchmark_tpu.py` runs to view MXU utilization, HBM bandwidth, `MpDeviceLoader` overlap, and zero XLA recompilations.

---

## 4. Deploy the Production Demo Server (Cloud TPU VM or Google Cloud Run)

### Option A: Run Directly on the Cloud TPU VM
```bash
uvicorn floramind_tpu.api.app:app --host 0.0.0.0 --port 8000
```
Access the live 6-Studio Web/PWA at `http://localhost:8000` (via the SSH tunnel) and the OpenAPI docs at `http://localhost:8000/docs`.

### Option B: Deploy Globally to Google Cloud Run (Serverless Production Demo URL)
```bash
gcloud run deploy floramind-tpu \
  --source . \
  --region us-central1 \
  --memory 4Gi \
  --cpu 2 \
  --allow-unauthenticated
```
Cloud Run builds the included `Dockerfile` with your TPU-trained weights, LiteRT artifacts, and 6-Studio PWA baked in, giving you a public HTTPS production demo URL for Google Cloud TPU Sprint judges.

---

## 5. Google Cloud TPU Sprint Demo Script (3-Minute Judge Walkthrough)

1. **Studio 1 — Universal Plant Scanner (`/`):** Select **Tomato Early Blight** (or upload any plant/crop photo and type any species name in the open-world field). Highlight the annotated lesion segmentation overlay, **9 Universal Symptom Primitives**, quantitative `ExG`/`VARI`/`ALAP %` HUD, **VPD & Fungal DSV microclimate risk**, **4-Step IPM Remediation Plan**, and mandatory **Human/Pet Toxicity & Non-Diagnosis badges**.
2. **Studio 2 — 30-Day Counterfactual Simulator:** Move the **Intervention Start Day** slider from Day 1 to Day 10 and adjust **Humidity %** to watch `FloraMindTemporalForecaster` recalculate the Untreated vs. Recommended IPM vs. Optimal Cultivation curves live (explicitly badged `AI-SIMULATED PROBABILISTIC FORECAST`).
3. **Studio 3 — Real Plant Recovery Time-Lapse:** Show the ORB/RANSAC homography-aligned **Day 1 → Day 3 → Day 7 → Day 14** Tomato recovery sequence (`REAL RECORDED OBSERVATION`), $\Delta \text{ALAP}\%$, $\Delta \text{ExG}$, and the **Forecast vs. Actual Observed Recovery Validation Curve**.
4. **Studio 4 — Multi-Plant Farm Dashboard & Continual TPU Adaptation:** Show the **Solanaceae Zone A Contagion Alert** (Tomato blight warning neighboring Potato Row 1) and register a new custom crop to demonstrate **On-Demand TorchTPU Head Fine-Tuning** in milliseconds.
5. **Studio 5 — Multilingual & Voice Botanical RAG Assistant:** Switch languages (`English`, `Español`, `हिन्दी`, `বাংলা`, `Français`, `العربية`, `日本語`), toggle **Beginner vs. Expert**, and preview the 4 interactive care guides.
6. **Studio 6 — TPU Sprint, XProf & LiteRT Observatory:** Showcase zero XLA recompilations, `10.0×` Teacher→Student distillation compression (`<1 MB` LiteRT/INT8 edge bundle), XProf step-trace breakdown, and **76% cloud cost savings vs. pure Cloud TPU (`91.6%` vs. A100 GPU)** via our Confidence-Gated Hybrid Edge-to-Cloud Cascade.
