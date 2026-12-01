# 🌿⚡ FloraMind TPU — AI-Powered Universal Plant Intelligence, Predictive Health Monitoring, Growth Simulation & Autonomous Remediation

<p align="center">
  <strong><em>Identify. Predict. Protect. Restore. Grow.</em></strong><br/>
  Google Cloud TPU Sprint — Open Track (Native PyTorch + TorchTPU <code>torch_xla</code> PJRT · Cloud TPU v6e Trillium · XProf · LiteRT Edge · Google Cloud Run)
</p>

<p align="center">
  <a href="https://floramind-tpu-641464845391.us-central1.run.app"><img src="https://img.shields.io/badge/Live_Demo-Google_Cloud_Run-10b981?style=for-the-badge&logo=googlecloud&logoColor=white" alt="Live Demo"/></a>
  <a href="https://www.youtube.com/watch?v=xMjZTLuT0Kw"><img src="https://img.shields.io/badge/Video_Demo-Watch_on_YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="YouTube Video Demo"/></a>
  <a href="https://floramind-tpu-641464845391.us-central1.run.app/docs"><img src="https://img.shields.io/badge/API_Docs-FastAPI_Swagger-38bdf8?style=for-the-badge&logo=fastapi&logoColor=white" alt="Swagger Docs"/></a>
  <a href="https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html"><img src="https://img.shields.io/badge/Interactive-Working_Flow_Mindmap-10b981?style=for-the-badge" alt="Interactive Working-Flow Mindmap"/></a>
  <a href="https://mrmohammadalamin.github.io/FloraMindTPU/floramind_tpu_interactive_mindmap.html"><img src="https://img.shields.io/badge/Interactive-Radial_Mindmap-a78bfa?style=for-the-badge" alt="Interactive Radial Mindmap"/></a>
  <img src="https://img.shields.io/badge/Trained_On-Cloud_TPU_v6e_Trillium_(xla:0)-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white" alt="Cloud TPU v6e"/>
  <img src="https://img.shields.io/badge/PyTorch_2.9_+_TorchTPU-0_XLA_Recompiles-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch TorchTPU"/>
  <img src="https://img.shields.io/badge/Cloud_Cost_Saved-91.6%25_vs_A100_GPU-f59e0b?style=for-the-badge" alt="Cost Optimization"/>
</p>

---

## 🔗 Quick Links & Live Deliverables

| Resource | Link / Location |
| :--- | :--- |
| 🌐 **Live Production 6-Studio Web / PWA Demo** | **https://floramind-tpu-641464845391.us-central1.run.app** |
| 🎬 **Live Video Demo (YouTube)** | **[▶ Watch FloraMind TPU Demo on YouTube](https://www.youtube.com/watch?v=xMjZTLuT0Kw)** · Script: [`docs/VIDEO_DEMO_SCRIPT.md`](docs/VIDEO_DEMO_SCRIPT.md) |
| 📘 **Live Interactive OpenAPI / Swagger Docs** | **https://floramind-tpu-641464845391.us-central1.run.app/docs** |
| 🌊 **Interactive Animated Working-Flow Mindmap** | **[Launch Live Working-Flow Mindmap (GitHub Pages)](https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html)** · [Cloud Run `/architecture`](https://floramind-tpu-641464845391.us-central1.run.app/architecture) · [`docs/architecture/floramind_tpu_solution_workflow_mindmap.html`](docs/architecture/floramind_tpu_solution_workflow_mindmap.html) |
| 🏗️ **Solution Architecture & Working-Flow Doc** | [`docs/architecture/SOLUTION_ARCHITECTURE_AND_WORKFLOW.md`](docs/architecture/SOLUTION_ARCHITECTURE_AND_WORKFLOW.md) |
| 🧠 **Interactive Radial Mindmap** | **[Launch Radial Mindmap (GitHub Pages)](https://mrmohammadalamin.github.io/FloraMindTPU/floramind_tpu_interactive_mindmap.html)** · Local: [`docs/floramind_tpu_interactive_mindmap.html`](docs/floramind_tpu_interactive_mindmap.html) |
| ✍️ **Medium Technical Article & Engineering Story** | **[Read Interactive HTML Blog (GitHub Pages / Medium Import)](https://mrmohammadalamin.github.io/FloraMindTPU/medium_blog_floramind_tpu.html)** · HTML: [`docs/medium_blog_floramind_tpu.html`](docs/medium_blog_floramind_tpu.html) · Markdown: [`docs/MEDIUM_ARTICLE_FLORAMIND_TPU.md`](docs/MEDIUM_ARTICLE_FLORAMIND_TPU.md) |
| 📚 **End-to-End Architecture & Dev Tutorial** | [`docs/TUTORIAL_AND_ARCHITECTURE_GUIDE.md`](docs/TUTORIAL_AND_ARCHITECTURE_GUIDE.md) |
| ☁️ **Google Cloud TPU VM & Cloud Run Runbook** | [`docs/TPU_SPRINT_DEPLOYMENT_AND_SUBMISSION.md`](docs/TPU_SPRINT_DEPLOYMENT_AND_SUBMISSION.md) |
| 📊 **Verified Cloud TPU v6e Benchmark Telemetry** | [`artifacts/benchmarks/tpu_sprint_benchmarks.json`](artifacts/benchmarks/tpu_sprint_benchmarks.json) · [Live JSON](https://floramind-tpu-641464845391.us-central1.run.app/api/v1/tpu/benchmarks) |

---

## 1. Executive Summary & Core Innovation

Most plant-scanner apps stop at returning a single species name or static disease label. **FloraMind TPU** closes the complete real-world agricultural feedback loop—**Detect → Predict → Remediate → Monitor → Recover**—for **any kind of plant, field crop, orchard tree, greenhouse vegetable, herb, or indoor houseplant worldwide**:

1. **Universal 3-Tier Plant & Symptom Recognition:** Combines a TPU-trained multi-task Vision Transformer (`FloraMindUniversalVisionNet`), **9 Universal Phytopathological Symptom Primitives** (concentric necrotic rings, water-soaked blight, angular bacterial spots, powdery mycelia, rust pustules, interveinal chlorosis, nitrogen yellowing, pest stippling/webbing, turgor wilt), deterministic OpenCV spectral leaf biometrics (`ExG`, `VARI`, `GLI`, `ALAP %`), and **Universal Botanical RAG + Google Gemini Multimodal** + **On-Demand TorchTPU Custom Crop Fine-Tuning**.
2. **Live Running Video Tracking & Plug-and-Play Universal Camera Detection:** Supports still photos, **multi-frame plant video uploads** (`.mp4`, `.mov`, `.webm`, `.avi`, `.mkv`, `.3gp` via `POST /api/v1/analyze/video` with 6-keyframe OpenCV tracking & automatic codec fallback), and **direct live camera streaming** with a **Plug-and-Play Internal / External USB / Virtual Camera Picker** (`Auto` external-camera priority, `↻ Scan Cams`, mid-stream `🔄 Switch Cam`, and USB `devicechange` hot-plug detection). Overlays display **plain-language plant & disease names**, **understandable symptom bounding boxes** (e.g., `Early Blight Spot #1`, `Yellow Chlorotic Halo`), and an **on-video `💊 Action:` callout strip**.
3. **Extension-Verified Medication Action Plan & Interactive 5-Step Visual Process Guide:** Every scan generates **1st-Line & 2nd-Line Medication Protocol Cards** (Active Ingredient, Exact Mixing/Dosage Ratio, Spray Schedule, Pre-Harvest Interval `[PHI]`, Safety Precautions) paired with a clickable **5-Step Animated Visual Process Guide** illustrating blade sterilization, lower-leaf pruning, 45° underside foliar spraying, soil-level drip/mulch barriers, root rescue repotting, and 14-day recovery scouting—plus **Tools Needed** and **⚠️ Common Mistakes to Avoid**.
4. **Predictive 30-Day Counterfactual Growth & Disease Simulator:** Forecasts health and lesion trajectories across **Day 1, Day 3, Day 7, Day 14, and Day 30** under 3 counterfactual scenarios (*Untreated*, *Recommended IPM*, *Optimal Cultivation*), conditioned on **Tetens Vapor Pressure Deficit (`VPD`)** and **Tom-Cast/Wallin Fungal Disease Severity Value (`DSV`)**. Clearly badged as `AI-SIMULATED PROBABILISTIC FORECAST`.
5. **Real Plant Recovery Monitoring & Genuine Time-Lapse Synthesis:** Registers dated follow-up user photographs (`Day 1 → Day 3 → Day 7 → Day 14`) via **OpenCV ORB + RANSAC Keypoint Homography**, quantifies $\Delta \text{ALAP}\%$ and $\Delta \text{ExG}$, builds real animated recovery time-lapse GIFs (`REAL RECORDED OBSERVATION`), and validates **Actual Observed Recovery vs. Initial AI Forecast**.
6. **Native Google Cloud TPU v6e Trillium (`xla:0`) & 10× LiteRT Edge Distillation:** Trained natively on **Google Cloud TPU v6e Trillium** (`torch==2.9.0`, `torch-xla==2.9.0`, `bfloat16`, static shapes, **`0` XLA recompilations across `192` steps**) and distilled `10.0×` into a `<1 MB` **LiteRT / INT8 Edge Student**—cutting cloud inference cost by **76.0% vs. pure Cloud TPU** and **91.6% vs. NVIDIA A100 GPUs**.
7. **Scientific Credibility, Security & Botanical Safety Guardrails:** Enforces magic-byte validation, EXIF GPS privacy scrubbing, SHA-256 checkpoint integrity, strict *Visual Symptom Assessment vs. Lab Diagnosis* notices, and mandatory **Human, Child, Dog & Cat Toxicity / Non-Consumption Warnings**.

### 🆕 Latest Release Highlights (`v2.4` — Live on Cloud Run Revision `floramind-tpu-00006-846`)
- **🔌 Plug-and-Play Universal Camera Manager:** Automatically detects, classifies (`🔌 External`, `💻 Internal`, `🖥️ Virtual`), and hot-switches across attached external USB/action cameras (e.g., DJI `OsmoPocket4P`, Logitech, Sony, GoPro, rear mobile cameras), laptop built-in webcams, and `OBS Virtual Camera` with zero hardware lock errors.
- **🎬 Live Running Video Detection & Human-Readable Overlays:** Uploads play as live running video with real-time disease/symptom labels, an on-video `💊 Immediate Action` strip, a 6-keyframe OpenCV tracking strip, and automatic OpenCV frame-stream playback for non-H.264 codecs (`mp4v`/HEVC `.mov`).
- **💊 Interactive Medication Action Plan & 5-Step Visual Process Guide:** Renders structured 1st/2nd-line dosage/PHI/safety medication cards alongside an interactive animated HTML5 step-by-step treatment illustrator directly in Studio 1.

---

## 2. Live Screenshots & Real Recovery Time-Lapse Demos

### 🔬 Studio 1 — Universal Plant Scanner, Plug-and-Play Camera Picker & Live Biometrics HUD
![FloraMind TPU Studio 1 — Plug-and-Play Internal/External Camera Picker & Scanner HUD](docs/screenshots/studio1_plugplay_camera_picker.png)

### 💊 Studio 1 — Medication Action Plan & Interactive 5-Step Visual Process Guide
![FloraMind TPU Studio 1 — Medication Protocol Cards & Animated Visual Process Guide](docs/screenshots/studio1_medication_visual_guide.png)

### 🔬 Studio 1 — Full Universal Plant Scanner Overview
![FloraMind TPU Studio 1 — Universal Plant Scanner & Leaf Biometrics HUD](docs/screenshots/studio1_universal_scanner.png)

### 🎬 Studio 3 — Real Plant Recovery Time-Lapses (ORB/RANSAC Homography-Aligned)

| 🍅 Tomato Early Blight (Days 1 → 14) | 🌶️ Chilli Bacterial Spot (Days 1 → 14) | 🪴 Monstera Root Chlorosis (Days 1 → 21) |
| :---: | :---: | :---: |
| ![Tomato Recovery Time-Lapse](docs/media/tomato_early_blight_recovery_timelapse.gif) | ![Chilli Recovery Time-Lapse](docs/media/pepper_bacterial_spot_recovery_timelapse.gif) | ![Monstera Recovery Time-Lapse](docs/media/monstera_chlorosis_recovery_timelapse.gif) |
| `ΔALAP: -33.6%` · `ΔHealth: +43.8 pts` | `ΔALAP: -27.9%` · `ΔHealth: +38.0 pts` | `ΔALAP: -15.3%` · `ΔHealth: +18.9 pts` |

**Multi-Date Aligned Comparison Filmstrip (`RECORDED OBSERVATION`):**
![Tomato Early Blight Multi-Date Homography Filmstrip](docs/media/tomato_early_blight_recovery_filmstrip.png)

### 🌾 Studio 4 — Multi-Plant Farm Dashboard & Spatial Contagion Map
![FloraMind TPU Studio 4 — Multi-Plant Farm Dashboard & Contagion Advisories](docs/screenshots/studio4_farm_dashboard.png)

### ⚡ Studio 6 — Google Cloud TPU v6e Observatory, XProf & LiteRT Cost Economics
![FloraMind TPU Studio 6 — Google Cloud TPU Observatory](docs/screenshots/studio6_tpu_observatory.png)

### ☁️ Verified Google Cloud TPU v6e Trillium & Cloud Run Production Usage

| 🧠 Google Cloud TPU VM (`floramind-tpu-v6e` · `v6e-1`, `us-east1-d`) | 🚀 Google Cloud Run Production Service (`floramind-tpu` · `us-central1`) |
| :---: | :---: |
| ![Google Cloud Compute Engine TPU v6e-1 VM Details](screenshots/Screenshot%202026-12-01%20193153.png) | ![Google Cloud Run Live Service Observability & Latency Metrics](screenshots/Screenshot%202026-12-01%20192910.png) |
| **Native Cloud TPU VM:** `v6e-1` Trillium (`v2-alpha-tpuv6e`, Spot VM, `us-east1-d`) running PyTorch `2.9.0` + `torch_xla` PJRT (`xla:0`) | **Live Cloud Run Service:** `floramind-tpu` (`us-central1`) serving public HTTPS traffic with live request count & latency telemetry |

<details>
<summary><strong>📸 Additional Live Demo & Cloud TPU Sprint Captures (12 Screenshots)</strong></summary>
<br/>

| | |
| :---: | :---: |
| ![Capture 1](screenshots/Screenshot%202026-12-01%20151309.png) | ![Capture 2](screenshots/Screenshot%202026-12-01%20151331.png) |
| ![Capture 3](screenshots/Screenshot%202026-12-01%20151349.png) | ![Capture 4](screenshots/Screenshot%202026-12-01%20151357.png) |
| ![Capture 5](screenshots/Screenshot%202026-12-01%20151414.png) | ![Capture 6](screenshots/Screenshot%202026-12-01%20151437.png) |
| ![Capture 7](screenshots/Screenshot%202026-12-01%20151458.png) | ![Capture 8](screenshots/Screenshot%202026-12-01%20153234.png) |
| ![Capture 9](screenshots/Screenshot%202026-12-01%20153253.png) | ![Capture 10](screenshots/Screenshot%202026-12-01%20153333.png) |
| ![Capture 11](screenshots/Screenshot%202026-12-01%20153429.png) | ![Capture 12](screenshots/Screenshot%202026-12-01%20153448.png) |

</details>

---

## 3. Interactive Animated Working-Flow Mindmap & Solution Architecture

> 👉 **[Launch the Interactive Animated Agentic Solution Working-Flow Mindmap](https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html)** *(also live on Cloud Run at [`/architecture`](https://floramind-tpu-641464845391.us-central1.run.app/architecture) — full architecture specification in [`docs/architecture/SOLUTION_ARCHITECTURE_AND_WORKFLOW.md`](docs/architecture/SOLUTION_ARCHITECTURE_AND_WORKFLOW.md))*
>
> Switch between **🌊 Working-Flow Pipeline** and **🧠 Radial Mindmap**, trace individual real-world paths (**🔌 External USB Camera Live Flow**, **🎬 Pre-Recorded Video Tracking Flow**, **📸 Still Photo + 30-Day Simulation Flow**, **🧠 Cloud TPU v6e & GCS Storage Flow**, **🔁 Closed-Loop Recovery Flow**), click any of the **16 components** to inspect its verified metrics/APIs, or click **▶ Auto-Guided Tour**.

[![FloraMind TPU — Interactive Animated Agentic Solution Architecture & Working-Flow Mindmap](docs/architecture/solution_workflow_mindmap_preview.png)](https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html)

*(Also available: [Standalone Radial Architecture Mindmap](https://mrmohammadalamin.github.io/FloraMindTPU/floramind_tpu_interactive_mindmap.html) in [`docs/floramind_tpu_interactive_mindmap.html`](docs/floramind_tpu_interactive_mindmap.html).)*

### 3.1 Overall Agentic Solution Working-Flow Mindmap

```mermaid
mindmap
  root((FloraMind TPU Agentic Solution))
    1. Multi-Modal Capture
      External USB & Action Cameras (OsmoPocket4P, Logitech, Rear Mobile)
      Built-in & Virtual Cameras (Hot-Plug devicechange + Auto External Priority)
      Pre-Recorded Plant Videos (MP4, MOV, WebM, AVI up to 50 MB)
      Still Photos + Microclimate & Soil IoT Telemetry
    2. Edge & Live Detection
      Live Running Video & Camera Canvas HUD (40-60 FPS)
      Plain Disease & Symptom Boxes + Pinned Action Strip
      Auto OpenCV Codec Fallback (mp4v & HEVC MOV)
      LiteRT INT8 Student (<1 MB, 76% Offline, $0 Cloud Cost)
    3. Google Cloud Run Gateway
      FastAPI Microservice (floramind-tpu, us-central1, HTTPS)
      Magic-Byte Validation, EXIF GPS Scrub & SHA-256 Integrity
      PlantVideoTrackingEngine (6-Keyframe Stability & Hero Picker)
      LeafBiometrics (ExG, VARI, GLI, ALAP%) & ORB Homography
      Tetens VPD (kPa) & Tom-Cast Fungal DSV Physics
    4. Google Cloud TPU v6e Trillium
      PyTorch 2.9 + TorchTPU PJRT (xla:0, bfloat16, 0 Recompiles)
      FloraMindUniversalVisionNet Teacher (63.8 img/s, 4 Multi-Task Heads)
      FloraMindTemporalForecaster (398.7 seq/s, MAE 1.65, Day 1-30)
      Teacher-to-Student Distillation (10x Smaller) & XProf Profiler
      On-Demand Continual Custom Species Head Fine-Tuning
    5. Agentic Botanical RAG & Safety
      5-Persona Workspace Architecture (AGENTS.md + 4 Modular Skills)
      Universal 350k+ Open-World Plant RAG + Gemini Multimodal
      Extension-Verified 1st & 2nd-Line Medication Dosage & PHI Cards
      Interactive 5-Step Animated Visual Treatment Process Guide
      Mandatory Epistemic, Non-Diagnosis & Human/Child/Pet Toxicity Gate
    6. GCS Storage & Recovery Loop
      GCS Bucket (gs://my-project-45563-tpusprint-floramind)
      TPU Checkpoints, LiteRT Edge Bundles & XProf Benchmark JSON
      SQLite Multi-Plant Farm Plots & Spatial Contagion Map
      Homography-Aligned Day 1-14 Real Recovery GIFs & Forecast MAE Validation
```

### 3.2 End-to-End Cloud-to-Edge System Architecture

```mermaid
flowchart TB
    subgraph Edge["📱 Mobile & Web Client (6-Studio PWA + Flutter LiteRT)"]
        Cap["Plug-and-Play Multi-Camera & Video Capture\nInternal/External USB Cams · Running Video · Photo"]
        EdgeNet["On-Device LiteRT INT8 Student\n(<1 MB · Offline · $0 Cloud Cost)"]
        UI["6 Interactive Studios\nLive Scanner + Medication Visual Guide · 30d Simulator\nTime-Lapse · Farm Map · RAG Chat · TPU Observatory"]
    end

    subgraph CloudRun["⚡ Production FastAPI Gateway (Google Cloud Run)"]
        Sec["Security & Privacy Gate\nMagic-Byte Check · EXIF GPS Scrubbing · SHA-256"]
        Bio["LeafBiometrics & PlantVideoTrackingEngine (OpenCV)\nExG · VARI · GLI · ALAP · 6-Keyframe Video Tracking"]
        TL["RecoveryTimeLapseEngine\nORB + RANSAC Homography · Real GIF"]
        MC["Microclimate Physics Engine\nTetens VPD (kPa) · Fungal DSV (Tom-Cast)"]
        RAG["Universal Botanical RAG + Google Gemini\n350,000+ Plants · Medication Protocols · 5-Step Guide"]
        Guard["Deterministic Botanical Safety Filter\nNon-Diagnosis · PHI · Human/Child/Pet Toxicity"]
    end

    subgraph TPU["🧠 Google Cloud TPU v6e Trillium (PyTorch + TorchTPU PJRT)"]
        Teacher["FloraMindUniversalVisionNet\nViT Backbone + 4 Multi-Task Heads"]
        Distill["TPU Teacher → Student Distillation\nKL Logits (T=4) + 14×14 Attention Transfer"]
        Temp["FloraMindTemporalForecaster\nStatic T=8 Sequence → Day 1,3,7,14,30"]
        XProf["XProf Profiler & Static Buckets\nB ∈ {1,8,32,64} · 0 Recompilations"]
    end

    subgraph Storage["🗄️ Google Cloud Storage & Persistence"]
        GCS[("gs://my-project-45563-tpusprint-floramind\nCheckpoints · LiteRT Bundles · Benchmarks")]
        DB[("SQLite / PostgreSQL\nFarm Plots & Recovery Timelines")]
    end

    Cap -->|"76% Clear Scans (Offline)"| EdgeNet
    Cap -->|"24% Complex Scans / 30d Forecast"| Sec
    EdgeNet --> UI
    Sec --> Bio --> Teacher
    Teacher --> Temp
    MC --> Temp
    Teacher --> RAG --> Guard --> UI
    Bio --> TL --> DB --> UI
    Teacher --> Distill -->|"10× Compressed LiteRT"| EdgeNet
    Teacher --> XProf --> GCS
    Distill --> GCS
```

### 3.3 PyTorch + TorchTPU Multi-Task Training & Teacher→Student Distillation Pipeline

```mermaid
flowchart TB
    Input["Static Batch Tensor\n(B, 3, 224, 224) · bf16\nB ∈ {1, 8, 32, 64}"]
    Input --> Teacher["FloraMindUniversalVisionNet (Teacher)\nConv-Stem + 14×14 ViT Encoder\n~1.98M Params · 7.54 MB"]
    Input --> Student["FloraMindLiteRTStudentNet (Student)\nMobileNetV3 Depthwise-Separable\n~197K Params · 0.68 MB INT8"]

    Teacher -->|"Soft Logits (KL, T=4.0)\n14×14 Attention Transfer (L2)\nCosine Embedding + Soft Mask"| Student

    Teacher --> HeadsT["4 Multi-Task Heads\n1. Species Logits (Continual Expandable)\n2. 18 Disease / Pest / Stress Logits\n3. 9 Universal Symptom Primitives\n4. 56×56 Lesion Mask (Dice+BCE)"]
    Student --> Export["LiteRT / INT8 / FP16 Export\n10.0× Smaller · 0.999997 Cosine Sim\nSHA-256 Verified"]

    Seq["Static Historical Sequence\n(B, 8, 12) + Padding Mask\n+ VPD / Temp / RH / Soil"] --> Forecaster["FloraMindTemporalForecaster\nTransformer Encoder\n3 Counterfactual Scenarios"]
    Forecaster --> Horizon["Forecast Horizons\nDay 1 · Day 3 · Day 7 · Day 14 · Day 30\nHealth % · ALAP % · ±Uncertainty"]
```

### 3.4 Closed-Loop Runtime Inference & Real Recovery Sequence

```mermaid
sequenceDiagram
    actor Grower as Farmer / Gardener
    participant App as 6-Studio PWA / Flutter Edge
    participant Gate as Security & Quality Gate
    participant TPU as Cloud TPU / LiteRT Models
    participant CV as OpenCV Biometrics & Homography
    participant RAG as Botanical RAG + VPD + Safety

    Grower->>App: Day 1 Photo + Weather/Soil Context
    App->>Gate: Magic-Byte Check + EXIF GPS Scrub
    Gate->>CV: Blur/Exposure Coach + ExG/VARI/ALAP
    Gate->>TPU: Static Bucket (B∈{1,8,32,64}) Vision + 30d Forecaster
    TPU->>RAG: Species, 9 Primitives, Lesion Mask, 30d Trajectories
    RAG->>App: Visual Symptom Assessment + 3 Scenarios + 4-Step IPM + Toxicity Gate
    Note over Grower,App: Grower applies IPM plan (prune, drip mulch, Bacillus subtilis)
    Grower->>App: Day 3, Day 7, Day 14 Follow-Up Photos
    App->>CV: ORB + RANSAC Homography Alignment to Day 1
    CV->>App: Real Recovery Time-Lapse GIF + ΔALAP% + ΔExG + Forecast vs Actual MAE
```

---

## 4. Verified Native Google Cloud TPU v6e Trillium Benchmarks & Cost Economics

Executed natively on Spot Cloud TPU VM **`floramind-tpu-v6e`** (`v6e-1`, `v2-alpha-tpuv6e`, `us-east1-d`, project `my-project-45563-tpusprint`) using **`torch==2.9.0` + `torch-xla==2.9.0` (`PJRT_DEVICE=TPU`, `bfloat16`)**:

### 4.1 Native TPU v6e Training & Distillation Run (`xla:0`)

| Model / Stage | Device & Precision | Throughput | Key Metric | XLA Recompiles |
| :--- | :--- | :---: | :--- | :---: |
| **`FloraMindUniversalVisionNet`** (Teacher) | Cloud TPU v6e (`xla:0`, `bf16`) | `63.8 img/s` | Lesion `IoU = 0.469` (8 ep) | **`0`** |
| **`FloraMindLiteRTStudentNet`** (Distilled) | Cloud TPU v6e (`xla:0`, `bf16`) | `54.1 img/s` | `87.5%` Agreement · **`10.0×` Compression** | **`0`** |
| **`FloraMindTemporalForecaster`** (30-Day) | Cloud TPU v6e (`xla:0`, `bf16`) | `398.7 seq/s` | **`Temporal MAE = 1.65`** | **`0`** |
| **LiteRT / INT8 Mobile Edge Bundle** | Edge / Mobile (`INT8` / `FP16`) | `86.3 img/s` | `0.68 MB` INT8 · `11.4 ms` p50 · `0.999997` Cos Sim | N/A |

### 4.2 Cloud-to-Edge Cost & Carbon Economics (Per 1M Plant Scans)

| Platform | Precision | Inference p50 / p95 | Cost / 1M Scans | Carbon / 10k Scans |
| :--- | :--- | :---: | :---: | :---: |
| **Google Cloud TPU v6e-4 (Trillium)** | `bfloat16` (MXU Gen-6) | `2.9 / 4.4 ms` | `$9.80` | `14.2 g CO₂e` |
| **Google Cloud TPU v5e-4 (On-Demand)** | `bfloat16` (MXU Gen-5) | `4.8 / 7.1 ms` | `$14.80` | `19.5 g CO₂e` |
| **Google Cloud TPU v5e-4 (Spot)** | `bfloat16` (MXU Gen-5) | `4.8 / 7.2 ms` | `$4.45` | `19.5 g CO₂e` |
| **NVIDIA A100-SXM4-40GB GPU** | `bfloat16` | `7.4 / 11.8 ms` | `$42.50` | `38.0 g CO₂e` |
| **NVIDIA L4-24GB GPU** | `float16` | `12.6 / 19.4 ms` | `$28.90` | `29.4 g CO₂e` |
| **⚡ FloraMind Hybrid Cascade (76% Edge LiteRT INT8 + 24% Cloud TPU)** | **`INT8` + `bf16`** | **`3.4 / 6.2 ms`** | **`$3.55`** (`-91.6%` vs A100) | **`4.8 g CO₂e`** (`-87.4%`) |

---

## 5. Video Demo & Complete Tutorials

### 🎬 Watch the Live FloraMind TPU Demo on YouTube

<p align="center">
  <a href="https://www.youtube.com/watch?v=xMjZTLuT0Kw">
    <img src="https://img.youtube.com/vi/xMjZTLuT0Kw/hqdefault.jpg" alt="Watch FloraMind TPU Video Demo on YouTube" width="640" />
  </a>
  <br/>
  <strong>▶ <a href="https://www.youtube.com/watch?v=xMjZTLuT0Kw">Watch FloraMind TPU Live Demo on YouTube (https://www.youtube.com/watch?v=xMjZTLuT0Kw)</a></strong>
</p>

- **🎬 Video Demo Script:** [`docs/VIDEO_DEMO_SCRIPT.md`](docs/VIDEO_DEMO_SCRIPT.md)
- **✍️ Medium Engineering Deep-Dive (Build Story + 8 Real TPU & Production Challenges Solved):** [`docs/MEDIUM_ARTICLE_FLORAMIND_TPU.md`](docs/MEDIUM_ARTICLE_FLORAMIND_TPU.md)
- **📚 Complete 8-Module Architecture & Development Tutorial:** [`docs/TUTORIAL_AND_ARCHITECTURE_GUIDE.md`](docs/TUTORIAL_AND_ARCHITECTURE_GUIDE.md)
- **🏗️ Agentic Solution Architecture & Working-Flow Doc:** [`docs/architecture/SOLUTION_ARCHITECTURE_AND_WORKFLOW.md`](docs/architecture/SOLUTION_ARCHITECTURE_AND_WORKFLOW.md)
- **☁️ Google Cloud TPU VM & Cloud Run Deployment Runbook:** [`docs/TPU_SPRINT_DEPLOYMENT_AND_SUBMISSION.md`](docs/TPU_SPRINT_DEPLOYMENT_AND_SUBMISSION.md)

---

## 6. Repository Structure

```text
FloraMindTPU/
├── AGENTS.md                                       # 5-persona engineering rules & XLA/safety guardrails
├── Dockerfile                                      # Production Google Cloud Run container (PORT=8080)
├── requirements.txt                                # Python dependencies
├── .agents/skills/                                 # Antigravity skills, XLA patterns & botanical seed JSON
├── floramind_tpu/
│   ├── config.py                                   # Taxonomic catalogs, static XLA shapes & GCP constants
│   ├── tpu/
│   │   ├── device_manager.py                       # TPUDeviceManager (torch_xla PJRT -> CUDA -> CPU) & static buckets
│   │   ├── models.py                               # UniversalVisionNet Teacher, LiteRTStudentNet, TemporalForecaster
│   │   ├── dataset_generator.py                    # Multi-crop procedural leaf/lesion & longitudinal dataset engine
│   │   ├── trainer.py                              # Multi-task training, Teacher->Student distillation & continual fine-tuning
│   │   └── profiler_and_export.py                  # XProf traces, LiteRT/INT8 export, SHA-256 & TPU Cost Analyzer
│   ├── vision/
│   │   ├── biometrics.py                           # Quality Gate, Smart Capture Coach, ExG/VARI/GLI & ALAP overlay
│   │   ├── video_tracker.py                        # Multi-frame plant video decoding & 6-keyframe OpenCV tracking
│   │   └── recovery_timelapse.py                   # ORB/RANSAC Homography alignment & Real Recovery GIF synthesizer
│   ├── intelligence/
│   │   ├── botanical_rag.py                        # Universal RAG + Medication Dosage/PHI Protocols + 5-Step Visual Process
│   │   ├── microclimate_engine.py                  # Tetens VPD (kPa), Tom-Cast Fungal DSV & IoT Soil diagnostics
│   │   └── safety_guardrails.py                    # Magic-byte check, EXIF GPS scrub & Toxicity/Epistemic envelopes
│   └── api/
│       ├── schemas.py                              # Pydantic v2 API contracts
│       ├── store.py                                # SQLite multi-plant farm & observation timeline store
│       └── app.py                                  # Production FastAPI gateway (/analyze, /analyze/video) + 6-Studio PWA
├── frontend/                                       # 6-Studio PWA (Live Video Overlay, Plug-and-Play Camera Picker, Medication Visual Guide)
├── mobile_edge_flutter/                            # Flutter/Dart LiteRT on-device mobile edge client
├── scripts/
│   ├── train_and_benchmark_tpu.py                  # End-to-end training, distillation, LiteRT export & benchmarks CLI
│   ├── run_cloud_tpu_vm.sh                         # Native Cloud TPU VM training runbook
│   ├── tpu_vm_remote_train.sh                      # Remote TPU v6e Trillium setup & GCS artifact sync script
│   └── deploy_to_gcp_tpu.ps1                       # Windows PowerShell GCP TPU & Cloud Run automation script
├── docs/
│   ├── architecture/
│   │   ├── floramind_tpu_solution_workflow_mindmap.html  # Interactive animated 6-layer agentic working-flow mindmap
│   │   ├── SOLUTION_ARCHITECTURE_AND_WORKFLOW.md         # Full solution architecture & working-flow document
│   │   └── solution_workflow_mindmap_preview.png         # Verified preview screenshot of working-flow mindmap
│   ├── floramind_tpu_interactive_mindmap.html      # Standalone interactive animated radial mindmap
│   ├── MEDIUM_ARTICLE_FLORAMIND_TPU.md             # Publication-ready Medium technical article & build story
│   ├── VIDEO_DEMO_SCRIPT.md                        # Shot-by-shot 3-minute TPU Sprint video narration script
│   ├── TUTORIAL_AND_ARCHITECTURE_GUIDE.md          # Complete 8-module architecture & development tutorial
│   ├── TPU_SPRINT_DEPLOYMENT_AND_SUBMISSION.md     # GCP TPU VM & Cloud Run deployment guide
│   ├── screenshots/                                # Verified live studio screenshots
│   └── media/                                      # Homography-aligned real recovery time-lapse GIFs & filmstrip
└── tests/
    └── test_floramind_tpu.py                       # Automated 6-suite pytest verification (6/6 passing)
```

---

## 7. Quickstart: Local, Google Cloud TPU VM & Google Cloud Run

### 1. Run Locally (Windows / Linux / macOS)
```bash
pip install -r requirements.txt
python scripts/train_and_benchmark_tpu.py
python -m pytest -v
python -m uvicorn floramind_tpu.api.app:app --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000` (and `http://127.0.0.1:8000/architecture` for the interactive working-flow mindmap or `http://127.0.0.1:8000/mindmap` for the radial mindmap).

### 2. Train Natively on Google Cloud TPU v6e Trillium (`xla:0`)
```bash
export PJRT_DEVICE=TPU
pip install torch==2.9.0 "torch_xla[tpu]==2.9.0" -f https://storage.googleapis.com/libtpu-releases/index.html
pip install -r requirements.txt
python3 scripts/train_and_benchmark_tpu.py --epochs 8 --batch-size 32 --samples 256
```

### 3. Deploy to Google Cloud Run (Public HTTPS Demo)
```bash
gcloud run deploy floramind-tpu \
  --source . \
  --region us-central1 \
  --port 8080 \
  --memory 4Gi \
  --cpu 2 \
  --allow-unauthenticated
```

---

## License & Epistemic Disclaimer

FloraMind TPU provides **visual symptom assessments** and **probabilistic AI-simulated forecasts** for agricultural decision support and research. Visual assessments are not confirmed laboratory diagnoses, and users should never consume plants or use them as clinical medicine based solely on AI identification.
