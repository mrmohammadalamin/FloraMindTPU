# 🌿⚡ FloraMind TPU — End-to-End Agentic Solution Architecture & Working-Flow Guide

> **Interactive Animated Working-Flow Mindmap (Live on GitHub Pages):**  
> 👉 **[Launch Interactive Animated Working-Flow Mindmap](https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html)**  
> **Live on Google Cloud Run:** `https://floramind-tpu-641464845391.us-central1.run.app/architecture`  
> **Local Standalone File:** [`docs/architecture/floramind_tpu_solution_workflow_mindmap.html`](./floramind_tpu_solution_workflow_mindmap.html)

---

## 1. Visual Preview of the Interactive Animated Working-Flow Mindmap

![FloraMind TPU — Interactive Animated Agentic Solution Architecture & Working-Flow Mindmap](./solution_workflow_mindmap_preview.png)

*Open the interactive HTML above to switch between **🌊 Working-Flow Pipeline** and **🧠 Radial Mindmap**, trace individual real-world paths (**🔌 External USB Camera**, **🎬 Pre-Recorded Video**, **📸 Photo + 30-Day Simulation**, **🧠 Cloud TPU v6e & GCS Storage**, **🔁 Closed-Loop Recovery**), click any component to inspect its exact APIs/metrics, or run **▶ Auto-Guided Tour**.*

---

## 2. End-to-End Solution Working-Flow Architecture

FloraMind TPU orchestrates **6 tightly integrated cloud-to-edge layers** to turn any camera, video clip, or plant photo into a verified, closed-loop agricultural recovery workflow:

```mermaid
flowchart LR
    subgraph L1["1. Multi-Modal Capture & Plug-and-Play Inputs"]
        C1["🔌 External / Internal Cam\nDJI OsmoPocket4P · USB Webcams\nRear Mobile · OBS Virtual\n(deviceId exact + hot-plug)"]
        C2["🎬 Pre-Recorded Plant Video\nMP4 · MOV · WebM · AVI · MKV\n(≤50 MB · Multi-Angle Scan)"]
        C3["📸 Still Photo + IoT Telemetry\nLeaf Image + Temp · RH%\nRain · Soil Moisture · pH"]
    end

    subgraph L2["2. Real-Time Edge & Live Detection"]
        E1["🎯 Live Video & Cam HUD\n40–60 FPS Plain Disease & Symptom Boxes\nPinned 💊 Action Strip\nAuto OpenCV Codec Fallback"]
        E2["📱 LiteRT INT8 Edge Student\n<1 MB · 11.4 ms p50\n76% Clear Scans Offline ($0 Cloud)"]
    end

    subgraph L3["3. Google Cloud Run (floramind-tpu · us-central1)"]
        R1["🛡️ FastAPI & Security Gate\nMagic-Byte Check · EXIF GPS Scrub\nSHA-256 Weight Integrity"]
        R2["🔬 OpenCV Tracker & Biometrics\n6-Keyframe Video Hero Picker\nExG · VARI · GLI · ALAP%\nORB + RANSAC Homography"]
        R3["🌡️ VPD & Fungal DSV Physics\nTetens VPD (kPa) · Tom-Cast DSV\nRoot Hypoxia & Abiotic Gate"]
    end

    subgraph L4["4. Google Cloud TPU v6e Trillium (xla:0 · us-east1-d)"]
        T1["🧠 TPU Vision Teacher Net\nMulti-Task ViT · bf16 · 63.8 img/s\n18 Diseases · 9 Symptom Primitives\n56×56 Lesion Mask · 0 Recompiles"]
        T2["📈 TPU 30-Day Forecaster\nStatic T=8 · 398.7 seq/s · MAE 1.65\nUntreated vs IPM vs Optimal"]
        T3["⚡ TPU Distillation & Continual Fit\n10× Compression · XProf Port 9012\nLive Custom Species Head Fine-Tune"]
    end

    subgraph L5["5. Agentic Botanical Intelligence & Safety"]
        A1["🤖 5-Persona Agent & RAG\nAGENTS.md + 4 Skills\n350k+ Open-World Plants + Gemini\n7-Language Voice Chat"]
        A2["💊 Medication & Visual Guide\n1st/2nd-Line Dosage · Schedule · PHI\n5-Step Animated Canvas Process"]
        A3["⚠️ Epistemic & Toxicity Gate\nVisual vs Lab Notice · ASPCA Pet Safety\nForecast vs Real Observation Tag"]
    end

    subgraph L6["6. Google Cloud Storage & Closed-Loop Recovery"]
        S1[("🗄️ GCS Artifact Bucket\ngs://my-project-45563-tpusprint-floramind\nTPU v6e Checkpoints · LiteRT · XProf")]
        S2[("🎬 Farm DB & Time-Lapse\nSQLite Plots · Contagion Map\nDay 1→14 Homography GIFs")]
    end

    C1 --> E1
    C2 --> E1
    C2 -->|"POST /api/v1/analyze/video"| R1
    C3 --> E2
    C3 --> R3
    E1 -->|"Snapshot / Stream"| R1
    E2 -->|"24% Complex Scans"| R1
    R1 --> R2 --> T1
    R3 --> T2
    T1 --> T2
    T1 --> T3
    T3 -.->|"10× Distilled INT8 Bundle"| E2
    T1 --> A1 --> A2 --> A3
    T2 --> A3
    T1 --> S1
    T3 --> S1
    A3 --> S2
    R2 --> S2
    S2 -.->|"Day 3, 7, 14 Follow-Up Recovery Scans"| C3
```

---

## 3. Agentic Solution Architecture Mindmap

```mermaid
mindmap
  root((FloraMind TPU Agentic Solution))
    1. Multi-Modal Capture
      External USB & Action Cameras (OsmoPocket4P, Logitech, Rear Mobile)
      Built-in & Virtual Cameras (Hot-Plug devicechange + Auto External Priority)
      Pre-Recorded Plant Videos (MP4, MOV, WebM, AVI up to 50 MB)
      Still Photos + Microclimate & Soil IoT Telemetry
    2. Real-Time Edge & Live Detect
      Live Video & Camera Canvas HUD (40-60 FPS)
      Plain Disease & Symptom Bounding Boxes + Pinned Action Bar
      Auto OpenCV Codec Fallback for mp4v & HEVC MOV
      LiteRT INT8 Edge Student (<1 MB, 76% Offline, $0 Cloud Cost)
    3. Google Cloud Run Service
      FastAPI Gateway (floramind-tpu, us-central1, HTTPS)
      Magic-Byte Validation, EXIF GPS Scrub & SHA-256 Integrity
      PlantVideoTrackingEngine (6-Keyframe Stability & Hero Picker)
      LeafBiometricsEngine (ExG, VARI, GLI, ALAP%) & ORB Homography
      Tetens VPD (kPa) & Tom-Cast Fungal DSV Physics
    4. Google Cloud TPU v6e Trillium
      PyTorch 2.9 + TorchTPU PJRT (xla:0, bfloat16, 0 Recompiles)
      FloraMindUniversalVisionNet Teacher (63.8 img/s, 4 Multi-Task Heads)
      FloraMindTemporalForecaster (398.7 seq/s, MAE 1.65, Day 1-30)
      Teacher-to-Student Distillation (10x Compression) & XProf Profiler
      On-Demand Continual Custom Species Head Adaptation
    5. Agentic Botanical Intelligence
      5-Persona Workspace Architecture (AGENTS.md + 4 Modular Skills)
      Universal 350k+ Plant RAG + Google Gemini Multimodal Hybrid
      Extension-Verified 1st & 2nd-Line Medication Dosage & PHI Cards
      Interactive 5-Step Animated Visual Treatment Process Guide
      Mandatory Epistemic, Lab-Notice & Human/Child/Pet Toxicity Gate
    6. Cloud Storage & Recovery Loop
      GCS Bucket (gs://my-project-45563-tpusprint-floramind)
      TPU Checkpoints, LiteRT Edge Bundles & Benchmark JSON
      SQLite Multi-Plant Farm Plots & Spatial Contagion Map
      Homography-Aligned Day 1-14 Real Recovery GIFs & MAE Validation
```

---

## 4. How Each Real-World Workflow Operates

### Workflow A — Plug-and-Play External USB / Action Camera Live Detection
1. User plugs in an external camera (e.g., DJI `OsmoPocket4P`, Logitech USB webcam, or rear phone camera). `navigator.mediaDevices` fires `devicechange`, classifies physical external cameras above built-in laptop webcams and `OBS Virtual Camera`, and auto-selects the external camera via `deviceId: { exact }`.
2. Clicking **`📹 Start Live Camera Detection`** opens the external camera stream at 40–60 FPS inside `#liveVideoStage`, painting real-time canopy brackets, plain disease & symptom bounding boxes, and a pinned **`💊 Action:`** bar on `#liveVideoOverlayCanvas`.
3. Clicking **`📸 Snapshot & Full TPU Scan`** sends a frame to **Google Cloud Run (`POST /api/v1/analyze`)** → Security/EXIF scrub → OpenCV Biometrics → **TPU Vision Model** → **Agentic Botanical RAG** → updates the **Medication Protocol Cards**, **5-Step Animated Visual Process Guide**, and **30-Day Simulator**.

### Workflow B — Pre-Recorded Plant Video Upload & Multi-Frame Tracking
1. User drops any `.mp4`, `.mov`, `.webm`, `.avi`, `.mkv`, or `.3gp` plant video (≤50 MB) into Studio 1.
2. The video immediately plays live with real-time bounding boxes while `POST /api/v1/analyze/video` runs **`PlantVideoTrackingEngine`** on Google Cloud Run, decoding **6 keyframes**, scoring sharpness and stability, and choosing the sharpest hero frame for full TPU + RAG diagnosis.
3. If the browser cannot natively decode `mp4v` or HEVC `.mov`, the UI seamlessly switches to an animated OpenCV frame-stream playback loop so live video detection continues without interruption.

### Workflow C — Still Photo, Offline Edge Cascade & 30-Day Counterfactual Simulation
1. Routine high-confidence leaf scans (`≥82%` confidence, ~76% of field volume) resolve offline via the `<1 MB` **LiteRT INT8 Edge Student** (`11.4 ms` p50, `$0` cloud cost).
2. Complex or multi-symptom scans escalate to **Google Cloud Run**, combining **Tetens VPD + Tom-Cast Fungal DSV** physics with the **TPU Multi-Task Vision Teacher** and **TPU 30-Day Temporal Forecaster** to simulate *Untreated* vs. *Recommended IPM* vs. *Optimal Control* across Days `1, 3, 7, 14, 30`.

### Workflow D — Native Cloud TPU v6e Trillium Training, Distillation & GCS Storage
1. On Spot Cloud TPU VM **`floramind-tpu-v6e`** (`v6e-1`, `us-east1-d`), `scripts/train_and_benchmark_tpu.py` trains `FloraMindUniversalVisionNet` (`63.8 img/s`), distills `FloraMindLiteRTStudentNet` (`54.1 img/s`, `10.0×` smaller), and trains `FloraMindTemporalForecaster` (`398.7 seq/s`, `MAE = 1.65`) in `bfloat16` with **`0` XLA recompilations across `192` steps**.
2. Detached CPU checkpoints, quantized LiteRT bundles, SHA-256 manifests, and XProf/cost benchmark JSON are synced to **`gs://my-project-45563-tpusprint-floramind/tpu_v6e_run/`** and baked into the Cloud Run production container.

### Workflow E — Closed-Loop Recovery & Real Time-Lapse Validation
1. Following the **5-Step Visual Medication Guide**, the grower uploads follow-up scans on Days `3, 7, 14`.
2. **`RecoveryTimeLapseEngine`** registers every follow-up photo onto Day 1 via **OpenCV ORB + RANSAC homography**, computes real $\Delta\text{ALAP}\%$ and $\Delta\text{ExG}$, synthesizes genuine recovery GIFs (`is_recorded_observation: true`), and validates actual recovery against the Day-1 AI forecast.

---

## 5. Cloud & Component Reference Matrix

| Layer | Component / Service | GCP Resource / File | Key Verified Metric |
| :--- | :--- | :--- | :--- |
| **Capture** | Plug-and-Play Camera Manager & Video Uploader | `frontend/app.js`, `frontend/index.html` | `OsmoPocket4P` + Built-in + OBS @ `50 FPS` |
| **Edge AI** | LiteRT INT8 Distilled Student | `artifacts/litert_edge/floramind_student_int8.pt`, `mobile_edge_flutter/` | `0.68 MB` · `11.4 ms` p50 · `76%` offline |
| **Cloud Run** | Production FastAPI Microservice | `floramind-tpu` (`us-central1`, `https://floramind-tpu-641464845391.us-central1.run.app`) | `2xx` live HTTPS · `EXIF` scrubbed · `SHA-256` |
| **Vision CV** | Biometrics, Video Tracker & Homography | `floramind_tpu/vision/{biometrics,video_tracker,recovery_timelapse}.py` | 6-keyframe video + `ExG`/`VARI`/`ALAP` + ORB |
| **Cloud TPU** | Native PyTorch 2.9 + TorchTPU PJRT | `floramind-tpu-v6e` (`v6e-1`, `us-east1-d`, `xla:0`) | `63.8 img/s` Vision · `398.7 seq/s` Temp · **`0` Recompiles** |
| **Agentic AI** | 5-Persona RAG, Medication Plan & Safety Gate | `AGENTS.md`, `floramind_tpu/intelligence/{botanical_rag,safety_guardrails}.py` | `350k+` species · 1st/2nd-line meds + 5-step canvas |
| **Storage** | GCS Artifact Vault + SQLite Farm Store | `gs://my-project-45563-tpusprint-floramind`, `floramind_tpu/api/store.py` | Verified TPU checkpoints, LiteRT bundles & timelines |
