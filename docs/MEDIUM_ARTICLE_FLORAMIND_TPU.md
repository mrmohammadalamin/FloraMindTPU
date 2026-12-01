# Building FloraMind TPU: A Complete Step-by-Step Guide to an Agentic Cloud-to-Edge Plant Intelligence Platform on Google Cloud TPU v6e Trillium, PyTorch (TorchTPU), LiteRT & Cloud Run

*How we designed, architected, trained, distilled, debugged, and deployed a universal agricultural AI platform—closing the real-world **Detect → Predict → Remediate → Monitor → Recover** loop across external USB cameras, pre-recorded plant videos, and smartphone photos with **0 XLA recompilations** and **91.6% lower inference cost**.*

> **🌐 Live Production Demo (Google Cloud Run — Rev `floramind-tpu-00007-kd6`):** https://floramind-tpu-641464845391.us-central1.run.app  
> **🎬 Watch Live Video Demo on YouTube:** https://www.youtube.com/watch?v=xMjZTLuT0Kw  
> **🌊 Interactive Animated Working-Flow Mindmap (GitHub Pages):** https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html *(also live at [`/architecture`](https://floramind-tpu-641464845391.us-central1.run.app/architecture))*  
> **🧠 Interactive Radial Architecture Mindmap:** https://mrmohammadalamin.github.io/FloraMindTPU/floramind_tpu_interactive_mindmap.html  
> **📘 OpenAPI / Swagger Docs:** https://floramind-tpu-641464845391.us-central1.run.app/docs  
> **💻 Full Open-Source GitHub Repository:** https://github.com/mrmohammadalamin/FloraMindTPU

---

## 1. The Real-World Problem: Why Most Plant AI Apps Fail Farmers & Gardeners

Every year, plant diseases and abiotic crop stress cost global agriculture hundreds of billions of dollars. While dozens of consumer "plant scanner" apps exist, field researchers, greenhouse operators, and home gardeners face five glaring gaps that conventional image classifiers never solve:

1. **Static labels don't save crops:** Returning `"Tomato Early Blight (94%)"` doesn't tell a grower what happens in 7 days if they delay treatment, what exact organic/extension-verified medication ratio to mix per liter, how to spray leaf undersides safely, or whether treatment is actually working.
2. **Closed-world species limits:** Real farms, orchards, greenhouses, and gardens grow thousands of cultivars. Hard-coding 38 lab classes fails on unseen regional crops.
3. **Lab-to-field breakdown & microclimate blindness:** Fungal blights (*Alternaria*, *Phytophthora*) look deceptively similar to abiotic drought wilt or magnesium deficiency unless atmospheric **Vapor Pressure Deficit (`VPD`)** and **leaf wetness** are factored in.
4. **Scientific & safety hazards:** Telling a user to eat a plant based purely on a vision model—or showing an AI simulation as a guaranteed future outcome—is unsafe and scientifically irresponsible.
5. **Cloud cost & real-world capture friction:** Running heavy Vision Transformers in the cloud for every routine scan is expensive and unusable offline, while growers often need **pre-recorded walk-around video tracking** or **external USB/action cameras** (like a DJI Osmo Pocket or Logitech webcam) rather than a fixed laptop webcam.

**FloraMind TPU** solves all five by turning **Google Cloud TPU v6e Trillium** from a simple training backend into the engine of a **6-layer, Cloud-to-Edge, Closed-Loop Agentic Agricultural Decision-Support Platform**:

$$\text{Capture (Cam / Video / Photo)} \longrightarrow \text{Detect \& Quantify} \longrightarrow \text{Simulate (Day 1–30)} \longrightarrow \text{Medicate \& Guide} \longrightarrow \text{Align \& Verify Real Recovery}$$

---

## 2. Overall Solution Architecture & Interactive Animated Working-Flow Mindmap

Before diving into the code, explore the complete system visually. We built a **standalone interactive animated working-flow mindmap** where you can switch between **🌊 Working-Flow Pipeline** and **🧠 Radial Mindmap**, trace individual real-world paths (**🔌 External USB Camera**, **🎬 Pre-Recorded Video**, **📸 Still Photo + 30-Day Simulation**, **🧠 Cloud TPU v6e & GCS Storage**, **🔁 Closed-Loop Recovery**), click any of the **16 components** to inspect its verified APIs/metrics, or run **▶ Auto-Guided Tour**:

> 👉 **[Launch the Interactive Animated Working-Flow Mindmap Live](https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html)** *(Medium Tip: Paste this GitHub Pages URL on its own line in Medium or embed the preview below so readers can click straight into the live animated diagram!)*

[![FloraMind TPU — Interactive Animated Agentic Solution Architecture & Working-Flow Mindmap](./architecture/solution_workflow_mindmap_preview.png)](https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html)

### 2.1 Overall 6-Layer Agentic Solution Working-Flow Diagram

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

### 2.2 Complete Agentic Solution Mindmap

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

## 3. Complete Step-by-Step Build Tutorial (How We Built Every Layer)

### Step 1: Pre-Code Agentic Engineering Workspace (`AGENTS.md` + 4 Modular Skills)

Before writing a single line of Python or JavaScript, we configured our repository as a disciplined **5-persona agentic engineering workspace** in [`AGENTS.md`](../AGENTS.md) backed by four domain skills under `.agents/skills/`:

1. **Principal Cloud & AI Solution Architect** — Owns the 3-tier universal plant recognition contract and cloud-to-edge API boundaries.
2. **Staff Google Cloud TPU & PyTorch ML Engineer** — Enforces static XLA tensor shapes, `bfloat16` MXU precision, `MpDeviceLoader`, `xm.add_step_closure`, XProf profiling, and LiteRT export.
3. **Principal Computer Vision & Biometrics Engineer** — Owns deterministic `ExG`/`VARI`/`GLI`/`ALAP` leaf segmentation, 6-keyframe video tracking, and ORB/RANSAC homography time-lapse synthesis.
4. **Principal Botanical RAG & Safety Engineer** — Owns universal 350k+ species RAG, VPD/DSV microclimate physics, Google Gemini hybrid grounding, medication dosage/PHI guides, and mandatory toxicity guardrails.
5. **Principal Full-Stack & QA/Security Lead** — Owns FastAPI hardening (magic-byte checks, EXIF GPS scrubbing, SHA-256 checksums), the 6-Studio PWA, Flutter LiteRT client, and the automated `pytest` verification suite.

This pre-code guardrail setup prevented subtle architectural drift—for example, guaranteeing that *every* training loop respected XLA static shape rules and *every* API response enforced `is_confirmed_lab_diagnosis: false`.

---

### Step 2: Inside the TPU Development Framework (`floramind_tpu/tpu/`) — Core Functions Explained

Running PyTorch cleanly on **Google Cloud TPU (`torch_xla` PJRT)** requires respecting how the XLA compiler works: XLA traces lazy tensor graphs and compiles them into fused HLO programs for the TPU's **Matrix Multiply Units (MXU)**. If tensor shapes change between steps—or if you call `.item()` inside a step—XLA stalls and recompiles!

We built a dedicated, reusable TPU framework under [`floramind_tpu/tpu/`](../floramind_tpu/tpu/__init__.py) with four modules:

#### 2.1 Hardware-Agnostic `TPUDeviceManager` & Static Batch Bucketing ([`device_manager.py`](../floramind_tpu/tpu/device_manager.py))

Every ML component resolves hardware through `TPUDeviceManager`, so the exact same code runs natively on **Google Cloud TPU v6e Trillium (`xla:0`)**, **TPU v5e/v5p**, CUDA GPUs, or local CPU CI runners:

| Function / Method | What It Does on Cloud TPU (`torch_xla` PJRT) | Why It Matters |
| :--- | :--- | :--- |
| `TPUDeviceManager.__init__()` | Sets `PJRT_DEVICE=TPU`, imports `torch_xla.core.xla_model (xm)`, `MpDeviceLoader (pl)`, `xr`, `xp`, `met`, and binds `xm.xla_device()` (falling back to CUDA/CPU locally). | Zero code forks between laptop development and Cloud TPU VMs. |
| `pad_to_static_bucket(tensor, buckets=(1, 8, 32, 64))` | Pads variable inference batches along `dim=0` to the nearest static bucket (`1, 8, 32, 64`), paired with `unpad_from_static_bucket()`. | Eliminates dynamic-shape XLA graph recompilations during variable production traffic. |
| `wrap_loader(dataloader)` | Wraps PyTorch `DataLoader(..., drop_last=True)` inside `pl.MpDeviceLoader(loader, self.device)`. | Overlaps host-to-TPU HBM data transfers with MXU matrix execution. |
| `autocast_context()` | Returns `torch.autocast(device_type="xla", dtype=torch.bfloat16)` on TPU. | Doubles MXU throughput and halves HBM memory bandwidth in native `bf16`. |
| `optimizer_step(opt, barrier=False)` + `mark_step()` | Executes `xm.optimizer_step(opt, barrier=False)` inside `xp.StepTrace`, then calls `xm.mark_step()` immediately after exiting the trace scope. | Fixes the `torch_xla 2.9.0` nested `StepTrace` scope error while keeping XLA execution deterministic. |
| `add_step_closure(fn, args)` | Defers scalar loss/metric logging until step completion. | Eliminates mid-step host↔device sync stalls caused by `loss.item()`. |
| `get_hardware_metadata()` & `get_xla_metrics_snapshot()` | Captures active PJRT device, world size, static shape contracts, XLA compilation counts, and MXU specs. | Powers Studio 6 Cloud TPU Observatory and JSON benchmark reports. |

#### 2.2 The 3-Model PyTorch + TorchTPU Neural Suite ([`models.py`](../floramind_tpu/tpu/models.py))

```mermaid
flowchart TB
    Input["Static Batch Tensor\n(B, 3, 224, 224) · bf16\nB ∈ {1, 8, 32, 64}"]
    Input --> Teacher["FloraMindUniversalVisionNet (Teacher)\nConv-Stem + 14×14 ViT Encoder\n~1.98M Params · 7.54 MB"]
    Input --> Student["FloraMindLiteRTStudentNet (Student)\nMobileNetV3 Depthwise-Separable\n~197K Params · 0.68 MB INT8"]

    Teacher -->|"Soft Logits (KL, T=4.0)\n14×14 Attention Transfer (L2)\nCosine Embedding + Soft Mask"| Student

    Teacher --> HeadsT["4 Multi-Task Heads\n1. Species Logits (Expandable)\n2. 18 Disease / Pest / Stress Logits\n3. 9 Universal Symptom Primitives\n4. 56×56 Lesion Mask (Dice+BCE)"]
    Student --> Export["LiteRT / INT8 / FP16 Export\n10.0× Smaller · 0.999997 Cosine Sim\nSHA-256 Verified"]

    Seq["Static Historical Sequence\n(B, 8, 12) + Padding Mask\n+ VPD / Temp / RH / Soil"] --> Forecaster["FloraMindTemporalForecaster\nTransformer Encoder\n3 Counterfactual Scenarios"]
    Forecaster --> Horizon["Forecast Horizons\nDay 1 · Day 3 · Day 7 · Day 14 · Day 30\nHealth % · ALAP % · ±Uncertainty"]
```

- **`FloraMindUniversalVisionNet` (Cloud TPU Teacher):** Hybrid Conv-Stem + `14×14` Vision Transformer outputting **4 synchronized heads** (Species, 18 Disease/Stress classes, 9 Universal Symptom Primitives, and a `56×56` Lesion Mask). Exposes **`expand_species_head(new_num_species)`** so users can register brand-new regional crops and fine-tune the classifier head on demand without retraining the backbone.
- **`FloraMindLiteRTStudentNet` (Edge Student):** Compact depthwise-separable MobileNetV3 architecture (`197K` params, `10.0×` smaller than Teacher) trained via Knowledge Distillation on Cloud TPU v6e using:
  $$\mathcal{L}_{\text{KD}} = (1 - \alpha)\mathcal{L}_{\text{GT}} + \alpha T^2 \operatorname{KL}\!\left(\sigma(\mathbf{z}_T/T) \parallel \sigma(\mathbf{z}_S/T)\right) + \beta\left(100\|\mathbf{A}_T - \mathbf{A}_S\|_2^2 + \mathcal{L}_{\cos}(\mathbf{e}_T, \mathbf{e}_S)\right) + \mathcal{L}_{\text{Dice+BCE}}$$
- **`FloraMindTemporalForecaster` (30-Day Counterfactual Simulator):** Transformer encoder consuming static `(B, 8, 12)` temporal windows + boolean padding mask + microclimate VPD/soil features to forecast Health Score and ALAP % across **Days 1, 3, 7, 14, and 30** under *Untreated*, *Recommended IPM*, and *Optimal Control*.

#### 2.3 Clean Zero-Recompilation Training Step Pattern ([`trainer.py`](../floramind_tpu/tpu/trainer.py))

Here is the exact TorchTPU step pattern that ran **192 consecutive steps on Cloud TPU v6e Trillium (`xla:0`) with `0` dynamic-shape recompilations**:

```python
# Static shape DataLoader: drop_last=True ensures every batch has exact shape (B, 3, 224, 224)
device_loader = device_mgr.wrap_loader(train_loader)  # MpDeviceLoader on Cloud TPU

for step_idx, batch in enumerate(device_loader):
    optimizer.zero_grad(set_to_none=True)
    with trace_ctx("teacher_train_step"):
        with device_mgr.autocast_context():  # native bfloat16 on Cloud TPU MXU
            outputs = teacher_model(batch["image"])
            loss = compute_multitask_loss(outputs, batch)
        loss.backward()
        # Critical for torch_xla 2.9.0: barrier=False inside xp.StepTrace!
        device_mgr.optimizer_step(optimizer, barrier=False)

    # Execute XLA graph boundary cleanly right after exiting StepTrace
    device_mgr.mark_step()
    device_mgr.add_step_closure(log_step_loss, args=(step_idx, loss.detach()))
```

#### 2.4 XProf Profiling, CPU-Detached LiteRT Export & Cost Economics ([`profiler_and_export.py`](../floramind_tpu/tpu/profiler_and_export.py))

Before exporting the TPU-trained student to mobile/edge formats (`FP16`, dynamic `INT8`, and LiteRT/TorchScript `.ptl`), we instantiate a fresh CPU `FloraMindLiteRTStudentNet`, copy detached CPU FP32 weights (`{k: v.detach().cpu().float() ...}`), compute SHA-256 integrity hashes, verify numerical parity (`cosine_similarity = 0.999997`), and run `TPUCostAndLatencyAnalyzer` to compare Cloud TPU v6e/v5e vs. NVIDIA A100/L4 vs. our 76%-offline Hybrid Edge→Cloud Cascade.

---

### Step 3: Universal "Any Plant" 3-Tier Recognition & OpenCV Biometrics + Video Tracking

Because plant pathogens manifest through conserved biological symptoms across all vascular plants, our vision model predicts **9 Universal Phytopathological Symptom Primitives** (*concentric necrotic rings, water-soaked blight, angular bacterial spots, white powdery mycelia, rust pustules, interveinal chlorosis, lower-leaf yellowing, pest stippling/webbing, turgor wilt*).

Alongside the neural model, our deterministic OpenCV layer works on **any plant leaf in the world** before species-specific fine-tuning:
- **`LeafBiometricsEngine` ([`biometrics.py`](../floramind_tpu/vision/biometrics.py)):** Computes **Smart Capture Coach** quality scores (Laplacian sharpness, exposure, leaf coverage), vegetation indices (`ExG = 2G - R - B`, `VARI`, `GLI`), and **Affected Leaf Area Percentage (`ALAP %`)** split into necrosis vs. chlorosis.
- **`PlantVideoTrackingEngine` ([`video_tracker.py`](../floramind_tpu/vision/video_tracker.py)):** Backs `POST /api/v1/analyze/video` (`.mp4`, `.mov`, `.webm`, `.avi`, `.mkv`, `.3gp` up to 50 MB), extracting **6 keyframes**, scoring frame sharpness and stability across time, selecting the sharpest hero frame for full TPU/RAG diagnosis, and returning a synchronized 6-frame visual tracking strip.
- **`RecoveryTimeLapseEngine` ([`recovery_timelapse.py`](../floramind_tpu/vision/recovery_timelapse.py)):** Registers follow-up photos from Days `3, 7, 14` onto Day `1` via **OpenCV ORB + RANSAC Keypoint Homography**, quantifies real $\Delta\text{ALAP}\%$ and $\Delta\text{ExG}$, and builds genuine recovery time-lapse GIFs (`is_recorded_observation: true`).

---

### Step 4: Microclimate Physics (`VPD` & `DSV`) + 30-Day Counterfactual Simulator

[`microclimate_engine.py`](../floramind_tpu/intelligence/microclimate_engine.py) computes **Tetens Vapor Pressure Deficit (`VPD` in kPa)** from temperature and relative humidity alongside **Tom-Cast/Wallin Fungal Disease Severity Value (`DSV` 0–100)** from leaf wetness hours and rainfall. This physics layer separates biotic fungal outbreaks (`VPD < 0.4 kPa`, high leaf wetness) from abiotic heat/drought stress (`VPD > 1.6 kPa`) or root-zone hypoxia (`soil_moisture > 78%`), and modulates disease velocity (`0.55×–2.0×`) inside Studio 2's interactive 30-day SVG counterfactual chart.

---

### Step 5: Universal Botanical RAG, Medication Dosage Cards & 5-Step Animated Visual Process Guide

Farmers don't just need a disease name—they need **clear, safe, step-by-step action**. In [`botanical_rag.py`](../floramind_tpu/intelligence/botanical_rag.py), `build_detailed_medication_and_visual_process()` generates tailored, extension-verified protocols across 8 pathology categories (Healthy, Fungal Leaf Spot / Early Blight, Oomycete Late Blight, Bacterial Spots, Powdery Mildew, Root/Crown Rot, Arthropod Pests, and Nutrient Deficiencies):

- **1st-Line & 2nd-Line Medication Protocol Cards:** Exact active ingredient (e.g., *Bacillus subtilis* QST 713, OMRI Copper Octanoate, Potassium Bicarbonate, Neem Oil, Chelated Mg/Fe), **Mixing & Dosage Ratio per Liter**, **Spray Timing & Schedule**, **Pre-Harvest Interval (`PHI`)**, and **Safety Precautions**.
- **Interactive 5-Step Animated Visual Process Guide (`#studio1ProcessCanvas`):** Clickable numbered steps (`◀ Prev` / `Next ▶`) with a live animated HTML5 diagram illustrating blade sterilization, lower-leaf pruning, 45° upward underside foliar spraying, soil-level drip irrigation + 5 cm straw mulch barriers, root rescue repotting, and Day 3/7/14 recovery scouting—complete with **Tools & Materials** and **⚠️ Common Mistakes to Avoid**.
- **Mandatory Safety & Epistemic Envelope ([`safety_guardrails.py`](../floramind_tpu/intelligence/safety_guardrails.py)):** Every response enforces `is_confirmed_lab_diagnosis: false`, differential look-alikes, and mandatory **Human, Child, Dog & Cat Toxicity / Non-Consumption Warnings**.

![FloraMind TPU Studio 1 — Medication Action Plan & Animated 5-Step Visual Process Guide](./screenshots/studio1_medication_visual_guide.png)

---

### Step 6: Plug-and-Play Universal Camera Picker & Live Running Video Overlay

In [`frontend/app.js`](../frontend/app.js), we built a field-ready capture and real-time visualization layer:

- **Plug-and-Play Internal, External USB & Virtual Cameras:** Enumerates all `videoinput` devices, classifies physical external cameras (e.g., DJI `OsmoPocket4P`, Logitech, Sony, GoPro, Elgato, rear mobile cameras) as **`🔌 External`** ahead of built-in laptop webcams (`💻 Internal`, e.g., `USB2.0 FHD UVC WebCam`) and virtual feeds (`🖥️ Virtual`, e.g., `OBS Virtual Camera`), auto-selects external cameras in `Auto` mode via `deviceId: { exact }`, provides `↻ Scan Cams` and 1-click mid-stream `🔄 Switch Cam`, and listens to `navigator.mediaDevices.ondevicechange` for instant USB hot-plugging and unplug auto-recovery.
- **Human-Readable Live Video & Camera Overlay (`#liveVideoOverlayCanvas`):** Streams at 40–60 FPS displaying `<Plant Name> — <Actual Disease Name> | Affected X% · <Risk>`, plain symptom bounding boxes (`Early Blight Spot #1`, `Yellow Chlorotic Halo`), and a pinned **`💊 Action:`** bar right below the top HUD—with automatic OpenCV animated keyframe-stream playback if an uploaded `.mp4`/`.mov` uses a codec the browser cannot decode natively.

![FloraMind TPU Studio 1 — Plug-and-Play Universal Camera Picker](./screenshots/studio1_plugplay_camera_picker.png)

---

### Step 7: Native Google Cloud TPU v6e Trillium Training & GCS Artifact Sync

We provisioned Spot Cloud TPU VM **`floramind-tpu-v6e`** (`v6e-1` Trillium, `v2-alpha-tpuv6e`, `us-east1-d`, project `my-project-45563-tpusprint`), pinned `torch==2.9.0` + `torch_xla[tpu]==2.9.0`, executed [`scripts/train_and_benchmark_tpu.py`](../scripts/train_and_benchmark_tpu.py) natively on `xla:0`, and synced all trained checkpoints, quantized LiteRT bundles, and verified telemetry JSON to **`gs://my-project-45563-tpusprint-floramind/tpu_v6e_run/`**:

![Google Cloud Compute Engine TPU v6e-1 VM Details](../screenshots/Screenshot%202026-12-01%20193153.png)

---

### Step 8: Production FastAPI Deployment on Google Cloud Run & Automated QA

We packaged the FastAPI gateway, 6-Studio PWA, `/architecture` interactive working-flow mindmap, `/mindmap`, and baked TPU v6e artifacts into a slim CPU-wheel [`Dockerfile`](../Dockerfile) (`PORT=8080`, `4 GiB` RAM, `2 vCPU`), verified **6/6 automated `pytest` suites** ([`tests/test_floramind_tpu.py`](../tests/test_floramind_tpu.py)), and deployed publicly to **Google Cloud Run (`floramind-tpu`, `us-central1`)**:

![Google Cloud Run Production Service Observability & Latency Metrics](../screenshots/Screenshot%202026-12-01%20192910.png)

---

## 4. Eight Real Engineering Challenges We Faced (and How We Solved Every One)

Sharing authentic systems debugging—not just polished happy paths—is what makes a real Cloud TPU tutorial useful:

### Challenge 1: Cloud TPU Regional Spot Capacity Fragmentation
- **What happened:** Provisioning Spot `v5litepod-4` / `v5litepod-1` across `us-central1-a`, `us-west1-c`, `us-west4-a`, and `europe-west4-b` returned `code: 8 — There is no more capacity in the zone`.
- **How we solved it:** We pivoted to **Google Cloud TPU v6e Trillium (`v6e-1`, `v2-alpha-tpuv6e`, `--spot`)** in `us-east1-d` (`918 TFLOPS bf16/chip`, `32 GB HBM`). Because `TPUDeviceManager` is topology-agnostic, zero model code had to change.

### Challenge 2: PyTorch vs. `torch_xla` C++ ABI Symbol Mismatch on TPU VM
- **What happened:** Running `pip install torch "torch_xla[tpu]"` pulled `torch==2.14.1` alongside `torch-xla==2.9.0`, causing: `ImportError: _XLAC.cpython-310-x86_64-linux-gnu.so: undefined symbol: _ZN5torch8autograd10deleteNodeEPNS0_4NodeE`.
- **How we solved it:** We pinned matching wheels (`torch==2.9.0` + `torch_xla[tpu]==2.9.0` + `libtpu==0.0.21`) from `https://storage.googleapis.com/libtpu-releases/index.html`, binding cleanly to `xla:0` (`TPU_XLA`, `torch_xla_pjrt`).

### Challenge 3: `torch_xla 2.9.0` Nested XProf `StepTrace` Barrier Exception
- **What happened:** Calling `xm.optimizer_step(optimizer, barrier=True)` inside `with xp.StepTrace(...)` passed silently on CPU fallback, but on real **Cloud TPU v6e hardware** `torch_xla 2.9.0` threw `RuntimeError: Expecting scope to be empty` because `xp.StepTrace` executes an XLA barrier on `__exit__` and forbids inner `mark_step()` calls.
- **How we solved it:** We updated all four training loops (`train_teacher`, `train_distillation`, `train_temporal_forecaster`, `fine_tune_custom_species`) to pass `barrier=False` inside `xp.StepTrace` and invoke `device_mgr.mark_step()` right after exiting the trace scope. Result: **192 consecutive XLA steps on `xla:0` with `0` errors and `0` recompilations**.

### Challenge 4: XLA Tensor Portability for Checkpoints & Mobile LiteRT Export
- **What happened:** Saving `model.state_dict()` directly from `xla:0` or running `copy.deepcopy(student).cpu()` can leak XLA storage references when loading checkpoints on CPU-only Cloud Run instances or running dynamic INT8 quantization.
- **How we solved it:** Before serialization and LiteRT conversion, we instantiate a clean CPU `FloraMindLiteRTStudentNet` and copy detached CPU FP32 tensors (`{k: v.detach().cpu().float() ...}`), verifying SHA-256 digests and `0.999997` cosine similarity.

### Challenge 5: Cloud Run Startup Probe Port (`8080`) & Container Image Size
- **What happened:** Our initial `Dockerfile` bound Uvicorn to port `8000` and pulled CUDA PyTorch wheels (>2 GB bloat), causing Cloud Run's `PORT=8080` startup probe to time out.
- **How we solved it:** We switched `Dockerfile` to `${PORT:-8080}`, used `--extra-index-url https://download.pytorch.org/whl/cpu`, added `.dockerignore`, and bundled our real Cloud TPU v6e checkpoints and benchmark JSON cleanly.

### Challenge 6: Frontend–Backend Integration Polish via Live Browser Verification
- **What happened:** Live end-to-end browser verification caught JSON key mismatches in Studio 1/5/6 and raw JSON overflow in Studio 4's Spatial Contagion Advisory cards.
- **How we solved it:** We aligned all JSON key paths, formatted Contagion & Beneficial Companion cards cleanly, added static asset cache busting (`?v=2.4`), and verified **0 console errors** and **0 failed network requests**.

### Challenge 7: Browser Video Codec Limits (`mp4v` / HEVC `.mov`) & Plain-Language Field Labels
- **What happened:** Smartphone `.mov` clips and OpenCV `mp4v`-encoded `.mp4` videos failed native `<video>` playback in Chromium, and early `CANOPY ROI` / `LESION #1` labels weren't meaningful to real growers.
- **How we solved it:** We added `POST /api/v1/analyze/video` (6-keyframe OpenCV server tracking) + an automatic OpenCV animated keyframe-stream playback fallback whenever `<video>` reports a codec error, replaced cryptic tags with plain plant/disease/symptom names + a pinned `💊 Action:` bar, and built the 5-step animated medication visual guide.

### Challenge 8: Laptop Default Webcam Lock-In & Plug-and-Play External USB Camera Switching
- **What happened:** `getUserMedia({ video: { facingMode: { ideal: "environment" } } })` works on phones, but on Windows/macOS laptops browsers ignore `facingMode` and lock onto the built-in laptop webcam even when an external USB/action camera is attached—and switching cameras without releasing tracks first triggers Windows DirectShow `NotReadableError: Device in use`.
- **How we solved it:** We engineered a Plug-and-Play Universal Camera Manager (`enumerateDevices` + permission unlock on `↻ Scan Cams` + External/Internal/Virtual priority classification + explicit `deviceId: { exact }` with progressive fallbacks + 140 ms track release delay + `devicechange` hot-plug/unplug recovery), verified live across 3 real attached cameras (`OsmoPocket4P`, `USB2.0 FHD UVC WebCam`, and `OBS Virtual Camera`) at `50 FPS`.

---

## 5. Verified Google Cloud TPU v6e Trillium Benchmarks & Cost Economics

### 5.1 Native TPU v6e Trillium Run (`my-project-45563-tpusprint` · `floramind-tpu-v6e`, `us-east1-d`)

| Component | Hardware / Runtime | Throughput | Quality / Compression Metric | XLA Recompiles |
| :--- | :--- | :---: | :--- | :---: |
| **Teacher Vision Net** | Cloud TPU v6e (`xla:0`, `bf16`) | `63.8 img/s` | Lesion `IoU = 0.469` (8 epochs) | **`0`** |
| **Student Distillation** | Cloud TPU v6e (`xla:0`, `bf16`) | `54.1 img/s` | `87.5%` Teacher Agreement · `10.0×` Fewer Params | **`0`** |
| **Temporal Forecaster** | Cloud TPU v6e (`xla:0`, `bf16`) | `398.7 seq/s` | **`Temporal MAE = 1.65`** (Days 1–30) | **`0`** |
| **LiteRT Edge Student** | Mobile / CPU (`INT8` / `FP16`) | `86.3 img/s` | `0.68 MB` INT8 · `11.4 ms` p50 · `0.999997` Cos Sim | N/A |

### 5.2 Cloud-to-Edge Cost & Carbon Economics (Confidence-Gated Hybrid Cascade)

```mermaid
flowchart LR
    Scan["1,000,000 Plant Scans"] --> Gate{"On-Device LiteRT INT8\nConfidence ≥ 82%?"}
    Gate -->|"Yes (76% Routine Scans)"| Edge["Resolved Offline On-Device\n$0.00 Cloud Cost · 11.4 ms Latency"]
    Gate -->|"No (24% Complex / 30d Sim)"| Cloud["Escalated to Cloud TPU v5e/v6e\nFull Multi-Task + Temporal + RAG"]
    Edge --> Total["Blended Cost: $3.55 / 1M Scans\n76.0% Cheaper vs Pure Cloud TPU ($14.80)\n91.6% Cheaper vs NVIDIA A100 ($42.50)\n87.4% Lower Carbon Footprint"]
    Cloud --> Total
```

---

## 6. Reproduce It Yourself in 3 Commands

```bash
# 1. Local Verification & Automated Tests (6/6 Pytest Passing)
python -m pytest -v

# 2. Native Google Cloud TPU v6e / v5e Training & GCS Sync
bash scripts/run_cloud_tpu_vm.sh

# 3. Deploy Your Own Public Production Demo on Google Cloud Run
gcloud run deploy floramind-tpu --source . --region us-central1 --port 8080 --memory 4Gi --cpu 2 --allow-unauthenticated
```

---

## 7. Closing Thoughts

FloraMind TPU proves that **Google Cloud TPU (`v6e Trillium` / `v5e`) + native PyTorch (`torch_xla`) + LiteRT edge distillation + Google Gemini RAG + Cloud Run** can power practical, accessible, scientifically trustworthy agricultural decision support—not just isolated benchmark tables. Whether a grower plugs in an external camera, uploads a walk-around crop video, or snaps a quick leaf photo offline in the field, FloraMind closes the full loop from diagnosis and 30-day simulation to exact step-by-step medication guidance and homography-verified recovery.

- 🌐 **Try the Live 6-Studio App:** https://floramind-tpu-641464845391.us-central1.run.app
- 🎬 **Watch the Video Demo on YouTube:** https://www.youtube.com/watch?v=xMjZTLuT0Kw
- 🌊 **Explore the Interactive Working-Flow Mindmap:** https://mrmohammadalamin.github.io/FloraMindTPU/architecture/floramind_tpu_solution_workflow_mindmap.html
- 💻 **Star & Fork on GitHub:** https://github.com/mrmohammadalamin/FloraMindTPU
