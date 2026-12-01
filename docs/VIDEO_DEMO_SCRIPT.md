# FloraMind TPU — Production Video Demo Script (3-Minute Google Cloud TPU Sprint Submission)

> **Project Title:** FloraMind TPU — AI-Powered Universal Plant Intelligence, Predictive Health Monitoring, Growth Simulation & Autonomous Remediation  
> **Tagline:** *Identify. Predict. Protect. Restore. Grow.*  
> **Live Production Demo URL:** https://floramind-tpu-641464845391.us-central1.run.app  
> **Interactive OpenAPI Docs:** https://floramind-tpu-641464845391.us-central1.run.app/docs  
> **GCP Project ID:** `my-project-45563-tpusprint` | **Cloud TPU:** `floramind-tpu-v6e` (`v6e-1` Trillium, `us-east1-d`) | **GCS Bucket:** `gs://my-project-45563-tpusprint-floramind/tpu_v6e_run/`  
> **Target Duration:** `2:55 – 3:00` (1080p, 60fps, 16:9 widescreen)

---

## Pre-Recording Checklist (2 Minutes Before Pressing Record)

1. **Browser Window (`1920×1080`, `90%` or `100%` zoom, clean bookmarks bar hidden):**
   - **Tab 1:** `https://floramind-tpu-641464845391.us-central1.run.app` (loaded on Studio 1 with **Tomato Early Blight** already analyzed).
   - **Tab 2:** `docs/floramind_tpu_interactive_mindmap.html` (optional 5-second animated intro/outro visual!).
   - **Tab 3:** `https://floramind-tpu-641464845391.us-central1.run.app/api/v1/tpu/benchmarks` (raw live JSON proof of `active_device: "xla:0"`, `is_tpu: true`, `recompilations_count: 0`).
2. **Terminal Window (Dark theme, large 15pt font):**
   - Ready to show your real Cloud TPU v6e Trillium output (`artifacts/benchmarks/tpu_sprint_benchmarks.json` or live `gcloud compute tpus tpu-vm ssh` output).
3. **Recording Tool:**
   - **OBS Studio** (1080p60 MP4, mic noise suppression enabled) or **Windows Snipping Tool** (`Win + Shift + R`) or **Loom**.
4. **Audio Check:** Speak slightly slower than normal conversational speed, pausing 0.5 seconds on each tab switch so viewers can read the UI charts.

---

## Shot-by-Shot Script & Narration

### Scene 1 — Hook & Project Vision (`0:00 – 0:25`)
- **On Screen:**
  - Start on **Tab 2** (`floramind_tpu_interactive_mindmap.html` — 5 seconds of animated orbiting architecture mindmap) OR directly on **Tab 1** (`https://floramind-tpu-641464845391.us-central1.run.app`) showing the header, URL bar, and **Studio 1**.
- **Mouse Action:** Gently hover over the top navigation showing all 6 studios.
- **Narration:**
  > "Most agricultural AI apps stop at naming a plant or outputting a single disease label. Farmers and gardeners are left asking: *How fast will this spread? What safe treatment should I apply? And is my plant actually recovering?*
  >
  > Welcome to **FloraMind TPU** — a production, cloud-to-edge plant intelligence platform trained natively on **Google Cloud TPU v6e Trillium** with **PyTorch and TorchTPU (`torch_xla`)**. FloraMind closes the complete **Detect → Predict → Remediate → Monitor → Recover** loop for **any plant, field crop, orchard, herb, or houseplant**."

---

### Scene 2 — Studio 1: Universal Plant Scanner, Biometrics & Safety Gate (`0:25 – 0:55`)
- **On Screen:** **Studio 1 — Universal Plant Scanner** on `https://floramind-tpu-641464845391.us-central1.run.app`.
- **Mouse Action:**
  1. Click the **Tomato Early Blight** preset (already active) and point to the **Annotated Lesion Segmentation Overlay** and **Leaf Biometrics HUD**.
  2. Scroll smoothly past the **9 Universal Phytopathological Symptom Primitives**, **Microclimate VPD & Fungal DSV Card**, **4-Step IPM Remediation Plan**, and **Mandatory Toxicity & Non-Diagnosis Vault**.
  3. *(Optional 5-second power move)*: Click **Paddy Rice Blast** or type `"Alphonso Mango Tree"` in the Open-World Plant Hint box and click **Run Multimodal Analysis** to prove universal any-plant coverage.
- **Narration:**
  > "Here in Studio 1, a user uploads a leaf photo or video frame. Our pipeline runs a security and privacy gate — validating magic bytes and scrubbing EXIF GPS coordinates — before executing our multi-task TPU vision model and deterministic OpenCV leaf biometrics.
  >
  > We immediately get the species taxonomy, a spatial lesion segmentation overlay, quantitative **Affected Leaf Area Percentage (ALAP)**, and **Excess Green (`ExG`)** chlorophyll vigor. Even for unseen plant species worldwide, our **9 Universal Symptom Primitives** and **Vapor Pressure Deficit (`VPD`) / Fungal Disease Severity Value (`DSV`)** physics engine separate abiotic heat stress from fungal infection.
  >
  > Notice our strict scientific safety guardrails: every scan is explicitly labeled as a **Visual Symptom Assessment — not a confirmed lab diagnosis**, paired with a 4-step organic-first IPM remediation plan and mandatory **human and pet toxicity warnings**."

---

### Scene 3 — Studio 2: 30-Day Counterfactual Growth & Disease Simulator (`0:55 – 1:25`)
- **On Screen:** Click tab **📈 2. 30-Day Simulator**.
- **Mouse Action:**
  1. Show the 3-curve SVG trajectory chart (**Untreated**, **Recommended IPM**, **Optimal Cultivation**) and the `AI-SIMULATED PROBABILISTIC FORECAST` badge.
  2. Drag the **Intervention Start Day** slider from `Day 1` to `Day 10` (watch the curves shift in real time!).
  3. Toggle the metric button from **Canopy Health (0–100)** to **ALAP Lesion Area (%)** and scroll briefly over the **Day 1, Day 3, Day 7, Day 14, Day 30** stage cards.
- **Narration:**
  > "In Studio 2, our TPU-trained **`FloraMindTemporalForecaster`** moves beyond static diagnosis. Using current leaf severity, species, and microclimate telemetry, it simulates three 30-day counterfactual trajectories: **Untreated Progression**, **Recommended IPM Remediation**, and **Optimal Cultivation**.
  >
  > Watch what happens when I delay treatment from Day 1 to Day 10 — the simulator immediately recalculates the lesion expansion curve and uncertainty bounds across Days 1, 3, 7, 14, and 30. Crucially, every simulation is transparently badged as an **AI-Simulated Forecast**, never misrepresented as a real future photo."

---

### Scene 4 — Studio 3: Real Plant Recovery Time-Lapse & Forecast Validation (`1:25 – 1:55`)
- **On Screen:** Click tab **🎬 3. Recovery Time-Lapse**.
- **Mouse Action:**
  1. Show the animated **Real Recovery Time-Lapse Player** (`REAL RECORDED OBSERVATION`) stepping through Day 1 → Day 3 → Day 7 → Day 14.
  2. Point to the **ORB/RANSAC Homography Inliers** badge, **$\Delta \text{ALAP}\%$**, and **$\Delta \text{ExG}$** chlorophyll recovery scorecards.
  3. Point to the **Initial TPU Forecast vs. Actual Observed Recovery** validation curve and the aligned multi-date filmstrip below.
- **Narration:**
  > "Studio 3 delivers FloraMind's strongest real-world differentiator: **proof of actual plant recovery**.
  >
  > As the grower captures follow-up photos after treatment, our **OpenCV ORB and RANSAC Homography engine** geometrically aligns every date to Day 1, builds a genuine recorded time-lapse, and measures real biological change — shrinking lesion area and rising Excess Green vigor. Finally, we overlay the **Actual Observed Recovery** directly against our **Initial TPU Forecast** to measure real-world prediction accuracy."

---

### Scene 5 — Studio 4 (Farm Dashboard & Continual TPU Fine-Tuning) & Studio 5 (Multilingual Assistant) (`1:55 – 2:20`)
- **On Screen:** Click tab **🌾 4. Farm Dashboard**, then briefly click **💬 5. AI Assistant**.
- **Mouse Action:**
  1. In Studio 4, highlight the **Zone A — Solanaceae HIGH Contagion Alerts** (Tomato blight alerting neighboring Potato Row 1) and the **Beneficial Companion Synergy** card (Tomato + Sweet Basil).
  2. Point to the **Register Custom Species + On-Demand TorchTPU Head Adaptation** form.
  3. Switch to Studio 5, change the language dropdown (e.g., `English` → `বাংলা` / `Español` / `हिन्दी`), toggle **Beginner / Expert**, and flash the 4 interactive care guides.
- **Narration:**
  > "For multi-plant farms and gardens, Studio 4 tracks every plot by zone and runs a **Spatial & Taxonomic Contagion Map** — automatically alerting neighboring potato rows when Solanaceae blight hits a tomato plot. Growers can also register any local crop variety and trigger **On-Demand TorchTPU classification-head adaptation** in seconds.
  >
  > And in Studio 5, our grounded **Botanical RAG + Google Gemini Multimodal assistant** supports seven languages, voice queries, beginner-to-agronomist depth toggles, and visual step-by-step care guides."

---

### Scene 6 — Studio 6: Google Cloud TPU v6e Trillium, XProf & LiteRT Cost/Speed Proof (`2:20 – 2:58`)
- **On Screen:** Click tab **⚡ 6. TPU Observatory**, then briefly switch to **Tab 3** (`/api/v1/tpu/benchmarks`) or your terminal showing the real Cloud TPU v6e run log.
- **Mouse Action:**
  1. Highlight the live hardware telemetry cards: **`TPU_XLA` (`xla:0`)**, **`bfloat16`**, **`0` XLA Recompilations** across `192` steps.
  2. Hover over the **Cloud TPU v6e Trillium / v5e vs. NVIDIA A100/L4 GPU vs. Hybrid LiteRT Edge Cascade** table showing **`76.0%` cloud cost savings vs. pure Cloud TPU (`91.6%` vs. A100 GPU)**.
  3. Scroll to the **XProf Step-Trace Breakdown** and the **Teacher → Student `10.0×` Distillation & INT8 Quantization Table** with SHA-256 checksums.
- **Narration:**
  > "Finally, Studio 6 opens the hood on our **Google Cloud TPU engineering**. All three neural models were trained natively on a **Google Cloud TPU v6e Trillium VM (`xla:0`)** using PyTorch and TorchTPU (`torch_xla 2.9.0`) in **`bfloat16`**.
  >
  > By enforcing static `224×224` vision tensors, `T=8` padded temporal sequences, and static bucketed inference batches, we achieved **zero XLA graph recompilations across 192 training steps**, instrumented with **XProf** on port 9012.
  >
  > We then distilled our Cloud TPU Vision Transformer Teacher `10×` down into a sub-megabyte **LiteRT / INT8 Edge Student** for mobile phones and Flutter clients. Because 76% of clear routine scans resolve offline on-device at zero cloud cost — escalating only complex multi-symptom cases and 30-day simulations to Google Cloud TPU — FloraMind cuts cloud inference costs by **76% versus pure Cloud TPU** and **over 91% versus A100 GPUs**.
  >
  > **FloraMind TPU: Identify. Predict. Protect. Restore. Grow.** Thank you!"

---

## Bonus: Live Terminal Command to Flash During Scene 6 (Optional 5-Second B-Roll)

```bash
# Show real TPU v6e Trillium artifacts stored in Google Cloud Storage
gcloud storage ls -l gs://my-project-45563-tpusprint-floramind/tpu_v6e_run/checkpoints/
gcloud storage ls -l gs://my-project-45563-tpusprint-floramind/tpu_v6e_run/litert_edge/

# Verify live public Cloud Run endpoint returns real xla:0 TPU benchmark telemetry
curl -s https://floramind-tpu-641464845391.us-central1.run.app/api/v1/tpu/benchmarks | python -m json.tool | head -n 35
```
