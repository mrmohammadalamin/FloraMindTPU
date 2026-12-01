# FloraMind TPU — Backend API & Frontend UI Contracts

## 1. FastAPI Endpoints (`/api/v1`)

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/v1/health` | `GET` | Returns system status, active compute device (`TPU_XLA`, `CUDA`, `CPU`), loaded Teacher/Student/Temporal models, and RAG corpus count. |
| `/api/v1/analyze` | `POST` | Multimodal plant analysis: accepts image/video frame + environmental context; returns Species ID, Disease/Stress Detection, Lesion Mask & Biometrics (`ExG`, `VARI`, `ALAP`), 30-day Predictive Scenarios (`Day 1, 3, 7, 14, 30`), Grounded Cultivation & IPM Remediation Plan, and Safety/Toxicity Envelope. |
| `/api/v1/simulate` | `POST` | Counterfactual What-If Simulator: recalculates 30-day health & lesion progression curves given custom user sliders (`temperature_c`, `humidity_pct`, `soil_moisture_pct`, `intervention_type`, `start_day`). |
| `/api/v1/plants` | `GET` / `POST` | Multi-Plant Garden & Farm Registry: list or register tracked plants with zone/greenhouse location and companion-planting contagion alerts. |
| `/api/v1/plants/{plant_id}/observations` | `POST` | Real-World Recovery Monitoring: logs a follow-up photo/video, aligns it against Day 1, calculates $\Delta \text{ALAP}$ and $\Delta \text{ExG}$, compares observed outcome vs. original AI forecast, and synthesizes the updated real time-lapse. |
| `/api/v1/assistant/chat` | `POST` | Conversational & Multilingual Botanical RAG Assistant with beginner/expert depth toggle and safety guardrails. |
| `/api/v1/tpu/benchmarks` | `GET` / `POST` | TPU Sprint Observatory: returns TorchTPU (`torch_xla`) training benchmarks, BF16 vs. FP32 throughput, XProf profiling telemetry, and LiteRT student quantization metrics, or triggers a live benchmark run. |

## 2. Frontend Experience Modules

1. **Smart Capture & Multimodal Diagnosis Studio**: Photo/video upload or live demo presets (Tomato Early Blight, Tomato Late Blight, Chilli Bacterial Spot, Healthy Recovery sequence) with interactive Lesion Segmentation heatmap overlay and Smart Capture Coach.
2. **Predictive Health & Counterfactual Growth Simulator**: Interactive chart and visual stage cards for **Day 1, Day 3, Day 7, Day 14, and Day 30** comparing *Untreated*, *Recommended IPM Remediation*, and *Optimal Cultivation*, clearly labeled as `AI-Simulated Forecast`.
3. **Real Plant Recovery Time-Lapse & Forecast Comparator**: Side-by-side before/after alignment, animated real time-lapse player, quantitative $\Delta \text{ALAP}$ / $\Delta \text{ExG}$ scorecards, and **Predicted vs. Actual Observed Recovery** validation curve.
4. **Cultivation, IPM Remediation & Botanical Safety Vault**: Step-by-step recovery checklist, soil/weather VPD microclimate cards, and referenced nutritional/medicinal/toxicity badges.
5. **Multi-Plant Farm Dashboard & Companion Contagion Map**: Zone-based plant health cards, watering/treatment schedules, and spatial contagion alerts.
6. **TPU Sprint & LiteRT Engineering Lab**: Interactive XProf telemetry, Teacher-to-Student distillation metrics, XLA compilation report, and LiteRT edge model inspector.
