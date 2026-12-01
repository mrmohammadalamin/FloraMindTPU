---
name: tpu-pytorch-training
description: >-
  Use this skill when designing, implementing, or running PyTorch and TorchTPU (torch_xla) model training, fine-tuning, or teacher-student distillation pipelines for FloraMind TPU (plant species classification, disease/symptom detection, lesion segmentation, and temporal health progression forecasting).
---

# TPU PyTorch & TorchTPU Training Skill

This skill provides the architectural patterns and step-by-step runbook for building and executing FloraMind TPU's custom machine learning models on Google Cloud TPU (`torch_xla` PJRT) with seamless local fallback.

## 1. Model Suite Overview

FloraMind TPU trains a coordinated 3-part model suite:
1. **`FloraMindMultiTaskVisionNet` (Teacher & Cloud Vision Model)**:
   - Shared Vision Backbone (`ViT-B/16` or `ConvNeXt-Tiny` / `MobileNetV3-Large`)
   - **Head A — Species Classifier**: Predicts botanical species + taxonomic family logits and embeddings.
   - **Head B — Disease, Pest & Abiotic Stress Detector**: Multi-label / multi-class head predicting disease states (e.g., Healthy, Early Blight, Late Blight, Bacterial Spot, Septoria Leaf Spot, Spider Mites, Nitrogen/Potassium/Magnesium Deficiency, Drought Wilt).
   - **Head C — Symptom & Lesion Segmentation Mask**: Lightweight decoder outputting a spatial lesion probability map (`H/4 x W/4` upsampled to `H x W`) to quantify **Affected Leaf Area Percentage (ALAP)**.
2. **`FloraMindTemporalForecaster` (Longitudinal Health & Progression Model)**:
   - Transformer / GRU sequence model taking historical observation states $\mathbf{x}_{1:t} = [\mathbf{z}_{\text{vis}}, \text{ALAP}, \text{ExG}, T_{\text{air}}, \text{RH}, \text{SoilMoisture}, \text{VPD}, \text{InterventionCode}, \Delta t]$ and forecasting health & lesion trajectories for **Day 1, Day 3, Day 7, Day 14, and Day 30** under 3 counterfactual scenarios:
     1. `untreated` (No intervention)
     2. `recommended_remediation` (IPM treatment plan applied)
     3. `optimal_cultivation` (Treatment + ideal microclimate/watering adjustment)
3. **`FloraMindLiteRTStudentNet` (Edge Mobile Model)**:
   - Compact `MobileNetV3` architecture trained via **TPU Teacher-Student Knowledge Distillation** ($\mathcal{L}_{\text{KD}} = (1-\alpha)\mathcal{L}_{\text{CE}} + \alpha T^2 \text{KL}(p_T/T \parallel p_S/T) + \beta \|\mathbf{A}_T - \mathbf{A}_S\|_2^2$) for on-device LiteRT inference.

## 2. Reference Patterns & Templates

- Read [torchtpu_xla_patterns.md](./references/torchtpu_xla_patterns.md) for the `TPUDeviceManager`, `bfloat16` mixed precision loop, static shape enforcement, and `xm.add_step_closure` patterns.
- Use [training_config_template.yaml](./resources/training_config_template.yaml) as the canonical hyperparameter and dataset configuration schema.

## 3. Verification Checklist

1. Confirm all tensor shapes inside `train_step` and `eval_step` are static across batches (`drop_last=True` on training `DataLoader`).
2. Confirm `xm.optimizer_step(optimizer)` (or `TPUDeviceManager.optimizer_step`) is used instead of bare `optimizer.step()` when running on XLA devices.
3. Verify training outputs a structured JSON benchmark report containing `throughput_img_per_sec`, `step_time_ms`, `precision_mode` (`bf16`/`fp32`), `recompilations_count`, and validation metrics (`top1_acc`, `macro_f1`, `lesion_iou`, `temporal_mae`).
