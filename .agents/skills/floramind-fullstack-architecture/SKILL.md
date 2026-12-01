---
name: floramind-fullstack-architecture
description: >-
  Use this skill when architecting or coding the FloraMind TPU FastAPI backend, OpenCV quantitative leaf biometrics and real-time-lapse video recovery engine, Counterfactual Growth & Disease Simulator, Multi-Plant Farm Dashboard, or Mobile/Web Frontend UI.
---

# FloraMind Full-Stack & Computer Vision Engineering Skill

This skill defines the contracts and implementation standards for the FloraMind TPU backend API, quantitative computer vision pipeline, and mobile-first user interface.

## 1. Quantitative Leaf Biometrics & Recovery Diff Engine

Every plant image or video frame processed by FloraMind computes deterministic biometric indices alongside neural TPU model predictions:
1. **Excess Green Index (`ExG`)**: $\text{ExG} = \frac{2G - R - B}{R + G + B + \epsilon}$ — tracks chlorophyll recovery and canopy vigor over time.
2. **Visible Atmospherically Resistant Index (`VARI`)**: $\text{VARI} = \frac{G - R}{G + R - B + \epsilon}$ — illumination-robust vegetation health metric.
3. **Affected Leaf Area Percentage (`ALAP`)**: Ratio of necrotic/chlorotic lesion pixels (from the Segmentation Head + HSV lesion color thresholding) to total segmented leaf lamina pixels.
4. **Longitudinal Image Registration & Time-Lapse Synthesis**:
   - Aligns sequential follow-up photos ($t_0, t_1, \dots, t_n$) using OpenCV keypoint homography (`ORB` + `RANSAC`) so before/after overlays and generated time-lapse videos (`MP4` / `GIF` / interactive frame scrubber) show true biological changes.
   - Computes `recovery_verdict`: `"recovering"` ($\Delta \text{ALAP} < -2\%$ and $\Delta \text{ExG} > 0$), `"stabilized"`, or `"deteriorating_intervene"`.

## 2. Backend & Frontend System Contracts

Read [system_contracts.md](./references/system_contracts.md) for the exact FastAPI endpoint layout and UI module specifications.
