# FloraMind TPU — Flutter & LiteRT Mobile Edge Client

This directory contains the mobile edge inference & offline-to-cloud synchronization module for deploying the TPU-distilled **`FloraMindLiteRTStudentNet`** (`floramind_student_litert.tflite` / `floramind_student_int8.pt`) on Android and iOS devices.

## Key Capabilities
1. **Offline-First On-Device Triage (`<15 ms` latency, `$0.00` cloud cost)**:
   - Runs the 224×224 quantized Student model locally on mobile NPU/GPU/CPU via LiteRT (`tflite_flutter`).
   - Outputs Species Top-K, 18 Disease/Stress probabilities, 9 Universal Phytopathological Symptom Primitives, and the 56×56 Lesion Segmentation Mask.
2. **Confidence-Gated Cloud TPU Cascade**:
   - When on-device confidence is `< 0.72` or when the user requests a 30-day **Counterfactual Growth Simulation** or **Real Recovery Time-Lapse Alignment**, the client seamlessly syncs with the FloraMind FastAPI + Cloud TPU Gateway.
