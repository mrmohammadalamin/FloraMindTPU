---
name: tpu-profiling-and-litert
description: >-
  Use this skill when profiling PyTorch/TorchTPU models with XProf and PyTorch Profiler, analyzing TPU MXU/HBM utilization and XLA compilation metrics, optimizing TPU inference speed and cloud cost economics, or exporting/quantizing models via LiteRT Torch (ai-edge-torch) for mobile and edge deployment.
---

# TPU Profiling (XProf), Inference/Cost Optimization & LiteRT Edge Deployment Skill

This skill governs performance profiling on Google Cloud TPU, inference speed and cost optimization, and model conversion/compression for mobile deployment using the LiteRT toolchain.

## 1. XProf & PyTorch Profiler Workflow

1. **Server Initialization**: Start the XProf trace server via `torch_xla.debug.profiler.start_server(9012)`.
2. **Step-Scoped Trace Annotations**: Wrap forward, backward, and optimizer steps inside `xp.StepTrace('train_step', step_num=step)` and `xp.Trace('forward_pass')` so XProf timelines clearly separate host data loading, device compute, and gradient all-reduce.
3. **XLA Metrics Report Inspection**: After warmup steps (`step >= 5`), inspect `torch_xla.debug.metrics.metrics_report()` to verify:
   - `CompileTime` count remains constant after warmup (zero unexpected dynamic shape recompilations).
   - `aten::` fallback counter is minimized (no heavy ops falling back to host CPU).

## 2. TPU Speed, Cost & Energy Optimization Engine

To demonstrate real-world production value for the Google Cloud TPU Sprint, always benchmark and compare:
1. **Training Speed & Cost Efficiency**:
   - Compare FP32 Baseline vs. `TorchTPU XLA BF16 + Static Shapes + MpDeviceLoader` vs. `Spot/Preemptible Cloud TPU v5e/v6e`.
   - Measure **Images/sec**, **Time-to-Accuracy**, and **Training Cost per Epoch (\$)** using Google Cloud TPU pricing tiers (`v5e` / `v6e Trillium`).
2. **Inference Optimization & Cloud-to-Edge Offloading**:
   - **Static Bucketed Batching**: Pre-compile XLA graphs for fixed batch buckets (`B in [1, 8, 32, 64]`) so production FastAPI serving never triggers runtime XLA compilation.
   - **Confidence-Gated Cascade (Hybrid Edge + Cloud TPU)**:
     - **70–80% of clear routine scans** are resolved on-device via the **LiteRT INT8/FP16 Student Model** (`0 ms` cloud latency, `$0.00` cloud cost, 100% offline capable).
     - **20–30% of complex/ambiguous/multi-symptom cases** escalate to the **Cloud TPU Multi-Task Teacher + Temporal Forecaster + Google Gemini RAG**, reducing total cloud inference cost by **>74%** while maintaining Teacher-level accuracy!

## 3. LiteRT Torch (`ai-edge-torch` / `litert_torch`) Export Pipeline

1. Prepare the student model (`FloraMindLiteRTStudentNet`) on CPU in `.eval()` mode with static sample input `torch.randn(1, 3, 224, 224)`.
2. Export via `ai_edge_torch.convert(model, (sample_input,))` plus INT8 dynamic quantization (`torch.ao.quantization.quantize_dynamic`) and TorchScript mobile export (`mobile_optimizer`), recording SHA-256 model integrity hashes, artifact sizes (MB), and p50/p95 latency (ms).
3. Read [xprof_litert_pipeline.md](./references/xprof_litert_pipeline.md) for code patterns and telemetry JSON schema.
