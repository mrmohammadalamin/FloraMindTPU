# XProf Profiling & LiteRT Conversion Reference

## 1. Step-Annotated XProf Instrumentation Pattern

```python
from contextlib import nullcontext

def get_xprof_context(name: str, is_step: bool = False, step_num: int = 0):
    try:
        import torch_xla.debug.profiler as xp
        if is_step:
            return xp.StepTrace(name, step_num=step_num)
        return xp.Trace(name)
    except ImportError:
        return nullcontext()
```

## 2. LiteRT Conversion & Verification Pattern

```python
import time
import torch

def export_to_litert_or_edge_bundle(model: torch.nn.Module, output_dir: str):
    model.eval().cpu()
    sample = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        ref_out = model(sample)

    # Attempt native ai_edge_torch / litert_torch conversion first
    try:
        import ai_edge_torch
        edge_model = ai_edge_torch.convert(model, (sample,))
        tflite_path = f"{output_dir}/floramind_student_litert.tflite"
        edge_model.export(tflite_path)
        backend = "ai_edge_torch"
    except ImportError:
        # Cross-platform mobile TorchScript / quantized mobile export fallback
        traced = torch.jit.trace(model, sample)
        tflite_path = f"{output_dir}/floramind_student_mobile.ptl"
        traced.save(tflite_path)
        backend = "torchscript_mobile_fallback"

    return {
        "artifact_path": tflite_path,
        "export_backend": backend,
        "input_shape": [1, 3, 224, 224],
    }
```
