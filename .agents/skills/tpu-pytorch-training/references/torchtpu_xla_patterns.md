# TorchTPU (`torch_xla`) Implementation Patterns

## 1. Unified Hardware-Agnostic `TPUDeviceManager`

Always wrap `torch_xla` imports so the exact same training and inference codebase executes natively on Google Cloud TPU VMs (`PJRT_DEVICE=TPU`) and falls back cleanly on local GPU/CPU environments:

```python
import os
import torch

class TPUDeviceManager:
    def __init__(self, prefer_bf16: bool = True):
        self.is_tpu = False
        self.xm = None
        self.pl = None
        self.xr = None
        try:
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.parallel_loader as pl
            import torch_xla.runtime as xr
            self.xm = xm
            self.pl = pl
            self.xr = xr
            self.device = xm.xla_device()
            self.is_tpu = True
        except ImportError:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.prefer_bf16 = prefer_bf16

    def optimizer_step(self, optimizer: torch.optim.Optimizer):
        if self.is_tpu and self.xm is not None:
            self.xm.optimizer_step(optimizer)
        else:
            optimizer.step()

    def mark_step(self):
        if self.is_tpu and self.xm is not None:
            self.xm.mark_step()

    def add_step_closure(self, fn, args=()):
        if self.is_tpu and self.xm is not None:
            self.xm.add_step_closure(fn, args=args)
        else:
            fn(*args)

    def wrap_loader(self, loader):
        if self.is_tpu and self.pl is not None:
            return self.pl.MpDeviceLoader(loader, self.device)
        return loader
```

## 2. Preventing XLA Graph Recompilations

1. **Fixed Image Tensor Shapes**: Always resize/pad images to `(B, 3, 224, 224)` and use `drop_last=True` during training so the last batch does not trigger a new XLA graph compilation for a smaller batch size `B' < B`.
2. **Fixed Temporal Sequence Length**: Pad all longitudinal plant histories to `max_seq_len = 8` with a boolean `padding_mask` tensor of shape `(B, 8)` rather than passing variable-length sequences.
3. **Avoid Host Sync inside Step**: Never call `loss.item()` on every batch before `optimizer_step`. Register logging inside `add_step_closure`.
