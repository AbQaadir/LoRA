"""Shared Trainer callbacks."""

from __future__ import annotations

import torch
from transformers import TrainerCallback

from lora_demo.device import get_accelerator_memory_mb


class PeakMemoryCallback(TrainerCallback):
    """Track the maximum driver-allocated accelerator memory seen during training."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.peak_mb = 0.0

    def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
        mem = get_accelerator_memory_mb(self.device)
        self.peak_mb = max(self.peak_mb, mem["driver_mb"])
        return control
