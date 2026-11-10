"""Local Apple Silicon demonstration of LoRA (Hu et al., 2021)."""

from lora_demo.config import DemoConfig
from lora_demo.device import HardwareProfile, detect_hardware

__all__ = ["DemoConfig", "HardwareProfile", "detect_hardware"]
__version__ = "0.1.0"
