"""Configuration dataclasses for the local Apple Silicon LoRA demonstration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert SQL assistant. Given a database schema and a question, "
    "return ONLY a valid SQL query with no explanation or markdown formatting."
)


@dataclass
class ModelConfig:
    """Base pretrained model configuration."""

    model_id: str = "unsloth/Llama-3.2-1B-Instruct"
    prefer_bf16: bool = True


@dataclass
class DataConfig:
    """Dataset and deterministic split configuration."""

    dataset_id: str = "b-mc2/sql-create-context"
    train_samples: int = 1000
    eval_samples: int = 50
    fixed_demo_samples: int = 5
    seed: int = 42


@dataclass
class LoraConfigSpec:
    """LoRA hyperparameters matching Hu et al. (2021) Sections 4.2 & 7.1."""

    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    bias: str = "none"


@dataclass
class TrainConfigSpec:
    """SFTTrainer hyperparameters matching Hu et al. (2021) Appendix D.4."""

    learning_rate: float = 2e-4
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_length: int = 512
    lr_scheduler_type: str = "linear"
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    logging_steps: int = 5
    seed: int = 42


@dataclass
class EvalConfigSpec:
    """Deterministic generation and latency benchmark settings."""

    max_new_tokens: int = 128
    latency_warmup_runs: int = 10
    latency_trials: int = 50
    latency_seq_len: int = 128


@dataclass
class PaperAnalysisConfig:
    """Section 7 SVD feature amplification and subspace similarity settings."""

    secondary_rank: int = 32
    highlight_layer: int | None = None  # Defaults to middle layer (num_layers // 2)
    skip_second_rank: bool = False


@dataclass
class DemoConfig:
    """Top-level configuration container."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfigSpec = field(default_factory=LoraConfigSpec)
    train: TrainConfigSpec = field(default_factory=TrainConfigSpec)
    eval: EvalConfigSpec = field(default_factory=EvalConfigSpec)
    analysis: PaperAnalysisConfig = field(default_factory=PaperAnalysisConfig)
    output_dir: Path = Path("outputs")

    @property
    def data_dir(self) -> Path:
        return self.output_dir / "data"

    @property
    def adapters_dir(self) -> Path:
        return self.output_dir / "adapters"

    @property
    def metrics_dir(self) -> Path:
        return self.output_dir / "metrics"

    @property
    def plots_dir(self) -> Path:
        return self.output_dir / "plots"

    def adapter_path(self, rank: int | None = None) -> Path:
        r = rank if rank is not None else self.lora.r
        return self.adapters_dir / f"r{r}"

    def ensure_dirs(self) -> None:
        for path in (
            self.output_dir,
            self.data_dir,
            self.adapters_dir,
            self.metrics_dir,
            self.plots_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["output_dir"] = str(self.output_dir)
        return raw
