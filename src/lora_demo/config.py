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
    """Dataset and deterministic split configuration.

    Train is always sliced first (`[0:train_samples]`), so increasing `eval_samples`
    extends the held-out set without changing the training rows.
    """

    dataset_id: str = "b-mc2/sql-create-context"
    train_samples: int = 1000
    eval_samples: int = 200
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
    """Deterministic generation, latency benchmark, and uncertainty settings."""

    max_new_tokens: int = 128
    latency_warmup_runs: int = 10
    latency_trials: int = 50
    latency_seq_len: int = 128
    bootstrap_samples: int = 2000
    confidence: float = 0.95


@dataclass
class FullFTConfigSpec:
    """Full fine-tuning baseline (no adapter), tuned for a 24 GB MPS budget."""

    learning_rate: float = 2e-5
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    max_length: int = 512
    fallback_max_length: int = 256
    gradient_checkpointing: bool = True
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    logging_steps: int = 5


@dataclass
class BaselineConfigSpec:
    """Non-LoRA PEFT baselines compared against LoRA."""

    prefix_num_virtual_tokens: int = 20
    prompt_num_virtual_tokens: int = 20
    ia3_target_modules: tuple[str, ...] = ("k_proj", "v_proj", "down_proj")
    ia3_feedforward_modules: tuple[str, ...] = ("down_proj",)
    seed: int = 42


@dataclass
class SweepConfigSpec:
    """Rank sweep, seed variance, and two-task swap settings."""

    ranks: tuple[int, ...] = (1, 4, 8, 32)
    seeds: tuple[int, ...] = (42, 43, 44)
    task_b_dataset_id: str = "tatsu-lab/alpaca"
    task_b_samples: int = 500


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
    full_ft: FullFTConfigSpec = field(default_factory=FullFTConfigSpec)
    baselines: BaselineConfigSpec = field(default_factory=BaselineConfigSpec)
    sweep: SweepConfigSpec = field(default_factory=SweepConfigSpec)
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

    def tagged_adapter_path(self, tag: str) -> Path:
        """Adapter directory keyed by an arbitrary tag (e.g. `r8_seed43`, `task_b`)."""
        return self.adapters_dir / tag

    @property
    def full_ft_dir(self) -> Path:
        return self.adapters_dir / "full_ft"

    @property
    def task_b_dir(self) -> Path:
        return self.adapters_dir / "task_b"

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
