"""Rank sweep, PEFT baselines, seed variance, and the consolidated quality matrix."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lora_demo.config import DemoConfig
from lora_demo.device import HardwareProfile, empty_cache
from lora_demo.evaluate import evaluate_model
from lora_demo.model import build_baseline_peft_config, load_trained_adapter
from lora_demo.stats import paired_bootstrap_diff
from lora_demo.train import train_lora_adapter, train_peft_adapter


def _load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def _adapter_size_mb(cfg: DemoConfig, tag: str) -> float | None:
    adapter_dir = cfg.tagged_adapter_path(tag)
    if not adapter_dir.exists():
        return None
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        candidate = adapter_dir / name
        if candidate.exists():
            return round(candidate.stat().st_size / (1024**2), 3)
    total = sum(p.stat().st_size for p in adapter_dir.glob("*.safetensors"))
    return round(total / (1024**2), 3) if total else None


def _adapter_exists(cfg: DemoConfig, tag: str) -> bool:
    return (cfg.tagged_adapter_path(tag) / "adapter_config.json").exists()


def _eval_count(path: Path) -> int | None:
    payload = _load_json(path)
    if not payload:
        return None
    return payload.get("summary", {}).get("count")


def _eval_adapter(
    cfg: DemoConfig,
    hw: HardwareProfile,
    tag: str,
    save_name: str,
    label: str,
) -> dict[str, Any]:
    from lora_demo.data import load_eval_splits

    fixed_prompts, eval_samples = load_eval_splits(cfg)
    peft_model, tokenizer = load_trained_adapter(
        cfg, hw.torch_device, hw.torch_dtype, tag=tag
    )
    result = evaluate_model(
        peft_model,
        tokenizer,
        fixed_prompts,
        eval_samples,
        device=hw.torch_device,
        max_new_tokens=cfg.eval.max_new_tokens,
        save_path=cfg.metrics_dir / save_name,
        label=label,
        bootstrap_samples=cfg.eval.bootstrap_samples,
        confidence=cfg.eval.confidence,
        seed=cfg.train.seed,
    )
    del peft_model
    empty_cache(hw.torch_device)
    return result


def _row_from_eval(
    cfg: DemoConfig,
    tag: str,
    eval_payload: dict[str, Any] | None,
    train_payload: dict[str, Any] | None,
    kind: str,
    label: str,
) -> dict[str, Any] | None:
    if not eval_payload:
        return None
    summary = eval_payload["summary"]
    if kind == "base":
        trainable_params = 0
        peak_mb = None
        train_seconds = None
    else:
        audit = (train_payload or {}).get("parameter_audit", {})
        trainable_params = (train_payload or {}).get("trainable_params")
        if trainable_params is None:
            trainable_params = audit.get("trainable_params")
        peak_mb = ((train_payload or {}).get("peak_memory_mb") or {}).get("driver_mb")
        train_seconds = (train_payload or {}).get("elapsed_seconds")
    return {
        "label": label,
        "kind": kind,
        "eval_count": summary["count"],
        "exact_match_pct": summary["exact_match_pct"],
        "exact_match_ci95": summary.get("exact_match_ci95"),
        "sqlite_valid_pct": summary["sqlite_valid_pct"],
        "sqlite_valid_ci95": summary.get("sqlite_valid_ci95"),
        "raw_format_pct": summary["raw_format_pct"],
        "raw_format_ci95": summary.get("raw_format_ci95"),
        "trainable_params": trainable_params,
        "adapter_mb": _adapter_size_mb(cfg, tag) if kind != "base" else 0.0,
        "peak_memory_mb": peak_mb,
        "train_seconds": train_seconds,
    }


def _grouped_bar_plot(
    rows: list[dict[str, Any]],
    metric: str,
    title: str,
    save_path: Path,
    colors: list[str] | None = None,
) -> Path:
    labels = [r["label"] for r in rows]
    values = [r[metric] for r in rows]
    lows, highs = [], []
    ci_key = metric.replace("_pct", "_ci95")
    for r in rows:
        ci = r.get(ci_key) or [r[metric], r[metric]]
        lows.append(max(0.0, r[metric] - ci[0]))
        highs.append(max(0.0, ci[1] - r[metric]))

    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=150)
    palette = colors or ["#475569", "#16a34a", "#dc2626", "#7c3aed", "#d97706"]
    bars = ax.bar(labels, values, yerr=[lows, highs], capsize=5, color=palette[: len(rows)])
    ax.set_ylabel("Exact Normalized SQL Match (%)", fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", labelsize=9)
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def _rank_sweep_plot(rows: list[dict[str, Any]], save_path: Path) -> Path:
    rows = sorted(rows, key=lambda r: r["rank"])
    ranks = [r["rank"] for r in rows]
    means = [r["exact_match_pct"] for r in rows]
    lows = [max(0.0, r["exact_match_pct"] - (r.get("exact_match_ci95") or [r["exact_match_pct"]])[0]) for r in rows]
    highs = [max(0.0, (r.get("exact_match_ci95") or [r["exact_match_pct"], r["exact_match_pct"]])[1] - r["exact_match_pct"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=150)
    ax.errorbar(ranks, means, yerr=[lows, highs], marker="o", linewidth=2.2,
                capsize=5, color="#2563eb", ecolor="#64748b")
    for x, y, row in zip(ranks, means, rows):
        params = row.get("trainable_params")
        ax.annotate(
            f"{y:.1f}%\n{params:,}p" if params else f"{y:.1f}%",
            xy=(x, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([f"r={r}" for r in ranks])
    ax.set_xlabel("LoRA Rank r (log scale)", fontsize=11)
    ax.set_ylabel("Exact Normalized SQL Match (%)", fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_title("Rank Sweep: Downstream Quality vs. Trainable Parameters", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def _rank_tag(cfg: DemoConfig, rank: int) -> str:
    """Primary rank reuses `r8`; other sweep ranks get distinct tags/alpha."""
    return f"r{rank}" if rank == cfg.lora.r else f"sweep_r{rank}"


def _rank_history(cfg: DemoConfig, rank: int) -> str:
    return (
        f"train_history_r{rank}.json"
        if rank == cfg.lora.r
        else f"train_history_sweep_r{rank}.json"
    )


def run_rank_sweep(cfg: DemoConfig, hw: HardwareProfile, force: bool = False) -> dict[str, Any]:
    """Train (if needed) and evaluate LoRA at each configured rank.

    `alpha` is scaled with rank so `alpha / r` stays fixed at the primary value,
    isolating the effect of rank from the effect of update magnitude.
    """
    cfg.ensure_dirs()
    scaling = cfg.lora.lora_alpha / cfg.lora.r
    for rank in cfg.sweep.ranks:
        tag = _rank_tag(cfg, rank)
        history_name = _rank_history(cfg, rank)
        alpha = int(round(scaling * rank))
        if force or not _adapter_exists(cfg, tag):
            train_lora_adapter(
                cfg,
                hw,
                rank=rank,
                alpha=alpha,
                tag=tag,
                history_name=history_name,
                save_plot=False,
            )
        eval_path = cfg.metrics_dir / f"rank_eval_r{rank}.json"
        if force or _eval_count(eval_path) != cfg.data.eval_samples:
            _eval_adapter(cfg, hw, tag, eval_path.name, f"lora_r{rank}")
    return build_rank_sweep(cfg)


def build_rank_sweep(cfg: DemoConfig) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for rank in cfg.sweep.ranks:
        eval_payload = _load_json(cfg.metrics_dir / f"rank_eval_r{rank}.json")
        train_payload = _load_json(cfg.metrics_dir / _rank_history(cfg, rank))
        row = _row_from_eval(
            cfg, _rank_tag(cfg, rank), eval_payload, train_payload, "lora", f"r={rank}"
        )
        if row:
            row["rank"] = rank
            row["metrics_file"] = str(cfg.metrics_dir / f"rank_eval_r{rank}.json")
            rows.append(row)

    plot_path = cfg.plots_dir / "rank_sweep.png"
    if rows:
        _rank_sweep_plot(rows, plot_path)
    payload = {
        "eval_count": rows[0]["eval_count"] if rows else 0,
        "rows": rows,
        "plot_path": str(plot_path) if rows else None,
    }
    (cfg.metrics_dir / "rank_sweep.json").write_text(json.dumps(payload, indent=2))
    return payload


def _train_and_eval_baseline(
    cfg: DemoConfig, hw: HardwareProfile, kind: str, force: bool
) -> None:
    peft_cfg = build_baseline_peft_config(kind, cfg.baselines)
    if force or not _adapter_exists(cfg, kind):
        train_peft_adapter(
            cfg,
            hw,
            peft_cfg,
            tag=kind,
            title=f"{kind.upper()} baseline on Llama 3.2 1B (NL-to-SQL)",
            seed=cfg.baselines.seed,
            history_name=f"train_{kind}.json",
            attn_implementation="eager" if kind == "prefix" else None,
        )
    eval_path = cfg.metrics_dir / f"{kind}_eval.json"
    if force or _eval_count(eval_path) != cfg.data.eval_samples:
        _eval_adapter(cfg, hw, kind, eval_path.name, kind)


def run_peft_baselines(cfg: DemoConfig, hw: HardwareProfile, force: bool = False) -> dict[str, Any]:
    """Train/evaluate Prefix Tuning and IA3, with a Prompt Tuning fallback.

    Some PEFT/transformers combinations cannot run Prefix Tuning on the SDPA Llama
    path (the prefix cache is longer than the attention mask). If Prefix fails we
    train Prompt Tuning instead and record the substitution explicitly.
    """
    cfg.ensure_dirs()
    status: dict[str, Any] = {}
    for kind in ("prefix", "ia3"):
        try:
            _train_and_eval_baseline(cfg, hw, kind, force)
            status[kind] = {"status": "ok", "used": kind}
        except Exception as exc:  # noqa: BLE001 - record and continue
            empty_cache(hw.torch_device)
            status[kind] = {"status": "failed", "error": str(exc)[:400]}
            if kind == "prefix":
                try:
                    _train_and_eval_baseline(cfg, hw, "prompt", force)
                    status[kind] = {
                        "status": "substituted",
                        "used": "prompt",
                        "note": (
                            "Prefix Tuning is incompatible with this PEFT/transformers "
                            "version (prefix-cache/attention-mask mismatch); Prompt Tuning "
                            "was used as the soft-prompt baseline."
                        ),
                    }
                except Exception as exc2:  # noqa: BLE001
                    status[kind]["fallback_error"] = str(exc2)[:400]

    (cfg.metrics_dir / "peft_baselines_status.json").write_text(json.dumps(status, indent=2))
    return build_peft_baselines(cfg)


def build_peft_baselines(cfg: DemoConfig) -> dict[str, Any]:
    specs = [
        ("lora", f"r{cfg.lora.r}", f"LoRA r={cfg.lora.r}", "lora_eval.json",
         f"train_history_r{cfg.lora.r}.json"),
        ("prefix", "prefix", "Prefix Tuning", "prefix_eval.json", "train_prefix.json"),
        ("prompt", "prompt", "Prompt Tuning", "prompt_eval.json", "train_prompt.json"),
        ("ia3", "ia3", "IA3", "ia3_eval.json", "train_ia3.json"),
    ]
    rows: list[dict[str, Any]] = []
    for kind, tag, label, eval_name, train_name in specs:
        payload = _load_json(cfg.metrics_dir / eval_name)
        train_payload = _load_json(cfg.metrics_dir / train_name)
        row = _row_from_eval(cfg, tag, payload, train_payload, kind, label)
        if row:
            row["metrics_file"] = str(cfg.metrics_dir / eval_name)
            rows.append(row)

    status = _load_json(cfg.metrics_dir / "peft_baselines_status.json")
    plot_path = cfg.plots_dir / "peft_baselines.png"
    if rows:
        _grouped_bar_plot(
            rows,
            "exact_match_pct",
            "PEFT Method Comparison (same data, n=%d)" % rows[0]["eval_count"],
            plot_path,
        )
    payload = {"rows": rows, "status": status, "plot_path": str(plot_path) if rows else None}
    (cfg.metrics_dir / "peft_baselines.json").write_text(json.dumps(payload, indent=2))
    return payload


def run_seed_variance(cfg: DemoConfig, hw: HardwareProfile, force: bool = False) -> dict[str, Any]:
    """Train r=8 LoRA across multiple seeds and evaluate each run."""
    cfg.ensure_dirs()
    rank = cfg.lora.r
    for seed in cfg.sweep.seeds:
        is_primary = seed == cfg.train.seed
        tag = f"r{rank}" if is_primary else f"r{rank}_seed{seed}"
        history_name = (
            f"train_history_r{rank}.json" if is_primary else f"train_history_r{rank}_seed{seed}.json"
        )
        if force or not _adapter_exists(cfg, tag):
            train_lora_adapter(
                cfg,
                hw,
                rank=rank,
                alpha=cfg.lora.lora_alpha,
                seed=seed,
                tag=tag,
                history_name=history_name,
                save_plot=False,
            )
        eval_path = cfg.metrics_dir / f"seed_eval_r{rank}_s{seed}.json"
        if force or _eval_count(eval_path) != cfg.data.eval_samples:
            _eval_adapter(cfg, hw, tag, eval_path.name, f"lora_r{rank}_seed{seed}")
    return build_seed_variance(cfg)


def build_seed_variance(cfg: DemoConfig) -> dict[str, Any]:
    rank = cfg.lora.r
    per_seed: list[dict[str, Any]] = []
    for seed in cfg.sweep.seeds:
        payload = _load_json(cfg.metrics_dir / f"seed_eval_r{rank}_s{seed}.json")
        if not payload:
            continue
        summary = payload["summary"]
        per_seed.append(
            {
                "seed": seed,
                "exact_match_pct": summary["exact_match_pct"],
                "sqlite_valid_pct": summary["sqlite_valid_pct"],
                "raw_format_pct": summary["raw_format_pct"],
                "exact_match_ci95": summary.get("exact_match_ci95"),
            }
        )

    aggregate: dict[str, Any] = {}
    for metric in ("exact_match_pct", "sqlite_valid_pct", "raw_format_pct"):
        values = [row[metric] for row in per_seed]
        aggregate[metric] = {
            "mean": round(statistics.mean(values), 2) if values else None,
            "std": round(statistics.stdev(values), 2) if len(values) > 1 else 0.0,
            "values": values,
        }

    payload = {"rank": rank, "seeds": list(cfg.sweep.seeds), "per_seed": per_seed, "aggregate": aggregate}
    (cfg.metrics_dir / "seed_variance.json").write_text(json.dumps(payload, indent=2))
    return payload


def _paired_metric(
    a_payload: dict[str, Any] | None,
    b_payload: dict[str, Any] | None,
    key: str,
    cfg: DemoConfig,
) -> dict[str, Any] | None:
    if not a_payload or not b_payload:
        return None
    a_by_id = {row["id"]: row for row in a_payload["eval_results"]}
    b_by_id = {row["id"]: row for row in b_payload["eval_results"]}
    ids = sorted(set(a_by_id) & set(b_by_id))
    if not ids:
        return None
    a_vals = [1.0 if a_by_id[i][key] else 0.0 for i in ids]
    b_vals = [1.0 if b_by_id[i][key] else 0.0 for i in ids]
    result = paired_bootstrap_diff(
        a_vals,
        b_vals,
        n_boot=cfg.eval.bootstrap_samples,
        alpha=1.0 - cfg.eval.confidence,
        seed=cfg.train.seed,
    )
    result["n"] = len(ids)
    result["mean_diff_pct"] = round(100.0 * result["mean_diff"], 1)
    return result


def build_quality_matrix(cfg: DemoConfig) -> dict[str, Any]:
    """Compare Base, LoRA, Full FT, Prefix Tuning, and IA3 on identical queries."""
    specs = [
        ("base", "Base (no FT)", "base_eval.json", None),
        ("lora", f"LoRA r={cfg.lora.r}", "lora_eval.json", f"train_history_r{cfg.lora.r}.json"),
        ("full_ft", "Full Fine-Tuning", "full_ft_eval.json", "full_ft_train.json"),
        ("prefix", "Prefix Tuning", "prefix_eval.json", "train_prefix.json"),
        ("prompt", "Prompt Tuning", "prompt_eval.json", "train_prompt.json"),
        ("ia3", "IA3", "ia3_eval.json", "train_ia3.json"),
    ]
    tag_map = {
        "base": None,
        "lora": f"r{cfg.lora.r}",
        "full_ft": "full_ft",
        "prefix": "prefix",
        "prompt": "prompt",
        "ia3": "ia3",
    }
    rows: list[dict[str, Any]] = []
    payloads: dict[str, dict[str, Any]] = {}
    for kind, label, eval_name, train_name in specs:
        eval_path = cfg.metrics_dir / eval_name
        if not eval_path.exists():
            continue
        payload = _load_json(eval_path)
        train_payload = _load_json(cfg.metrics_dir / train_name) if train_name else None
        tag = tag_map[kind]
        row = _row_from_eval(cfg, tag or "", payload, train_payload, kind, label)
        if row:
            row["metrics_file"] = str(eval_path)
            rows.append(row)
            payloads[kind] = payload

    result: dict[str, Any] = {
        "eval_count": rows[0]["eval_count"] if rows else 0,
        "rows": rows,
        "deltas": {
            "lora_vs_base": {
                "exact_match": _paired_metric(payloads.get("lora"), payloads.get("base"), "exact_match", cfg),
                "sqlite_valid": _paired_metric(payloads.get("lora"), payloads.get("base"), "sqlite_valid", cfg),
            },
            "lora_vs_full_ft": {
                "exact_match": _paired_metric(payloads.get("lora"), payloads.get("full_ft"), "exact_match", cfg),
                "sqlite_valid": _paired_metric(payloads.get("lora"), payloads.get("full_ft"), "sqlite_valid", cfg),
            },
        },
    }
    plot_path = cfg.plots_dir / "quality_matrix.png"
    if rows:
        _grouped_bar_plot(
            rows,
            "exact_match_pct",
            "Downstream Quality: Base vs LoRA vs Full FT vs PEFT Baselines (n=%d)" % rows[0]["eval_count"],
            plot_path,
        )
        result["plot_path"] = str(plot_path)

    (cfg.metrics_dir / "quality_matrix.json").write_text(json.dumps(result, indent=2))
    return result
