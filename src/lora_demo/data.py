"""Dataset preparation for Natural Language to SQL (b-mc2/sql-create-context)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from lora_demo.config import DemoConfig, SYSTEM_PROMPT


def format_user_prompt(context: str, question: str) -> str:
    """Build the standardized schema + question user message."""
    return f"Schema:\n{context.strip()}\n\nQuestion:\n{question.strip()}"


def build_prompt_messages(context: str, question: str) -> list[dict[str, str]]:
    """Build conversational prompt messages for inference or TRL prompt-completion."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(context, question)},
    ]


def build_sft_example(example: dict[str, Any]) -> dict[str, Any]:
    """Format a row into TRL conversational prompt-completion format.

    Using separate `prompt` and `completion` message lists allows TRL's
    `SFTConfig(completion_only_loss=True)` to mask loss on prompt tokens across
    any chat template without requiring custom Jinja `{% generation %}` tags.
    """
    return {
        "prompt": build_prompt_messages(example["context"], example["question"]),
        "completion": [{"role": "assistant", "content": example["answer"].strip()}],
    }


def _select_diverse_fixed_prompts(eval_records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Pick diverse SQL patterns from the held-out set for side-by-side demos."""
    buckets: list[tuple[str, re.Pattern[str]]] = [
        ("aggregation_count", re.compile(r"\bCOUNT\s*\(", re.IGNORECASE)),
        ("group_by", re.compile(r"\bGROUP\s+BY\b", re.IGNORECASE)),
        ("order_limit", re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)),
        ("min_max_avg", re.compile(r"\b(MIN|MAX|AVG|SUM)\s*\(", re.IGNORECASE)),
        ("multi_condition", re.compile(r"\bWHERE\b.+\b(AND|OR)\b", re.IGNORECASE)),
    ]

    chosen: list[dict[str, Any]] = []
    chosen_indices: set[int] = set()

    for label, pattern in buckets:
        if len(chosen) >= count:
            break
        for idx, rec in enumerate(eval_records):
            if idx in chosen_indices:
                continue
            if pattern.search(rec["answer"]):
                item = dict(rec)
                item["category"] = label
                chosen.append(item)
                chosen_indices.add(idx)
                break

    for idx, rec in enumerate(eval_records):
        if len(chosen) >= count:
            break
        if idx not in chosen_indices:
            item = dict(rec)
            item["category"] = "general_select"
            chosen.append(item)
            chosen_indices.add(idx)

    return chosen


def prepare_datasets(cfg: DemoConfig, force: bool = False) -> dict[str, Any]:
    """Download, deterministically split, and persist train/eval/fixed-demo sets."""
    cfg.ensure_dirs()
    train_path = cfg.data_dir / "train_samples.json"
    eval_path = cfg.data_dir / "eval_samples.json"
    fixed_path = cfg.data_dir / "fixed_prompts.json"

    if not force and train_path.exists() and eval_path.exists() and fixed_path.exists():
        train_records = json.loads(train_path.read_text())
        eval_records = json.loads(eval_path.read_text())
        fixed_records = json.loads(fixed_path.read_text())
        if (
            len(train_records) == cfg.data.train_samples
            and len(eval_records) == cfg.data.eval_samples
            and len(fixed_records) == cfg.data.fixed_demo_samples
        ):
            return {
                "train_records": train_records,
                "eval_records": eval_records,
                "fixed_prompts": fixed_records,
                "paths": {
                    "train": str(train_path),
                    "eval": str(eval_path),
                    "fixed": str(fixed_path),
                },
                "cached": True,
            }

    raw = load_dataset(cfg.data.dataset_id, split="train")
    shuffled = raw.shuffle(seed=cfg.data.seed)

    total_needed = cfg.data.train_samples + cfg.data.eval_samples
    if len(shuffled) < total_needed:
        raise ValueError(
            f"Dataset {cfg.data.dataset_id} has only {len(shuffled)} rows, "
            f"need {total_needed}."
        )

    train_slice = shuffled.select(range(cfg.data.train_samples))
    eval_slice = shuffled.select(range(cfg.data.train_samples, total_needed))

    train_records = [
        {
            "id": f"train_{i}",
            "context": row["context"].strip(),
            "question": row["question"].strip(),
            "answer": row["answer"].strip(),
        }
        for i, row in enumerate(train_slice)
    ]
    eval_records = [
        {
            "id": f"eval_{i}",
            "context": row["context"].strip(),
            "question": row["question"].strip(),
            "answer": row["answer"].strip(),
        }
        for i, row in enumerate(eval_slice)
    ]
    fixed_records = _select_diverse_fixed_prompts(eval_records, cfg.data.fixed_demo_samples)

    train_path.write_text(json.dumps(train_records, indent=2))
    eval_path.write_text(json.dumps(eval_records, indent=2))
    fixed_path.write_text(json.dumps(fixed_records, indent=2))

    return {
        "train_records": train_records,
        "eval_records": eval_records,
        "fixed_prompts": fixed_records,
        "paths": {
            "train": str(train_path),
            "eval": str(eval_path),
            "fixed": str(fixed_path),
        },
        "cached": False,
    }


def load_sft_train_dataset(cfg: DemoConfig) -> Dataset:
    """Load the prepared training split as a TRL-ready Hugging Face Dataset."""
    data = prepare_datasets(cfg, force=False)
    formatted = [build_sft_example(rec) for rec in data["train_records"]]
    return Dataset.from_list(formatted)


TASK_B_SYSTEM_PROMPT = "You are a helpful assistant."


def build_task_b_messages(instruction: str, input_text: str = "") -> list[dict[str, str]]:
    """Build a generic instruction-following prompt for the second-task adapter."""
    content = instruction.strip()
    if input_text.strip():
        content = f"{content}\n\n{input_text.strip()}"
    return [
        {"role": "system", "content": TASK_B_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def load_task_b_dataset(cfg: DemoConfig) -> Dataset:
    """Load a small instruction-following split for the adapter-swap demonstration."""
    raw = load_dataset(cfg.sweep.task_b_dataset_id, split="train")
    shuffled = raw.shuffle(seed=cfg.data.seed)
    count = min(cfg.sweep.task_b_samples, len(shuffled))
    formatted: list[dict[str, Any]] = []
    for row in shuffled.select(range(count)):
        instruction = (row.get("instruction") or "").strip()
        output = (row.get("output") or "").strip()
        if not instruction or not output:
            continue
        formatted.append(
            {
                "prompt": build_task_b_messages(instruction, row.get("input") or ""),
                "completion": [{"role": "assistant", "content": output}],
            }
        )
    return Dataset.from_list(formatted)


def load_eval_splits(cfg: DemoConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return `(fixed_prompts, eval_records)` from prepared disk splits."""
    data = prepare_datasets(cfg, force=False)
    return data["fixed_prompts"], data["eval_records"]
