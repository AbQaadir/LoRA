"""Deterministic NL-to-SQL inference and objective SQLite/normalized evaluation."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import sqlparse
import torch

from lora_demo.data import build_prompt_messages
from lora_demo.device import timed_call
from lora_demo.stats import bootstrap_ci

_SQL_START_RE = re.compile(r"^\s*(SELECT|WITH|INSERT|UPDATE|DELETE)\b", re.IGNORECASE)


def normalize_sql(sql: str) -> str:
    """Normalize SQL formatting, casing, and whitespace for exact-match comparison."""
    cleaned = sql.strip()
    cleaned = cleaned.rstrip(";").strip()
    formatted = sqlparse.format(
        cleaned,
        keyword_case="upper",
        strip_comments=True,
        reindent=False,
    )
    # Collapse whitespace and normalize spacing around punctuation/operators
    formatted = re.sub(r"\s+", " ", formatted).strip()
    formatted = re.sub(r"\s*,\s*", ", ", formatted)
    formatted = re.sub(r"\(\s+", "(", formatted)
    formatted = re.sub(r"\s+\)", ")", formatted)
    formatted = re.sub(r"\s*=\s*", " = ", formatted)
    formatted = re.sub(r"\s*!=\s*", " != ", formatted)
    formatted = re.sub(r"\s*<>\s*", " <> ", formatted)
    formatted = re.sub(r"\s*>=\s*", " >= ", formatted)
    formatted = re.sub(r"\s*<=\s*", " <= ", formatted)
    formatted = re.sub(r'(?<!["\'])\s*>\s*(?!=)', " > ", formatted)
    formatted = re.sub(r'(?<!["\'])\s*<\s*(?![=>])', " < ", formatted)
    formatted = re.sub(r"\s+", " ", formatted).strip()
    # Normalize single vs double quotes inside string literals only conservatively -> lowercase identifiers outside quotes
    return _normalize_case_outside_quotes(formatted)


def _normalize_case_outside_quotes(sql: str) -> str:
    """Lowercase unquoted SQL tokens while preserving string literal contents."""
    out: list[str] = []
    in_quote: str | None = None
    for ch in sql:
        if in_quote is not None:
            out.append(ch)
            if ch == in_quote:
                in_quote = None
        else:
            if ch in ("'", '"'):
                in_quote = ch
                out.append(ch)
            else:
                out.append(ch.lower())
    return "".join(out)


def check_raw_sql_format(output: str) -> bool:
    """Return True if model output is clean raw SQL without markdown or chatty preamble."""
    text = output.strip()
    if not text:
        return False
    if "```" in text:
        return False
    if not _SQL_START_RE.match(text):
        return False
    # Reject multi-paragraph explanations appended after a query
    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if any(
        line.lower().startswith(("explanation", "note:", "this query", "here is", "output:"))
        for line in non_empty_lines
    ):
        return False
    return True


def extract_candidate_sql(output: str) -> str:
    """Extract SQL from raw output or markdown fence (for diagnostic inspection)."""
    text = output.strip()
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def check_sqlite_compiles(schema: str, sql: str) -> tuple[bool, str | None]:
    """Verify whether `sql` compiles cleanly against `schema` in an in-memory SQLite DB.

    Uses `EXPLAIN QUERY PLAN` so the statement is parsed, bound to table/column
    identifiers, and planned without mutating state.
    """
    candidate = sql.strip().rstrip(";")
    if not candidate:
        return False, "Empty SQL output"
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema)
        conn.execute(f"EXPLAIN QUERY PLAN {candidate}")
        return True, None
    except sqlite3.Error as exc:
        return False, str(exc)
    finally:
        conn.close()


def score_prediction(schema: str, gold_sql: str, raw_output: str) -> dict[str, Any]:
    """Compute all three objective NL-to-SQL metrics on a single prediction."""
    raw_format_ok = check_raw_sql_format(raw_output)
    strict_compiles, strict_err = check_sqlite_compiles(schema, raw_output)
    norm_gold = normalize_sql(gold_sql)
    norm_pred = normalize_sql(raw_output)
    exact_match = raw_format_ok and (norm_pred == norm_gold)

    # Also track extracted-SQL match to distinguish formatting errors from logic errors
    extracted = extract_candidate_sql(raw_output)
    extracted_compiles, _ = check_sqlite_compiles(schema, extracted)
    extracted_exact_match = normalize_sql(extracted) == norm_gold

    return {
        "raw_format_ok": raw_format_ok,
        "sqlite_valid": strict_compiles,
        "sqlite_error": strict_err,
        "exact_match": exact_match,
        "extracted_sqlite_valid": extracted_compiles,
        "extracted_exact_match": extracted_exact_match,
        "normalized_gold": norm_gold,
        "normalized_pred": norm_pred,
    }


@torch.inference_mode()
def generate_sql(
    model: torch.nn.Module,
    tokenizer: Any,
    sample: dict[str, Any],
    device: torch.device,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Generate a deterministic SQL prediction for one sample and time it on device."""
    messages = build_prompt_messages(sample["context"], sample["question"])
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    input_len = int(inputs["input_ids"].shape[1])

    def _run() -> torch.Tensor:
        return model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            max_length=None,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    output_ids, elapsed_ms = timed_call(device, _run)
    generated_ids = output_ids[0, input_len:]
    generated_tokens = int(generated_ids.shape[0])
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    tokens_per_sec = (generated_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

    metrics = score_prediction(sample["context"], sample["answer"], raw_output)
    return {
        "id": sample.get("id", ""),
        "category": sample.get("category", ""),
        "context": sample["context"],
        "question": sample["question"],
        "gold_sql": sample["answer"],
        "prediction": raw_output,
        "latency_ms": round(elapsed_ms, 2),
        "generated_tokens": generated_tokens,
        "tokens_per_sec": round(tokens_per_sec, 1),
        **metrics,
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate accuracy, format compliance, SQLite validity, and latency metrics."""
    n = len(records)
    if n == 0:
        return {}
    return {
        "count": n,
        "raw_format_pct": round(100.0 * sum(r["raw_format_ok"] for r in records) / n, 1),
        "sqlite_valid_pct": round(100.0 * sum(r["sqlite_valid"] for r in records) / n, 1),
        "exact_match_pct": round(100.0 * sum(r["exact_match"] for r in records) / n, 1),
        "extracted_sqlite_valid_pct": round(
            100.0 * sum(r["extracted_sqlite_valid"] for r in records) / n, 1
        ),
        "extracted_exact_match_pct": round(
            100.0 * sum(r["extracted_exact_match"] for r in records) / n, 1
        ),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in records) / n, 2),
        "mean_tokens_per_sec": round(sum(r["tokens_per_sec"] for r in records) / n, 1),
    }


_CI_METRICS = {
    "raw_format_pct": "raw_format_ok",
    "sqlite_valid_pct": "sqlite_valid",
    "exact_match_pct": "exact_match",
    "extracted_exact_match_pct": "extracted_exact_match",
}


def summarize_with_ci(
    records: list[dict[str, Any]],
    bootstrap_samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Extend `summarize_results` with bootstrap 95% CIs for the key proportions.

    Adds `<metric>_ci95` entries as `[low_pct, high_pct]`. Existing keys are unchanged
    so older cached artifacts remain readable.
    """
    summary = summarize_results(records)
    if not records:
        return summary
    alpha = 1.0 - confidence
    for out_key, rec_key in _CI_METRICS.items():
        values = [1.0 if r[rec_key] else 0.0 for r in records]
        lo, hi = bootstrap_ci(values, n_boot=bootstrap_samples, alpha=alpha, seed=seed)
        summary[out_key.replace("_pct", "_ci95")] = [round(100.0 * lo, 1), round(100.0 * hi, 1)]
    return summary


def evaluate_model(
    model: torch.nn.Module,
    tokenizer: Any,
    fixed_prompts: list[dict[str, Any]],
    eval_samples: list[dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 128,
    save_path: Path | None = None,
    label: str = "model",
    bootstrap_samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    with_ci: bool = True,
) -> dict[str, Any]:
    """Evaluate a model on both the fixed demo prompts and the held-out eval split."""
    model.eval()

    # Warm up one short pass so first-call Metal kernel compilation doesn't skew prompt #1
    _ = generate_sql(model, tokenizer, fixed_prompts[0], device, max_new_tokens=16)

    eval_results: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for sample in eval_samples:
        res = generate_sql(model, tokenizer, sample, device, max_new_tokens=max_new_tokens)
        eval_results.append(res)
        if sample.get("id"):
            by_id[sample["id"]] = res

    fixed_results: list[dict[str, Any]] = []
    for sample in fixed_prompts:
        sid = sample.get("id", "")
        if sid and sid in by_id:
            item = dict(by_id[sid])
            item["category"] = sample.get("category", "")
            fixed_results.append(item)
        else:
            fixed_results.append(
                generate_sql(model, tokenizer, sample, device, max_new_tokens=max_new_tokens)
            )

    summarize = (
        lambda rows: summarize_with_ci(
            rows, bootstrap_samples=bootstrap_samples, confidence=confidence, seed=seed
        )
        if with_ci
        else summarize_results(rows)
    )
    payload = {
        "label": label,
        "summary": summarize(eval_results),
        "fixed_summary": summarize(fixed_results),
        "fixed_results": fixed_results,
        "eval_results": eval_results,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(payload, indent=2))
    return payload
