"""Shared Modal, W&B, model, dataset, and Q4 diagnostic utilities for MLC-PPO."""

from __future__ import annotations

import collections
import hashlib
import math
import statistics
from typing import Any

# Pinned model & dataset revisions matching Tanmay's GURU Qwen3-4B experiments.
QWEN3_4B_MODEL = "Qwen/Qwen3-4B"
QWEN3_4B_REV = "1cfa9a7208912126459214e8b04321603b3df60c"

GURU_DATASET = "IFM/guru-RL-92k"
GURU_REV = "2e2790a962a3c099bfb5ea61389cbf98a5ea439b"

POISE_REPO_URL = "https://github.com/holi-lab/POISE.git"
POISE_REPO_REV = "d6809b83127b09983ebeb0dd6c248e3b1c75fbf4"

VOLUME_NAME = "mlc-ppo-guru"
WANDB_PROJECT = "mlc-ppo-mcpo"

# Non-code external benchmarks from holi-lab/POISE matching Tanmay's reported tables.
POISE_EXTERNAL_BENCHMARKS: list[tuple[str, int]] = [
    ("math__math_500.parquet", 1),
    ("stem__gpqa_diamond_198.parquet", 1),
    ("logic__zebra_puzzle_dataset_200.parquet", 1),
    ("table__hitab_1k.parquet", 1),
    ("ood__ifeval_541.parquet", 1),
    ("math__aime_2025_30.parquet", 32),
]


def detect_repetition_loop(
    token_ids: list[int],
    *,
    ngram: int = 20,
    min_repeats: int = 3,
    tail_window: int = 4096,
) -> bool:
    """Flag repetitive n-gram loops at stride 1 (catches loops of any period)."""
    if len(token_ids) < ngram * min_repeats:
        return False
    window = token_ids[-tail_window:] if len(token_ids) > tail_window else token_ids
    counts: dict[tuple[int, ...], int] = {}
    for i in range(0, len(window) - ngram + 1):
        gram = tuple(window[i : i + ngram])
        c = counts.get(gram, 0) + 1
        if c >= min_repeats:
            return True
        counts[gram] = c
    return False


def percentile(values: list[int | float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (len(xs) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (idx - lo))


def summarize_guru_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate + per-domain accuracy, reward, and Q4 length/truncation/loop metrics."""
    by_domain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_domain[r["domain"]].append(r)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        scored = [x for x in items if x.get("reward") is not None]
        exact = sum(1 for x in scored if float(x["reward"]) == 1.0)
        reward_sum = sum(float(x["reward"]) for x in scored)
        truncated = sum(1 for x in items if x.get("finish_reason") == "length")
        loops = sum(1 for x in items if x.get("is_loop"))
        lengths = [int(x["completion_tokens"]) for x in items]
        correct_lengths = [
            int(x["completion_tokens"]) for x in scored if float(x["reward"]) == 1.0
        ]
        non_trunc = [x for x in scored if x.get("finish_reason") != "length"]
        non_trunc_exact = sum(1 for x in non_trunc if float(x["reward"]) == 1.0)
        alt_eos_hits = sum(1 for x in items if x.get("has_alt_eos_151643"))
        return {
            "count": n,
            "scored": len(scored),
            "errors": n - len(scored),
            "exact_success": exact,
            "exact_acc": exact / len(scored) if scored else 0.0,
            "mean_reward": reward_sum / len(scored) if scored else 0.0,
            "truncated_count": truncated,
            "truncation_rate": truncated / n if n else 0.0,
            "loop_count": loops,
            "loop_rate": loops / n if n else 0.0,
            "alt_eos_151643_count": alt_eos_hits,
            "mean_tokens": statistics.mean(lengths) if lengths else 0.0,
            "median_tokens": statistics.median(lengths) if lengths else 0.0,
            "p90_tokens": percentile(lengths, 0.90),
            "mean_correct_tokens": (
                statistics.mean(correct_lengths) if correct_lengths else 0.0
            ),
            "non_truncated_count": len(non_trunc),
            "non_truncated_exact": non_trunc_exact,
            "non_truncated_exact_acc": (
                non_trunc_exact / len(non_trunc) if non_trunc else 0.0
            ),
        }

    return {
        "overall": _agg(records),
        "domains": {dom: _agg(items) for dom, items in sorted(by_domain.items())},
    }


def stable_prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
