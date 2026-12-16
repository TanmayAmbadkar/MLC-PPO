"""Step 1 on Modal: data prep, isolated verifier smoke test, and parallel baseline evals.

Runs:
  1. Reconstruct pinned GURU splits (1,448 train / 193 test) & verify split_ids.json.
  2. Pre-cache Qwen/Qwen3-4B (pinned revision) + POISE offline_eval parquets on Modal Volume.
  3. Smoke-test isolated gVisor GURU verifier across all 5 domains (block_network=True).
  4. In parallel on Modal A100s:
     - 4 sharded workers: greedy 16k-cap Qwen3-4B eval on 193 held-out GURU problems (+ Q4 stats).
     - 6 benchmark workers: official holi-lab/POISE eval on MATH-500, GPQA, Zebra, HiTab, IFEval, AIME '25 (x32).
  5. Log unified results + per-problem tables to W&B project `mlc-ppo-mcpo`.

Usage:
  modal run modal_exp/step1_verify.py
  modal run modal_exp/step1_verify.py --skip-poise
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if "/opt/repo" not in sys.path and Path("/opt/repo").is_dir():
    sys.path.insert(0, "/opt/repo")

from modal_exp.common import (
    GURU_DATASET,
    GURU_REV,
    POISE_EXTERNAL_BENCHMARKS,
    POISE_REPO_REV,
    POISE_REPO_URL,
    QWEN3_4B_MODEL,
    QWEN3_4B_REV,
    VOLUME_NAME,
    WANDB_PROJECT,
    detect_repetition_loop,
    summarize_guru_records,
)

app = modal.App("mlc-ppo-step1-verify")

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
wandb_secret = modal.Secret.from_name("wandb-secret")

# 1. CPU image for dataset preparation, model pre-caching, and W&B aggregation
prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets==4.3.0",
        "pyarrow>=19.0.0",
        "huggingface-hub>=0.29.0",
        "transformers==5.3.0",
        "wandb>=0.19.0",
        "pandas>=2.2.0",
    )
    .add_local_dir(str(REPO_ROOT / "guru_experiment"), remote_path="/opt/repo/guru_experiment", copy=True)
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo"})
)

# 2. Network-isolated gVisor verifier image (no volumes, no secrets, block_network=True)
verifier_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("util-linux")  # provides prlimit
    .pip_install(
        "numpy==2.3.5",
        "sympy>=1.13",
        "math-verify==0.9.0",
        "latex2sympy2-extended==1.11.0",
        "antlr4-python3-runtime==4.13.2",
        "pydantic>=2.0",
        "requests>=2.31",
        "pytest>=8.0",
    )
    .add_local_dir(str(REPO_ROOT / "guru_experiment"), remote_path="/opt/guru", copy=True)
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo"})
)

# 3. GPU vLLM 0.17.1 image matching Tanmay's GURU eval worker
vllm_eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.17.1",
        "huggingface-hub>=0.29.0",
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo"})
)

# 4. Official holi-lab/POISE eval image (pinned SHA, Python 3.12 + vLLM 0.11.0, exact upstream scorer)
poise_eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        f"git clone {POISE_REPO_URL} /opt/poise && git -C /opt/poise checkout {POISE_REPO_REV}",
        "pip install --no-cache-dir --upgrade pip setuptools wheel packaging",
        "pip install --no-cache-dir torch==2.8.0 vllm==0.11.0",
        (
            "pip install --no-cache-dir "
            "numpy==1.26.4 scikit-learn==1.9.0 joblib==1.5.3 "
            "transformers==4.57.1 tokenizers==0.22.1 "
            "tensordict==0.9.1 torchdata==0.11.0 hydra-core==1.3.4 "
            "'ray[default,cgraph]==2.56.1' accelerate codetiming dill psutil setproctitle openai peft "
            "datasets==3.6.0 pandas==2.2.3 pyarrow==19.0.1 requests tqdm huggingface-hub "
            "pylatexenc langdetect immutabledict nltk polars "
            "math-verify==0.9.0 latex2sympy2-extended==1.11.0 sympy"
        ),
        "pip install --no-cache-dir --no-deps -e /opt/poise",
        "python -c 'import nltk; nltk.download(\"punkt_tab\", download_dir=\"/usr/local/share/nltk_data\"); nltk.download(\"punkt\", download_dir=\"/usr/local/share/nltk_data\")'",
        (
            "PYTHONPATH=/opt/poise/src:/opt/poise/vendor python -c '"
            "import torch, vllm, pyarrow, pandas, datasets, tensordict, ray; "
            "from poise.evaluation import response_metric; "
            "from verl.utils.reward_score import default_compute_score, ifeval, zebra_puzzle, tablereason, supergpqa; "
            "s = response_metric(default_compute_score(\"math__math_500\", \"\\\\boxed{42}\", \"42\")); "
            "assert s == 1.0, s; "
            "print(\"POISE image verified: torch=\", torch.__version__, \"vllm=\", vllm.__version__, \"pyarrow=\", pyarrow.__version__)'"
        ),
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo", "NLTK_DATA": "/usr/local/share/nltk_data"})
)


@app.function(
    image=prep_image,
    cpu=4,
    memory=16384,
    timeout=60 * 30,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def prepare_guru_and_cache(download_poise_eval: bool = True) -> dict[str, Any]:
    """Rebuild exact GURU splits (verifying split_ids.json) and cache Qwen3-4B + POISE parquets."""
    from huggingface_hub import hf_hub_download, snapshot_download

    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

    work_dir = Path("/vol/work")
    work_dir.mkdir(parents=True, exist_ok=True)
    # Symlink repo's guru_experiment so prepare.py & select_splits.py run unmodified in /vol/work
    link = work_dir / "guru_experiment"
    if link.is_symlink() or link.exists():
        if link.is_symlink():
            link.unlink()
    if not link.exists():
        link.symlink_to("/opt/repo/guru_experiment")

    train_out = work_dir / "runs/guru_4b/train_noscience.jsonl"
    test_out = work_dir / "runs/guru_1p5b/prepared/test_4k.jsonl"
    val_out = work_dir / "runs/guru_1p5b/prepared/validation_4k.jsonl"

    if not (train_out.is_file() and test_out.is_file() and val_out.is_file()):
        print("[prep] Running guru_experiment/prepare.py ...", flush=True)
        subprocess.run([sys.executable, "/opt/repo/guru_experiment/prepare.py"], cwd=work_dir, check=True)
        print("[prep] Running guru_experiment/select_splits.py ...", flush=True)
        subprocess.run([sys.executable, "/opt/repo/guru_experiment/select_splits.py"], cwd=work_dir, check=True)
    else:
        print("[prep] Reusing existing verified GURU splits on /vol/work", flush=True)

    train_rows = [json.loads(x) for x in train_out.open()]
    test_all = [json.loads(x) for x in test_out.open()]
    test_noscience = [r for r in test_all if r["domain"] != "science"]
    val_rows = [json.loads(x) for x in val_out.open()]

    # Verify exact expected counts & record split ID hashes
    import hashlib

    assert len(train_rows) == 1448, f"Expected 1448 train rows, got {len(train_rows)}"
    assert len(test_noscience) == 193, f"Expected 193 non-science test rows, got {len(test_noscience)}"
    train_ids_sha = hashlib.sha256("\n".join(sorted(r["id"] for r in train_rows)).encode()).hexdigest()[:16]
    test_ids_sha = hashlib.sha256("\n".join(sorted(r["id"] for r in test_noscience)).encode()).hexdigest()[:16]

    # Cache Qwen3-4B pinned revision weights locally on volume
    print(f"[prep] Caching {QWEN3_4B_MODEL}@{QWEN3_4B_REV} ...", flush=True)
    model_local_dir = snapshot_download(
        QWEN3_4B_MODEL,
        revision=QWEN3_4B_REV,
        local_dir=f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}",
    )

    poise_files: dict[str, str] = {}
    if download_poise_eval:
        poise_dir = Path("/vol/poise_eval_data/offline_eval")
        poise_dir.mkdir(parents=True, exist_ok=True)
        for fname, _ in POISE_EXTERNAL_BENCHMARKS:
            if fname == "math__aime_2025_30.parquet":
                continue  # POISE's ensure_aime_file downloads/builds this directly
            target = poise_dir / fname
            if not target.is_file():
                downloaded = hf_hub_download(
                    GURU_DATASET,
                    filename=f"offline_eval/{fname}",
                    repo_type="dataset",
                    revision=GURU_REV,
                )
                target.write_bytes(Path(downloaded).read_bytes())
            poise_files[fname] = str(target)

    vol.commit()
    summary = {
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_all_count": len(test_all),
        "test_noscience_count": len(test_noscience),
        "train_ids_sha256": train_ids_sha,
        "test_ids_sha256": test_ids_sha,
        "model_local_dir": model_local_dir,
        "poise_files": poise_files,
    }
    print("[prep] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=poise_eval_image,
    cpu=2,
    memory=8192,
    timeout=60 * 15,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def prepare_poise_aime() -> str:
    """Build POISE's canonical AIME 2025 parquet once on CPU before GPU workers launch."""
    vol.reload()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    sys.path.insert(0, "/opt/poise/src")
    sys.path.insert(0, "/opt/poise/vendor")
    from poise.evaluation import ensure_aime_file

    aime_path = Path("/vol/poise_eval_data/offline_eval/math__aime_2025_30.parquet")
    aime_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_aime_file(aime_path)
    assert aime_path.is_file(), f"Failed to create {aime_path}"
    vol.commit()
    print(f"[prep-aime] Ready: {aime_path}", flush=True)
    return str(aime_path)


@app.function(
    image=verifier_image,
    cpu=2,
    memory=4096,
    timeout=300,
    block_network=True,
)
def score_guru_chunk(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score a batch of GURU completions inside a network-blocked gVisor sandbox."""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": "/opt/guru/vendor",
        "CODER1_EXEC": "unsafe_local",
        "CONDA_BIN_PATH": "/usr/local/bin",
    }
    results: list[dict[str, Any]] = []
    for item in items:
        req = {
            "data_source": item["data_source"],
            "solution": item["completion"],
            "ground_truth": item["ground_truth"],
            "extra_info": item.get("extra_info") or {},
        }
        cmd = [
            "prlimit",
            "--as=12884901888",
            "--cpu=40",
            "--fsize=67108864",
            "--nofile=256",
            "--core=0",
            "--",
            "/usr/local/bin/python3",
            "/opt/guru/verifier_worker.py",
        ]
        reward = None
        error = None
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(req),
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
                env=env,
            )
            if proc.returncode != 0:
                error = f"rc={proc.returncode}: {proc.stderr[-500:]}"
            else:
                lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
                reward = float(json.loads(lines[-1])["score"])
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"

        results.append(
            {
                "index": item["index"],
                "id": item["id"],
                "domain": item["domain"],
                "data_source": item["data_source"],
                "reward": reward,
                "error": error,
            }
        )
    return results


@app.function(
    image=prep_image,
    cpu=2,
    memory=4096,
    timeout=300,
    volumes={"/vol": vol},
)
def smoke_test_verifier() -> dict[str, Any]:
    """Verify the isolated gVisor scorer works cleanly across all 5 GURU domains."""
    vol.reload()
    test_rows = [
        json.loads(x)
        for x in Path("/vol/work/runs/guru_1p5b/prepared/test_4k.jsonl").open()
        if json.loads(x)["domain"] != "science"
    ]
    by_domain: dict[str, dict[str, Any]] = {}
    for row in test_rows:
        if row["domain"] not in by_domain:
            by_domain[row["domain"]] = row

    probe_items: list[dict[str, Any]] = []
    # Check 1 known-wrong completion per domain + 1 synthetic known-correct math & code item
    for idx, (dom, row) in enumerate(sorted(by_domain.items())):
        probe_items.append(
            {
                "index": idx,
                "id": row["id"],
                "domain": dom,
                "data_source": row["data_source"],
                "ground_truth": row["ground_truth"],
                "extra_info": row.get("extra_info") or {},
                "completion": "</think>\nI do not know the answer.",
            }
        )

    # Synthetic known-correct math & code checks
    probe_items.append(
        {
            "index": 100,
            "id": "synthetic_math_ok",
            "domain": "math",
            "data_source": "math__combined",
            "ground_truth": "42",
            "extra_info": {},
            "completion": "<think>6 * 7 = 42.</think>\nThe answer is \\boxed{42}.",
        }
    )
    probe_items.append(
        {
            "index": 101,
            "id": "synthetic_code_ok",
            "domain": "code",
            "data_source": "codegen__leetcode2k",
            "ground_truth": json.dumps({"inputs": ["2 3\n"], "outputs": ["5\n"]}),
            "extra_info": {},
            "completion": "</think>\n```python\na, b = map(int, input().split())\nprint(a + b)\n```",
        }
    )

    scored = score_guru_chunk.remote(probe_items)
    errors = [r for r in scored if r["error"] is not None]
    assert not errors, f"Verifier smoke test errors: {errors}"
    math_ok = next(r for r in scored if r["id"] == "synthetic_math_ok")
    code_ok = next(r for r in scored if r["id"] == "synthetic_code_ok")
    assert math_ok["reward"] == 1.0, f"Synthetic math check failed: {math_ok}"
    assert code_ok["reward"] == 1.0, f"Synthetic code check failed: {code_ok}"
    print("[smoke] All 5 domains + synthetic math & code passed cleanly!", flush=True)
    return {"checked": len(scored), "results": scored}


@app.function(
    image=vllm_eval_image,
    gpu="A100-40GB",
    cpu=4,
    memory=24576,
    timeout=60 * 90,
    volumes={"/vol": vol},
)
def eval_guru_shard(
    shard_idx: int,
    num_shards: int,
    method: str = "base",
    adapter_rel_path: str | None = None,
    max_tokens: int = 16384,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run greedy (or sampled) vLLM evaluation on 1 shard of the 193 held-out GURU problems."""
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    vol.reload()
    # Keep HF/vLLM caches container-local to avoid multi-container lock contention on /vol.
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    model_dir = f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}"
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    all_rows = [
        json.loads(x)
        for x in Path("/vol/work/runs/guru_1p5b/prepared/test_4k.jsonl").open()
        if json.loads(x)["domain"] != "science"
    ]
    # Compute global max prompt length across ALL 193 rows so max_model_len matches eval_4b.py identically.
    all_prompt_ids = [
        tok(
            tok.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            ),
            add_special_tokens=False,
        ).input_ids
        for row in all_rows
    ]
    global_max_prompt = max(len(ids) for ids in all_prompt_ids)

    # Strided sharding balances domains and lengths evenly across shards
    items = [
        {"index": i, "row": all_rows[i], "ids": all_prompt_ids[i]}
        for i in range(len(all_rows))
        if i % num_shards == shard_idx
    ]

    t0 = time.monotonic()
    print(
        f"[guru shard {shard_idx}/{num_shards}] vllm={vllm.__version__} items={len(items)} "
        f"global_max_prompt={global_max_prompt} eos={tok.eos_token_id}",
        flush=True,
    )
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        enable_lora=bool(adapter_rel_path),
        max_lora_rank=32,
        max_model_len=global_max_prompt + max_tokens,
        max_num_seqs=8,
        gpu_memory_utilization=0.85,
        skip_tokenizer_init=True,
        enable_prefix_caching=False,
    )
    if temperature == 0.0:
        params = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            ignore_eos=True,
            stop_token_ids=[tok.eos_token_id],
            include_stop_str_in_output=True,
            detokenize=False,
        )
    else:
        params = SamplingParams(
            temperature=temperature,
            top_p=0.95,
            max_tokens=max_tokens,
            ignore_eos=True,
            stop_token_ids=[tok.eos_token_id],
            include_stop_str_in_output=True,
            detokenize=False,
        )

    adapter_full = f"/vol/{adapter_rel_path}" if adapter_rel_path else None
    lora_req = LoRARequest("eval", 1, adapter_full) if adapter_full else None

    out_dir = Path(f"/vol/evals/guru_193/{method}/shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_file = out_dir / f"shard_{shard_idx}.jsonl"
    tmp_file = out_dir / f".shard_{shard_idx}.jsonl.tmp"

    records: list[dict[str, Any]] = []
    with tmp_file.open("w", encoding="utf-8") as f:
        for i in range(0, len(items), 8):
            batch = items[i : i + 8]
            outputs = llm.generate(
                [{"prompt_token_ids": x["ids"]} for x in batch],
                params,
                lora_request=lora_req,
                use_tqdm=False,
            )
            for x, got in zip(batch, outputs):
                o = got.outputs[0]
                assert o.finish_reason in {"stop", "length"}, f"Unexpected finish_reason: {o.finish_reason}"
                tok_ids = list(o.token_ids)
                completion = tok.decode(tok_ids, skip_special_tokens=True)
                rec = {
                    "index": x["index"],
                    "id": x["row"]["id"],
                    "domain": x["row"]["domain"],
                    "data_source": x["row"]["data_source"],
                    "ground_truth": x["row"]["ground_truth"],
                    "extra_info": x["row"].get("extra_info") or {},
                    "prompt_tokens": len(x["ids"]),
                    "completion_tokens": len(tok_ids),
                    "finish_reason": o.finish_reason,
                    "has_alt_eos_151643": 151643 in tok_ids,
                    "is_loop": detect_repetition_loop(tok_ids, finish_reason=o.finish_reason),
                    "completion": completion,
                }
                records.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"[guru shard {shard_idx}/{num_shards}] {min(i + 8, len(items))}/{len(items)} done "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    os.replace(tmp_file, shard_file)
    vol.commit()
    return {
        "shard_idx": shard_idx,
        "count": len(records),
        "elapsed_s": time.monotonic() - t0,
        "shard_file": str(shard_file),
        "vllm_version": vllm.__version__,
    }


@app.function(
    image=poise_eval_image,
    gpu="H200",
    cpu=4,
    memory=32768,
    timeout=60 * 180,
    volumes={"/vol": vol},
)
def eval_poise_benchmark(
    benchmark_file: str,
    n_samples: int = 1,
    method: str = "base",
    adapter_rel_path: str | None = None,
) -> dict[str, Any]:
    """Run official holi-lab/POISE eval on one external benchmark (T=0.6, top-p=0.95, 8k cap)."""
    import shutil
    import vllm

    vol.reload()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYTHONPATH"] = "/opt/poise/src:/opt/poise/vendor"

    model_dir = f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}"
    if adapter_rel_path:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        merged_dir = Path(f"/tmp/merged_{method}")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        adapter_full = f"/vol/{adapter_rel_path}"
        print(f"[poise-eval] Merging LoRA {adapter_full} into {merged_dir}...", flush=True)
        base_m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        merged = PeftModel.from_pretrained(base_m, adapter_full).merge_and_unload()
        merged.save_pretrained(merged_dir)
        AutoTokenizer.from_pretrained(model_dir).save_pretrained(merged_dir)
        del merged, base_m
        model_dir = str(merged_dir)

    stem = Path(benchmark_file).stem
    out_dir = Path(f"/vol/evals/poise_external/{method}/{stem}")
    # If an earlier attempt was interrupted before saving responses, clear stale run.json so new settings apply cleanly
    if out_dir.exists() and not (out_dir / benchmark_file).is_file():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    data_file = f"/vol/poise_eval_data/offline_eval/{benchmark_file}"
    assert Path(data_file).is_file(), f"Missing prepared POISE eval parquet: {data_file}"

    cmd = [
        sys.executable,
        "-m",
        "poise.eval",
        "--model",
        model_dir,
        "--data-files",
        data_file,
        "--n",
        str(n_samples),
        "--temperature",
        "0.6",
        "--top-p",
        "0.95",
        "--max-tokens",
        "8192",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.85",
        "--seed",
        "1234",
        "--score-workers",
        "4",
        "--output-dir",
        str(out_dir),
    ]
    print(f"[poise-eval {stem}] vllm={vllm.__version__} Running: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    finally:
        vol.commit()

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    return {
        "benchmark": stem,
        "n_samples": n_samples,
        "elapsed_s": time.monotonic() - t0,
        "vllm_version": vllm.__version__,
        "summary": summary,
        "output_dir": str(out_dir),
    }


@app.function(
    image=poise_eval_image,
    cpu=4,
    memory=16384,
    timeout=60 * 30,
    volumes={"/vol": vol},
)
def score_cached_poise_benchmark(
    benchmark_file: str,
    n_samples: int = 1,
    method: str = "base",
) -> dict[str, Any]:
    """Score an already-generated POISE external parquet on CPU (zero GPU cost)."""
    vol.reload()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYTHONPATH"] = "/opt/poise/src:/opt/poise/vendor"

    model_dir = f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}"
    stem = Path(benchmark_file).stem
    out_dir = Path(f"/vol/evals/poise_external/{method}/{stem}")
    cached_parquet = out_dir / benchmark_file
    assert cached_parquet.is_file(), f"Missing cached generated parquet: {cached_parquet}"

    t0 = time.monotonic()
    data_file = f"/vol/poise_eval_data/offline_eval/{benchmark_file}"
    cmd = [
        sys.executable,
        "-m",
        "poise.eval",
        "--model",
        model_dir,
        "--data-files",
        data_file,
        "--n",
        str(n_samples),
        "--temperature",
        "0.6",
        "--top-p",
        "0.95",
        "--max-tokens",
        "8192",
        "--max-num-seqs",
        "32",
        "--gpu-memory-utilization",
        "0.85",
        "--seed",
        "1234",
        "--score-workers",
        "4",
        "--output-dir",
        str(out_dir),
    ]
    print(f"[poise-score-cpu {stem}] Resuming scoring from cached parquet: {cached_parquet}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    finally:
        vol.commit()

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    return {
        "benchmark": stem,
        "n_samples": n_samples,
        "elapsed_s": time.monotonic() - t0,
        "vllm_version": "0.11.0-cached-cpu",
        "summary": summary,
        "output_dir": str(out_dir),
    }


@app.function(
    image=prep_image,
    cpu=2,
    memory=4096,
    timeout=60 * 5,
    volumes={"/vol": vol},
)
def inspect_eval_cache(method: str = "base", num_guru_shards: int = 4) -> dict[str, Any]:
    """Check which GURU shards and POISE benchmarks are already generated or scored on /vol."""
    vol.reload()
    test_path = Path("/vol/work/runs/guru_1p5b/prepared/test_4k.jsonl")
    all_rows = [r for r in (json.loads(x) for x in test_path.open()) if r["domain"] != "science"]

    cached_guru: dict[int, dict[str, Any]] = {}
    for s in range(num_guru_shards):
        expected = sum(1 for i in range(len(all_rows)) if i % num_guru_shards == s)
        shard_file = Path(f"/vol/evals/guru_193/{method}/shards/shard_{s}.jsonl")
        if shard_file.is_file():
            n_lines = sum(1 for line in shard_file.open() if line.strip())
            if n_lines == expected:
                cached_guru[s] = {
                    "shard_idx": s,
                    "count": n_lines,
                    "elapsed_s": 0.0,
                    "shard_file": str(shard_file),
                    "vllm_version": "0.17.1-cached",
                }

    poise_state: dict[str, dict[str, Any]] = {}
    for fname, n_samples in POISE_EXTERNAL_BENCHMARKS:
        stem = Path(fname).stem
        out_dir = Path(f"/vol/evals/poise_external/{method}/{stem}")
        summary_path = out_dir / "summary.json"
        parquet_path = out_dir / fname
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            if summary.get("error_count", 1) == 0:
                poise_state[fname] = {
                    "state": "scored",
                    "result": {
                        "benchmark": stem,
                        "n_samples": n_samples,
                        "elapsed_s": 0.0,
                        "vllm_version": "0.11.0-cached",
                        "summary": summary,
                        "output_dir": str(out_dir),
                    },
                }
                continue
        if parquet_path.is_file() and parquet_path.stat().st_size > 1024:
            poise_state[fname] = {"state": "generated_unscored"}
        else:
            poise_state[fname] = {"state": "missing"}

    return {"cached_guru": cached_guru, "poise_state": poise_state}


@app.function(
    image=prep_image,
    cpu=4,
    memory=8192,
    timeout=60 * 20,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def score_aggregate_and_log(
    method: str,
    shard_results: list[dict[str, Any]],
    poise_results: list[dict[str, Any]] | None = None,
    prep_meta: dict[str, Any] | None = None,
    step: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Score all 193 GURU completions in parallel isolated sandboxes and log everything to W&B."""
    import wandb

    vol.reload()
    shard_indices = sorted(sr["shard_idx"] for sr in shard_results)
    assert shard_indices == list(range(len(shard_results))), f"Missing shard indices: {shard_indices}"
    raw_records: list[dict[str, Any]] = []
    for sr in sorted(shard_results, key=lambda x: x["shard_idx"]):
        for line in Path(sr["shard_file"]).open():
            if line.strip():
                raw_records.append(json.loads(line))
    raw_records.sort(key=lambda r: r["index"])
    assert len(raw_records) == 193, f"Expected 193 GURU records, got {len(raw_records)}"
    assert len({r["id"] for r in raw_records}) == 193, "Duplicate problem IDs across GURU shards!"

    # Fan out scoring across ~16 parallel network-blocked gVisor containers
    chunk_size = 12
    chunks = [raw_records[i : i + chunk_size] for i in range(0, len(raw_records), chunk_size)]
    scored_by_idx: dict[int, dict[str, Any]] = {}
    for chunk_out in score_guru_chunk.map(chunks):
        for s in chunk_out:
            scored_by_idx[s["index"]] = s

    final_records: list[dict[str, Any]] = []
    for r in raw_records:
        s = scored_by_idx[r["index"]]
        final_records.append(
            {
                "index": r["index"],
                "id": r["id"],
                "domain": r["domain"],
                "data_source": r["data_source"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "finish_reason": r["finish_reason"],
                "has_alt_eos_151643": r.get("has_alt_eos_151643", False),
                "is_loop": r["is_loop"],
                "reward": s["reward"],
                "error": s["error"],
                "completion": r["completion"],
            }
        )

    guru_summary = summarize_guru_records(final_records)
    out_dir = Path(f"/vol/evals/guru_193/{method}/step-{step}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(guru_summary, indent=2))
    vol.commit()

    # Log everything into the single W&B project
    run = wandb.init(
        project=WANDB_PROJECT,
        name=f"step1-eval-{method}-step{step}",
        group=method,
        job_type="step1-baseline-eval",
        tags=[method, f"seed-{seed}", "qwen3-4b", "step1-verify"],
        config={
            "method": method,
            "model": QWEN3_4B_MODEL,
            "revision": QWEN3_4B_REV,
            "dataset": GURU_DATASET,
            "dataset_revision": GURU_REV,
            "poise_repo_rev": POISE_REPO_REV,
            "train_ids_sha256": (prep_meta or {}).get("train_ids_sha256"),
            "test_ids_sha256": (prep_meta or {}).get("test_ids_sha256"),
            "step": step,
            "seed": seed,
            "guru_decode": "greedy_16k",
            "poise_decode": "sampled_t0.6_p0.95_8k",
        },
    )

    ov = guru_summary["overall"]
    metrics: dict[str, Any] = {
        "guru/exact_success": ov["exact_success"],
        "guru/exact_acc": ov["exact_acc"],
        "guru/mean_reward": ov["mean_reward"],
        "guru/errors": ov["errors"],
        "guru/truncation_rate": ov["truncation_rate"],
        "guru/loop_rate": ov["loop_rate"],
        "guru/alt_eos_151643_count": ov["alt_eos_151643_count"],
        "guru/mean_tokens": ov["mean_tokens"],
        "guru/median_tokens": ov["median_tokens"],
        "guru/p90_tokens": ov["p90_tokens"],
        "guru/mean_correct_tokens": ov["mean_correct_tokens"],
        "guru/non_truncated_count": ov["non_truncated_count"],
        "guru/non_truncated_exact_acc": ov["non_truncated_exact_acc"],
        "compute/guru_eval_gpu_seconds": sum(sr["elapsed_s"] for sr in shard_results),
    }
    for dom, d in guru_summary["domains"].items():
        metrics[f"guru_domain/{dom}_exact_acc"] = d["exact_acc"]
        metrics[f"guru_domain/{dom}_mean_reward"] = d["mean_reward"]
        metrics[f"guru_domain/{dom}_truncation_rate"] = d["truncation_rate"]
        metrics[f"guru_domain/{dom}_loop_rate"] = d["loop_rate"]
        metrics[f"guru_domain/{dom}_mean_tokens"] = d["mean_tokens"]

    # Attach POISE external benchmark summaries if run
    poise_table_rows = []
    if poise_results:
        metrics["compute/poise_eval_gpu_seconds"] = sum(pr["elapsed_s"] for pr in poise_results)
        for pr in poise_results:
            bname = pr["benchmark"]
            summ = pr.get("summary") or {}
            # Extract score robustly from POISE summary.json schema
            benches = summ.get("benchmarks") or summ.get("results") or []
            score_val = None
            mean_toks = None
            trunc_val = None
            if isinstance(benches, list) and benches:
                entry = benches[0]
                score_val = entry.get("score") or entry.get("mean_score") or entry.get("accuracy")
                mean_toks = entry.get("mean_response_tokens") or entry.get("mean_tokens")
                trunc_val = entry.get("clipped_rate") or entry.get("truncation_rate")
            elif isinstance(benches, dict) and benches:
                entry = next(iter(benches.values()))
                if isinstance(entry, dict):
                    score_val = entry.get("score") or entry.get("mean_score") or entry.get("accuracy")
                    mean_toks = entry.get("mean_response_tokens") or entry.get("mean_tokens")
                    trunc_val = entry.get("clipped_rate") or entry.get("truncation_rate")
            if score_val is not None:
                metrics[f"poise_ext/{bname}_score"] = float(score_val)
            if mean_toks is not None:
                metrics[f"poise_ext/{bname}_mean_tokens"] = float(mean_toks)
            if trunc_val is not None:
                metrics[f"poise_ext/{bname}_truncation_rate"] = float(trunc_val)
            poise_table_rows.append([bname, pr["n_samples"], score_val, mean_toks, trunc_val, pr["elapsed_s"]])

    wandb.log(metrics)

    # Log compact per-problem GURU table (no giant raw text columns to keep W&B fast)
    guru_tbl = wandb.Table(
        columns=[
            "index",
            "id",
            "domain",
            "data_source",
            "reward",
            "finish_reason",
            "is_loop",
            "completion_tokens",
            "error",
        ],
        data=[
            [
                r["index"],
                r["id"],
                r["domain"],
                r["data_source"],
                r["reward"],
                r["finish_reason"],
                r["is_loop"],
                r["completion_tokens"],
                r["error"] or "",
            ]
            for r in final_records
        ],
    )
    wandb.log({"guru/per_problem_eval": guru_tbl})
    if poise_table_rows:
        poise_tbl = wandb.Table(
            columns=["benchmark", "n_samples", "score", "mean_tokens", "truncation_rate", "gpu_seconds"],
            data=poise_table_rows,
        )
        wandb.log({"poise_ext/summary_table": poise_tbl})

    run_url = run.url
    run.finish()
    return {
        "wandb_url": run_url,
        "guru_summary": guru_summary,
        "poise_results": poise_results or [],
    }


@app.function(
    image=prep_image,
    cpu=2,
    memory=4096,
    timeout=60 * 60 * 6,
    volumes={"/vol": vol},
)
def run_eval_suite_remote(
    eval_specs: str,
    num_guru_shards: int = 4,
    skip_poise: bool = False,
    guru_gpu: str = "H200",
    temperature: float = 0.0,
    step: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Remote cloud orchestrator: fans out GURU-193 + POISE evals cleanly inside Modal (survives laptop sleep)."""
    t_start = time.monotonic()
    targets: list[tuple[str, str | None]] = []
    for entry in eval_specs.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "=" in entry:
            m_name, a_path = entry.split("=", 1)
            targets.append((m_name.strip(), a_path.strip() or None))
        else:
            targets.append((entry, None))

    guru_fn = eval_guru_shard.with_options(gpu=guru_gpu)
    all_guru_handles: dict[str, dict[int, Any]] = {}
    all_cached_guru: dict[str, dict[int, dict[str, Any]]] = {}
    all_poise_handles: dict[str, dict[str, Any]] = {}
    all_poise_results: dict[str, dict[str, dict[str, Any]]] = {}

    for m_name, a_path in targets:
        cache = inspect_eval_cache.remote(method=m_name, num_guru_shards=num_guru_shards)
        cached_guru = cache["cached_guru"]
        poise_state = cache["poise_state"]
        all_cached_guru[m_name] = cached_guru
        missing_guru = [i for i in range(num_guru_shards) if i not in cached_guru]
        print(
            f"=== [{m_name}] GURU cached={len(cached_guru)}/{num_guru_shards}, launching {len(missing_guru)} {guru_gpu} shards (T={temperature}) ===",
            flush=True,
        )
        all_guru_handles[m_name] = {
            i: guru_fn.spawn(
                shard_idx=i,
                num_shards=num_guru_shards,
                method=m_name,
                adapter_rel_path=a_path,
                temperature=temperature,
            )
            for i in missing_guru
        }

        poise_res_map: dict[str, dict[str, Any]] = {}
        poise_h_map: dict[str, Any] = {}
        if not skip_poise:
            for fname, n in POISE_EXTERNAL_BENCHMARKS:
                st = poise_state[fname]
                if st["state"] == "scored":
                    poise_res_map[fname] = st["result"]
                elif st["state"] == "generated_unscored":
                    poise_h_map[fname] = score_cached_poise_benchmark.spawn(
                        benchmark_file=fname, n_samples=n, method=m_name
                    )
                else:
                    poise_h_map[fname] = eval_poise_benchmark.spawn(
                        benchmark_file=fname, n_samples=n, method=m_name, adapter_rel_path=a_path
                    )
        all_poise_results[m_name] = poise_res_map
        all_poise_handles[m_name] = poise_h_map

    out_summary: dict[str, Any] = {}
    for m_name, _ in targets:
        for i, h in all_guru_handles[m_name].items():
            all_cached_guru[m_name][i] = h.get()
        shard_results = [all_cached_guru[m_name][i] for i in range(num_guru_shards)]

        for fname, h in all_poise_handles[m_name].items():
            all_poise_results[m_name][fname] = h.get()
        poise_results = (
            [all_poise_results[m_name][fname] for fname, _ in POISE_EXTERNAL_BENCHMARKS] if not skip_poise else []
        )

        final = score_aggregate_and_log.remote(
            method=m_name,
            shard_results=shard_results,
            poise_results=poise_results,
            prep_meta=None,
            step=step,
            seed=seed,
        )
        ov = final["guru_summary"]["overall"]
        poise_compact = {
            pr["benchmark"]: {
                "score": round(100.0 * pr["summary"].get("macro_score", 0.0), 2),
                "clip_rate": round(100.0 * pr["summary"].get("clip_rate", 0.0), 1),
                "errors": pr["summary"].get("error_count", -1),
            }
            for pr in poise_results
        }
        out_summary[m_name] = {
            "wandb_url": final["wandb_url"],
            "guru_overall": ov,
            "guru_domains": final["guru_summary"]["domains"],
            "poise_external": poise_compact,
        }
        print(
            f"\n=== FINISHED EVAL [{m_name}] ({time.monotonic() - t_start:.0f}s) ===\n"
            f"  GURU-193: {ov['exact_success']}/{ov['scored']} ({100*ov['exact_acc']:.1f}% exact, "
            f"{100*ov['mean_reward']:.1f}% rew, len={ov['mean_tokens']:.0f}, trunc={100*ov['truncation_rate']:.1f}%, "
            f"loops={100*ov['loop_rate']:.1f}%, non_trunc_acc={100*ov['non_truncated_exact_acc']:.1f}%)\n"
            f"  POISE:    {json.dumps(poise_compact)}\n"
            f"  W&B:      {final['wandb_url']}",
            flush=True,
        )

    # Save combined JSON summary to /vol for easy retrieval even if local client disconnects
    vol.reload()
    summary_file = Path(f"/vol/evals/suite_summary_{int(time.time())}.json")
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(out_summary, indent=2))
    vol.commit()
    print(f"\nSaved combined eval summary to {summary_file}", flush=True)
    return out_summary


@app.local_entrypoint()
def main(
    num_guru_shards: int = 4,
    skip_poise: bool = False,
    eval_specs: str = "",
    guru_gpu: str = "H200",
    temperature: float = 0.0,
    step: int = 0,
    seed: int = 42,
    remote_orchestrator: bool = True,
) -> None:
    """Run Step 1 verification (default) or evaluate one/more LoRA checkpoints in parallel.

    Pass `--eval-specs "name1=runs/.../final,name2=runs/.../final"` to evaluate trained checkpoints.
    """
    t_start = time.monotonic()
    if eval_specs.strip():
        if remote_orchestrator:
            summary = run_eval_suite_remote.remote(
                eval_specs=eval_specs,
                num_guru_shards=num_guru_shards,
                skip_poise=skip_poise,
                guru_gpu=guru_gpu,
                temperature=temperature,
                step=step,
                seed=seed,
            )
            print("\n================ COMBINED EVAL SUITE SUMMARY ================", flush=True)
            print(json.dumps(summary, indent=2), flush=True)
            return
        targets: list[tuple[str, str | None]] = []
        for entry in eval_specs.split(","):
            entry = entry.strip()
            if not entry:
                continue
            if "=" in entry:
                m_name, a_path = entry.split("=", 1)
                targets.append((m_name.strip(), a_path.strip() or None))
            else:
                targets.append((entry, None))
        prep = None
    else:
        targets = [("base", None)]
        print("=== [1/4] Preparing GURU splits + caching Qwen3-4B & POISE parquets ===", flush=True)
        prep = prepare_guru_and_cache.remote(download_poise_eval=not skip_poise)
        print(
            f"Prepared: train={prep['train_count']} (sha={prep['train_ids_sha256']}), "
            f"test_noscience={prep['test_noscience_count']} (sha={prep['test_ids_sha256']})",
            flush=True,
        )
        print("=== [2/4] Smoke-testing isolated gVisor GURU verifier (+ POISE AIME prep in parallel) ===", flush=True)
        smoke_handle = smoke_test_verifier.spawn()
        aime_handle = prepare_poise_aime.spawn() if not skip_poise else None
        smoke_handle.get()
        if aime_handle is not None:
            aime_handle.get()

    guru_fn = eval_guru_shard.with_options(gpu=guru_gpu)
    all_guru_handles: dict[str, dict[int, Any]] = {}
    all_cached_guru: dict[str, dict[int, dict[str, Any]]] = {}
    all_poise_handles: dict[str, dict[str, Any]] = {}
    all_poise_results: dict[str, dict[str, dict[str, Any]]] = {}

    # Spawn ALL missing GURU shards + POISE benchmarks across ALL target checkpoints in parallel!
    for m_name, a_path in targets:
        cache = inspect_eval_cache.remote(method=m_name, num_guru_shards=num_guru_shards)
        cached_guru = cache["cached_guru"]
        poise_state = cache["poise_state"]
        all_cached_guru[m_name] = cached_guru
        missing_guru = [i for i in range(num_guru_shards) if i not in cached_guru]
        print(
            f"=== [{m_name}] GURU cached={len(cached_guru)}/{num_guru_shards}, launching {len(missing_guru)} {guru_gpu} shards (T={temperature}) ===",
            flush=True,
        )
        all_guru_handles[m_name] = {
            i: guru_fn.spawn(
                shard_idx=i,
                num_shards=num_guru_shards,
                method=m_name,
                adapter_rel_path=a_path,
                temperature=temperature,
            )
            for i in missing_guru
        }

        poise_res_map: dict[str, dict[str, Any]] = {}
        poise_h_map: dict[str, Any] = {}
        if not skip_poise:
            for fname, n in POISE_EXTERNAL_BENCHMARKS:
                st = poise_state[fname]
                if st["state"] == "scored":
                    print(f"  [{m_name} POISE cache] {fname}: already scored", flush=True)
                    poise_res_map[fname] = st["result"]
                elif st["state"] == "generated_unscored":
                    print(f"  [{m_name} POISE cpu]   {fname}: scoring cached parquet", flush=True)
                    poise_h_map[fname] = score_cached_poise_benchmark.spawn(
                        benchmark_file=fname, n_samples=n, method=m_name
                    )
                else:
                    print(f"  [{m_name} POISE H200]  {fname} (n={n}): launching", flush=True)
                    poise_h_map[fname] = eval_poise_benchmark.spawn(
                        benchmark_file=fname, n_samples=n, method=m_name, adapter_rel_path=a_path
                    )
        all_poise_results[m_name] = poise_res_map
        all_poise_handles[m_name] = poise_h_map

    # Gather & score each checkpoint as its shards finish
    for m_name, _ in targets:
        for i, h in all_guru_handles[m_name].items():
            all_cached_guru[m_name][i] = h.get()
        shard_results = [all_cached_guru[m_name][i] for i in range(num_guru_shards)]

        for fname, h in all_poise_handles[m_name].items():
            all_poise_results[m_name][fname] = h.get()
        poise_results = (
            [all_poise_results[m_name][fname] for fname, _ in POISE_EXTERNAL_BENCHMARKS] if not skip_poise else []
        )

        print(f"=== Scoring 193 GURU completions & logging to W&B for [{m_name}] ===", flush=True)
        final = score_aggregate_and_log.remote(
            method=m_name,
            shard_results=shard_results,
            poise_results=poise_results,
            prep_meta=prep,
            step=step,
            seed=seed,
        )
        ov = final["guru_summary"]["overall"]
        print(f"\n================ EVAL SUMMARY: {m_name} ================", flush=True)
        print(f"Wall time: {time.monotonic() - t_start:.1f}s | W&B: {final['wandb_url']}", flush=True)
        print(
            f"GURU-193:  {ov['exact_success']}/{ov['scored']} ({100 * ov['exact_acc']:.1f}% exact, "
            f"{100 * ov['mean_reward']:.1f}% mean reward, errors={ov['errors']})",
            flush=True,
        )
        print(
            f"Q4 Stats:  mean_toks={ov['mean_tokens']:.0f} (median={ov['median_tokens']:.0f}, p90={ov['p90_tokens']:.0f}), "
            f"trunc={100 * ov['truncation_rate']:.1f}%, loops={100 * ov['loop_rate']:.1f}%, "
            f"non_trunc_acc={100 * ov['non_truncated_exact_acc']:.1f}%",
            flush=True,
        )
        print("Per-domain:", json.dumps(final["guru_summary"]["domains"], indent=2), flush=True)
        if poise_results:
            print("POISE external:", flush=True)
            for pr in poise_results:
                s = pr["summary"]
                print(
                    f"  {pr['benchmark']} (n={pr['n_samples']}, {pr['elapsed_s']:.0f}s): "
                    f"score={100 * s.get('macro_score', 0.0):.2f}%, clip={100 * s.get('clip_rate', 0.0):.1f}%, err={s.get('error_count')}",
                    flush=True,
                )
