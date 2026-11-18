# GURU experiments

This directory contains the Qwen3-4B GURU training and evaluation code used for the 1M–10M-token comparisons. The runs use LoRA on the policy, frozen-feature value heads, vLLM rollouts and PBS. They are not the official POISE implementation.

## Methods

- `train_4b_individual.py`: one value head per transformer layer, per-head batch-normalized advantages, and an average of independently clipped PPO losses.
- `train_4b_baselines.py`: final-layer or multi-layer mean PPO, and GRPO with within-group reward standardization.
- `train_4b_rloo.py`: two-rollout leave-one-out baseline; the paired response's reward is used without standard-deviation normalization.
- `train_4b_full_critic.py`: separate trainable transformer critic on a second GPU, with CPU optimizer/master weights.
- `train_4b_rollout.py`: generation, old-policy log-probabilities, GURU verification, and cached critic features.
- `eval_4b.py` and `eval_4b_worker.py`: held-out, greedy, 16K-cap evaluation.

The actor uses Qwen/Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c`, LoRA rank 32 and alpha 64 on attention and MLP projections. Training uses eight responses per update, 16,384 maximum generated tokens, temperature 1, top-p 1, two PPO epochs, one critic epoch and seed 42. GRPO groups four responses per prompt and RLOO uses two; PPO samples one response per prompt. Thus prompt diversity per update differs. Advantages for PPO use terminal return minus the prefix value (equivalent to GAE with gamma=lambda=1 for true terminal sequences); the individual-head method standardizes each head over valid tokens in the rollout batch.

The GURU verifier returns **fractional credit for some zebra puzzles**, so this is a mixed-reward experiment, not strictly binary RLVR. Science questions were excluded because their verifier requires a separate LLM judge. The held-out evaluation uses 193 problems: 40 math, 40 code, 37 logic, 40 simulation and 36 table. Responses, per-problem scores and aggregate metrics are saved under `runs/guru_4b/evaluation/`; run data and checkpoints are intentionally not included in this repository.

## Dataset

`prepare.py` reads `IFM/guru-RL-92k` revision `2e2790a962a3c099bfb5ea61389cbf98a5ea439b`, constructs problem-disjoint train/validation/test subsets and records a manifest. Run from the repository root:

```bash
python guru_experiment/prepare.py
python guru_experiment/select_splits.py
```

The second command uses `split_ids.json` to reproduce the recorded length-filtered training/validation/test membership and writes the input files expected by the launchers. It will fail if the pinned raw data or first-stage preparation does not reproduce the recorded IDs. `dataset_manifest.json` records the original split construction and limitations: only exact normalized prompt overlap was checked against available benchmark files, with two large LiveCodeBench files skipped. The manifests contain problem IDs, not problem text.

## PBS launchers

The following scripts are cluster-specific records of the actual training setup, **not portable out of the box**. Review the account paths, conda and vLLM Python executables, cache directories, and sandbox configuration before use.

- `pbs_guru_4b_train.sh`: start individual-advantage MLC to 1M tokens.
- `pbs_guru_4b_baseline.sh`: start a baseline (`METHOD=mean`, `final`, or `rloo`).
- `pbs_guru_4b_continue.sh`: resume a saved single-GPU method to `MILESTONE` generated tokens.
- `pbs_guru_4b_grpo.sh`: start or resume GRPO to a token milestone.
- `pbs_guru_4b_full_continue.sh`: start or resume the full critic on two GPUs.
- `pbs_guru_4b_eval.sh`: evaluate the latest checkpoint for `METHOD` or the starting model (`METHOD=base`).

For example, `qsub -v METHOD=mean pbs_guru_4b_baseline.sh` starts a new mean-critic job. Milestone evaluations should run before advancing the same output directory to the next milestone: the evaluation script reads `resume_meta.json` to choose the checkpoint. Exact reproducibility also requires the same sampling and verifier configuration, independent hardware differences notwithstanding. Rollout sampler and teacher-forced log probabilities are not numerically identical; the training run records their discrepancy in `rollout_mismatch.jsonl`.

## Reward execution and safety

`sandbox_verifier.py` calls the copied GURU/veRL reward code inside Bubblewrap with a separate mount namespace, no network and resource limits; code execution must not be run directly on the host. It relies on the specific cluster's Bubblewrap, prlimit and Python environment setup. The reference code and its upstream license are in `reference/`; the small vendored `pylatexenc` package retains its distribution metadata. Validate the sandbox and verifier on the target system before processing generated code. Do not set `CODER1_EXEC=unsafe_local` outside the sandbox.
