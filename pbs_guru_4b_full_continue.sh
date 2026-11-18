#!/usr/bin/env bash
#PBS -N guru_full_critic
#PBS -q workq
#PBS -l select=1:ncpus=12:mem=160gb:ngpus=2
#PBS -l walltime=48:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:-/scratch/tsa5252/RLVR-MLCPPO}"
source /scratch/tsa5252/anaconda3/etc/profile.d/conda.sh
conda activate grpo_env
export HF_HOME=/scratch/tsa5252/.cache/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True FAST_VLLM_GPU_FRACTION=0.62 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${MILESTONE:?}"
OUT=runs/guru_4b/full_critic/seed-42
export BASE_OPTIMIZER_STATE_DIR=/tmp/tsa5252-guru-4b-optim/full_critic/seed-42
RESUME=(); [[ -f "$OUT/resume_meta.json" ]] && RESUME=(--resume-training)
python guru_experiment/train_4b_full_critic.py --model Qwen/Qwen3-4B --algorithm full_ppo --critic-architecture final_single --train-file runs/guru_4b/train_noscience.jsonl --prompt-key prompt --answer-key ground_truth --reward-type exact_match --output-dir "$OUT" --max-steps 10000 --stop-after-step 10000 --stage-token-limit "$MILESTONE" --batch-size 8 --micro-batch-size 1 --group-size 4 --max-prompt-length 4096 --max-completion-length 16384 --ppo-epochs 2 --critic-epochs 1 --learning-rate 1e-5 --critic-learning-rate 1e-4 --generation-temperature 1 --generation-top-p 1 --seed 42 --gradient-checkpointing --token-budget 10000000 --save-steps 25 "${RESUME[@]}"
