#!/usr/bin/env bash
#PBS -N mlc_guru_continue
#PBS -q workq
#PBS -l select=1:ncpus=8:mem=80gb:ngpus=1
#PBS -l walltime=48:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:-/scratch/tsa5252/RLVR-MLCPPO}"
source /scratch/tsa5252/anaconda3/etc/profile.d/conda.sh
conda activate grpo_env
export HF_HOME=/scratch/tsa5252/.cache/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True FAST_VLLM_GPU_FRACTION=0.62 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${METHOD:?}" "${MILESTONE:?}"
case "$METHOD" in
 individual_advantages) SCRIPT=guru_experiment/train_4b_individual.py; ALGO=ppo; ARCH=multilayer_mean; GROUP=4; LAYERS=(--all-layers);;
 mean) SCRIPT=guru_experiment/train_4b_baselines.py; ALGO=ppo; ARCH=multilayer_mean; GROUP=2; LAYERS=(--all-layers);;
 final) SCRIPT=guru_experiment/train_4b_baselines.py; ALGO=ppo; ARCH=final_single; GROUP=2; LAYERS=();;
 rloo) SCRIPT=guru_experiment/train_4b_rloo.py; ALGO=grpo; ARCH=multilayer_mean; GROUP=2; LAYERS=();;
 *) exit 2;;
esac
export BASE_OPTIMIZER_STATE_DIR="/tmp/tsa5252-guru-4b-optim/$METHOD/seed-42"
python "$SCRIPT" --model Qwen/Qwen3-4B --algorithm "$ALGO" --critic-architecture "$ARCH" "${LAYERS[@]}" --train-file runs/guru_4b/train_noscience.jsonl --prompt-key prompt --answer-key ground_truth --reward-type exact_match --output-dir "runs/guru_4b/$METHOD/seed-42" --max-steps 10000 --stop-after-step 10000 --stage-token-limit "$MILESTONE" --batch-size 8 --micro-batch-size 1 --group-size "$GROUP" --max-prompt-length 4096 --max-completion-length 16384 --ppo-epochs 2 --critic-epochs 1 --learning-rate 1e-5 --critic-learning-rate 1e-4 --generation-temperature 1 --generation-top-p 1 --seed 42 --gradient-checkpointing --token-budget 10000000 --save-steps 10 --resume-training
