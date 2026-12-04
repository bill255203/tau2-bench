#!/bin/bash
set -euo pipefail

SBATCH_FILE=/scratch/pl2999/tau2-bench/scripts/hpc/run_banking_post_verifier.sbatch
MODEL="${BANKING_OLLAMA_MODEL:-qwen4:35b-a3b}"
PARTITION="${BANKING_PARTITION:-h200_courant}"
GRES="${BANKING_GRES:-gpu:1}"
NUM_CTX="${BANKING_NUM_CTX:-65536}"
CONCURRENCY="${BANKING_MAX_CONCURRENCY:-2}"
THINK="${BANKING_THINK:-true}"

# Four lower-complexity and four higher-complexity tasks. Every condition uses
# the identical task IDs and seed so baseline/post comparisons stay paired.
EASY_TASKS="task_001 task_007 task_012 task_015"
HARD_TASKS="task_035 task_041 task_046 task_060"
TASKS="${EASY_TASKS} ${HARD_TASKS}"

submit_condition() {
  local retrieval=$1
  local use_verifier=$2
  local label=$3
  local save_to="banking-easy4-hard4-${retrieval}-qwen4-think-${label}-1trial"

  sbatch \
    --partition="$PARTITION" \
    --gres="$GRES" \
    --job-name="bk8-${retrieval}-${label}" \
    --export="ALL,BANKING_TASK_IDS=${TASKS},BANKING_RETRIEVAL=${retrieval},BANKING_SAVE_TO=${save_to},BANKING_OLLAMA_MODEL=${MODEL},BANKING_THINK=${THINK},BANKING_USE_VERIFIER=${use_verifier},BANKING_NUM_CTX=${NUM_CTX},BANKING_MAX_CONCURRENCY=${CONCURRENCY}" \
    "$SBATCH_FILE"
}

# Four jobs, 8 tasks each: BM25/Golden x baseline/post-verifier.
submit_condition bm25 0 baseline
submit_condition bm25 1 post
submit_condition golden_retrieval 0 baseline
submit_condition golden_retrieval 1 post
