#!/bin/bash
set -euo pipefail

SBATCH_FILE=/scratch/pl2999/tau2-bench/scripts/hpc/run_banking_post_verifier.sbatch
MODEL="${BANKING_OLLAMA_MODEL:-qwen3.5:27b}"

EASY_TASKS="task_001 task_003 task_007 task_010 task_012 task_014 task_015"
HARD_TASKS="task_004 task_005 task_031 task_035 task_041 task_046 task_060"

submit_set() {
  local difficulty=$1
  local retrieval=$2
  local tasks=$3
  local save_to="banking-${difficulty}-${retrieval}-post-v1-1trial"

  sbatch \
    --job-name="bk-${difficulty}-${retrieval}" \
    --export="ALL,BANKING_TASK_IDS=${tasks},BANKING_RETRIEVAL=${retrieval},BANKING_SAVE_TO=${save_to},BANKING_OLLAMA_MODEL=${MODEL}" \
    "$SBATCH_FILE"
}

submit_set easy bm25 "$EASY_TASKS"
submit_set easy golden_retrieval "$EASY_TASKS"
submit_set hard bm25 "$HARD_TASKS"
submit_set hard golden_retrieval "$HARD_TASKS"
