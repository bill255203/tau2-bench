#!/bin/bash
#SBATCH --job-name=bank-post
#SBATCH --account=torch_pr_288_courant
#SBATCH --partition=h200_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/pl2999/ollama/logs/%x-%j.out

set -euo pipefail

: "${BANKING_TASK_IDS:?BANKING_TASK_IDS is required}"
: "${BANKING_RETRIEVAL:?BANKING_RETRIEVAL is required}"
: "${BANKING_SAVE_TO:?BANKING_SAVE_TO is required}"

export PATH=/scratch/pl2999/bin:/scratch/pl2999/ollama/runtime/bin:$PATH
export OLLAMA_MODELS=/scratch/pl2999/ollama/models
OLLAMA_PORT="${BANKING_OLLAMA_PORT:-$((20000 + SLURM_JOB_ID % 40000))}"
export OLLAMA_HOST="127.0.0.1:${OLLAMA_PORT}"
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_CONTEXT_LENGTH=65536
export OLLAMA_NUM_PARALLEL=2
export UV_LINK_MODE=copy

BANKING_OLLAMA_MODEL="${BANKING_OLLAMA_MODEL:-qwen3.5:27b}"
BANKING_LITELLM_MODEL="ollama_chat/${BANKING_OLLAMA_MODEL}"
OLLAMA_API_BASE="http://${OLLAMA_HOST}"
LLM_ARGS="{\"api_base\":\"${OLLAMA_API_BASE}\",\"temperature\":0,\"num_ctx\":65536,\"think\":false}"

cd /scratch/pl2999/tau2-bench
mkdir -p /scratch/pl2999/ollama/logs

ollama serve >"/scratch/pl2999/ollama/logs/ollama-${SLURM_JOB_ID}.out" 2>&1 &
OLLAMA_PID=$!
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -sf "${OLLAMA_API_BASE}/api/tags" >/dev/null; then
    break
  fi
  if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
    echo "Ollama exited before becoming ready; see ollama-${SLURM_JOB_ID}.out" >&2
    exit 1
  fi
  sleep 2
done
curl -sf "${OLLAMA_API_BASE}/api/tags" >/dev/null
echo "Ollama ready at ${OLLAMA_API_BASE} for job ${SLURM_JOB_ID}"
ollama show "$BANKING_OLLAMA_MODEL" >/dev/null

read -r -a TASK_ARRAY <<< "$BANKING_TASK_IDS"

uv run --no-sync tau2 run \
  --domain banking_knowledge \
  --task-ids "${TASK_ARRAY[@]}" \
  --retrieval-config "$BANKING_RETRIEVAL" \
  --retrieval-config-kwargs '{"top_k":10}' \
  --agent-llm "$BANKING_LITELLM_MODEL" \
  --agent-llm-args "$LLM_ARGS" \
  --user-llm "$BANKING_LITELLM_MODEL" \
  --user-llm-args "$LLM_ARGS" \
  --verifier-model "$BANKING_LITELLM_MODEL" \
  --verifier-llm-args "$LLM_ARGS" \
  --verifier-max-revisions 1 \
  --num-trials 1 \
  --seed 300 \
  --max-concurrency 2 \
  --max-steps 200 \
  --timeout 7200 \
  --verbose-logs \
  --llm-log-mode all \
  --save-to "$BANKING_SAVE_TO" \
  --auto-resume
