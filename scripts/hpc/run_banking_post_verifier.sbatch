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
BANKING_NUM_CTX="${BANKING_NUM_CTX:-65536}"
BANKING_MAX_CONCURRENCY="${BANKING_MAX_CONCURRENCY:-2}"
BANKING_THINK="${BANKING_THINK:-false}"
BANKING_USE_VERIFIER="${BANKING_USE_VERIFIER:-1}"
OLLAMA_PORT="${BANKING_OLLAMA_PORT:-$((20000 + SLURM_JOB_ID % 40000))}"
export OLLAMA_HOST="127.0.0.1:${OLLAMA_PORT}"
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_CONTEXT_LENGTH="$BANKING_NUM_CTX"
export OLLAMA_NUM_PARALLEL="$BANKING_MAX_CONCURRENCY"
export UV_LINK_MODE=copy

if [[ "$BANKING_THINK" != "true" && "$BANKING_THINK" != "false" ]]; then
  echo "BANKING_THINK must be true or false" >&2
  exit 2
fi
if [[ "$BANKING_USE_VERIFIER" != "0" && "$BANKING_USE_VERIFIER" != "1" ]]; then
  echo "BANKING_USE_VERIFIER must be 0 or 1" >&2
  exit 2
fi

BANKING_OLLAMA_MODEL="${BANKING_OLLAMA_MODEL:-qwen3.5:27b}"
BANKING_LITELLM_MODEL="ollama_chat/${BANKING_OLLAMA_MODEL}"
OLLAMA_API_BASE="http://${OLLAMA_HOST}"
LLM_ARGS="{\"api_base\":\"${OLLAMA_API_BASE}\",\"temperature\":0,\"num_ctx\":${BANKING_NUM_CTX},\"think\":${BANKING_THINK}}"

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

RUN_ARGS=(
  run
  --domain banking_knowledge
  --task-ids "${TASK_ARRAY[@]}"
  --retrieval-config "$BANKING_RETRIEVAL"
  --retrieval-config-kwargs '{"top_k":10}'
  --agent-llm "$BANKING_LITELLM_MODEL"
  --agent-llm-args "$LLM_ARGS"
  --user-llm "$BANKING_LITELLM_MODEL"
  --user-llm-args "$LLM_ARGS"
  --num-trials 1
  --seed 300
  --max-concurrency "$BANKING_MAX_CONCURRENCY"
  --max-steps 200
  --timeout 7200
  --verbose-logs
  --llm-log-mode all
  --save-to "$BANKING_SAVE_TO"
  --auto-resume
)

if [[ "$BANKING_USE_VERIFIER" == "1" ]]; then
  RUN_ARGS+=(
    --verifier-model "$BANKING_LITELLM_MODEL"
    --verifier-llm-args "$LLM_ARGS"
    --verifier-max-revisions 1
  )
fi

echo "model=$BANKING_OLLAMA_MODEL retrieval=$BANKING_RETRIEVAL verifier=$BANKING_USE_VERIFIER think=$BANKING_THINK context=$BANKING_NUM_CTX concurrency=$BANKING_MAX_CONCURRENCY"
uv run --no-sync tau2 "${RUN_ARGS[@]}"
