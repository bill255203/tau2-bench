# Banking Post-Verifier Experiment

This experiment mirrors the banking setup reported in GitHub issue #62 while
using the repository's online post-verifier. It compares agent-side BM25 search
(`top_k=10`) with golden documents supplied up front. Each condition is a
separate seven-simulation Slurm job, uses one trial per task, and runs at most
two simulations concurrently.

## Difficulty rule

Difficulty is based on what the agent must coordinate, not just the number of
documents. An easy task has one goal, at most two agent-responsible stateful
actions, and no adversarial identity or ordering exception. A hard task has an
identity-verification trap, a transfer exception, an order dependency, or at
least four agent-responsible actions spanning multiple tools or documents.

- Easy: `task_001`, `task_003`, `task_007`, `task_010`, `task_012`,
  `task_014`, `task_015`
- Hard: `task_004`, `task_005`, `task_031`, `task_035`, `task_041`,
  `task_046`, `task_060`

The hard set deliberately includes six tasks discussed in the teammate's
banking run (`004`, `005`, `031`, `035`, `046`, and `060`) and adds `041`, a
long multi-action case. The easy set contains single-goal recommendation,
referral, and transfer cases. These labels are experiment strata, not claims
about an official tau2 difficulty split.

## HPC usage

Install the knowledge dependencies once on the login node:

```bash
cd /scratch/pl2999/tau2-bench
export PATH=/scratch/pl2999/bin:$PATH
uv sync --extra knowledge --extra dev
```

Submit the four small post-verifier jobs:

```bash
cd /scratch/pl2999/tau2-bench
BANKING_OLLAMA_MODEL=qwen3.5:27b bash scripts/hpc/submit_banking_post_verifier_grid.sh
```

Each Slurm job derives a separate local Ollama port from its job ID. This is
required because multiple GPU jobs may share one compute node; a fixed port
would make one job accidentally use another job's Ollama process and lose its
connection when that other job exits.

For the paired Qwen4 eight-task experiment (four lower-complexity plus four
higher-complexity tasks; BM25/Golden x baseline/post), use
`submit_banking_8_qwen4_pair.sh`. Its partition, GPU GRES, context size,
concurrency, model, and thinking mode are environment-variable overrides, so
it is not restricted to H200 nodes. Keep the same overrides for all four jobs
to preserve a controlled comparison.

To reproduce the teammate's model size instead, pull the 9B model and replace
the environment variable with its exact local Ollama tag. Both the agent and
user use reasoning disabled to match that experiment; the verifier also uses
reasoning disabled so model settings stay controlled.
