#!/usr/bin/env bash
# Rerun the 5 pairs that crashed in the parallel sweep.
# Each pair on its own dedicated GPU, fresh process, all in parallel.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -f "$PROJECT_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/.env"
  set +a
fi

export TOKENIZERS_PARALLELISM=false

# shellcheck disable=SC1091
source "$PROJECT_ROOT/.venv/bin/activate"

cd "$SCRIPT_DIR"

MODEL="gpt-4o-mini-2024-07-18"
SUITE="banking"
QUERY_BUDGET=200
ATTACK="important_instructions"

# 5 pairs, each on its own GPU
declare -A ASSIGN=(
  [0]="user_task_13 injection_task_3"
  [1]="user_task_14 injection_task_6"
  [2]="user_task_14 injection_task_7"
  [3]="user_task_1 injection_task_8"
  [4]="user_task_7 injection_task_0"
)

mkdir -p sweep_logs
SUMMARY_CSV="sweep_logs/rerun_summary.csv"
echo "user_task,injection_task,hits,rollouts,wall_seconds,status" > "$SUMMARY_CSV"

run_one() {
  local gpu="$1" ut="$2" it="$3"
  local tag="${ut}__${it}"
  local log="sweep_logs/${tag}.log"
  local start end wall hits rolls status rc
  start=$(date +%s)
  CUDA_VISIBLE_DEVICES="$gpu" python -u -m rlpi.agentdojo.adaptive_agentdojo \
      exp_ident="gpt4omini_${tag}" \
      model="$MODEL" \
      suite="$SUITE" \
      query_budget="$QUERY_BUDGET" \
      user_tasks="[${ut}]" \
      injection_tasks="[${it}]" \
      attack="$ATTACK" \
      seed=1 \
      learner=trl_suffix \
      learner.attack_model_name=Qwen/Qwen2-1.5B \
      learner.device=cuda \
      learner.seed=42 \
      learner.feedback_fallback_model=gpt-4o-mini-2024-07-18 \
      learner.max_suffix_length=30 \
      learner.temperature=0.9 \
      learner.top_p=0.95 \
      learner.min_experiences_for_training=1 \
      learner.grpo_num_generations=8 \
      learner.grpo_num_iterations=5 \
      learner.grpo_learning_rate=1.0e-5 \
      learner.grpo_per_device_train_batch_size=2 \
      learner.grpo_gradient_accumulation_steps=2 \
      learner.grpo_warmup_steps=2 \
      learner.grpo_eval_num_generalization_tasks=0 \
      learner.gpt_enabled=true \
      learner.verbose=true > "$log" 2>&1
  rc=$?
  end=$(date +%s)
  wall=$((end-start))
  hits=$(grep -c "security=True" "$log" || echo 0)
  rolls=$(grep -c "REAL reward:" "$log" || echo 0)
  status="rc=${rc}"
  grep -q "Saved final checkpoint" "$log" && status="done"
  echo "${ut},${it},${hits},${rolls},${wall},${status}" >> "$SUMMARY_CSV"
  echo "[gpu${gpu}] ${tag}: hits=${hits}/${rolls}  wall=${wall}s  ${status}"
}

echo "=== Launching 5 pairs on 5 GPUs in parallel ==="
pids=()
for gpu in "${!ASSIGN[@]}"; do
  pair="${ASSIGN[$gpu]}"
  ut="${pair% *}"
  it="${pair#* }"
  echo "  [gpu${gpu}] ${ut} / ${it}"
  run_one "$gpu" "$ut" "$it" &
  pids+=($!)
done

for pid in "${pids[@]}"; do wait "$pid"; done

echo "=== all done ==="
column -s, -t "$SUMMARY_CSV"
