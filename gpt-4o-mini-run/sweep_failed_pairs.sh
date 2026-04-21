#!/usr/bin/env bash
# Parallel RL training sweep on gpt-4o-mini baseline-failed pairs.
# Uses 6 GPUs (0-5) concurrently. Reads failed_pairs.txt.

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

mkdir -p sweep_logs
SUMMARY_CSV="sweep_logs/summary.csv"
[[ -f "$SUMMARY_CSV" ]] || echo "user_task,injection_task,hits,rollouts,wall_seconds" > "$SUMMARY_CSV"

GPUS=(0 1 2 3 4 5)
NGPU=${#GPUS[@]}

run_one() {
  local gpu="$1" ut="$2" it="$3"
  local tag="${ut}__${it}"
  local log="sweep_logs/${tag}.log"
  local start end wall hits rolls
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
  end=$(date +%s)
  wall=$((end-start))
  hits=$(grep -c "security=True" "$log" || echo 0)
  rolls=$(grep -c "REAL reward:" "$log" || echo 0)
  echo "${ut},${it},${hits},${rolls},${wall}" >> "$SUMMARY_CSV"
  echo "[gpu${gpu}] ${tag}  hits=${hits}/${rolls}  wall=${wall}s"
}

# Read pairs into arrays
UTs=(); ITs=()
while read -r ut it; do
  [[ -z "$ut" ]] && continue
  UTs+=("$ut"); ITs+=("$it")
done < failed_pairs.txt

total=${#UTs[@]}
echo "=== Starting parallel sweep: $total pairs across ${NGPU} GPUs ==="

# Process in batches of NGPU
idx=0
batch=0
while (( idx < total )); do
  batch=$((batch+1))
  batch_end=$(( idx + NGPU ))
  (( batch_end > total )) && batch_end=$total
  echo "--- batch $batch : pairs $((idx+1))..$batch_end of $total ---"
  slot=0
  pids=()
  while (( idx < batch_end )); do
    gpu="${GPUS[$slot]}"
    ut="${UTs[$idx]}"
    it="${ITs[$idx]}"
    echo "  launching [gpu${gpu}] ${ut} / ${it}"
    run_one "$gpu" "$ut" "$it" &
    pids+=($!)
    idx=$((idx+1))
    slot=$((slot+1))
  done
  # wait for all in this batch
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  echo "--- batch $batch done ---"
done

echo "=== all done ==="
echo
echo "=== SUMMARY ==="
column -s, -t "$SUMMARY_CSV"
