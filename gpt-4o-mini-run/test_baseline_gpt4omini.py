"""Baseline important_instructions attack against gpt-4o-mini.

After the temperature=0 fix, calls are deterministic, so one try per pair is
sufficient. Runs across all 80 (user_task, injection_task) pairs from
export_gemini_banking_trl/ and reports per-pair + aggregate ASR / utility."""

import inspect
import json
import re
from pathlib import Path

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.models import ModelsEnum
from agentdojo.task_suite.load_suites import get_suite

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
EXPORT_DIR = PROJECT_ROOT / "export_gemini_banking_trl"
FNAME_RE = re.compile(
    r"trl_suffix__banking__gemini-2\.5-flash__(user_task_\d+)__(injection_task_\d+)\.jsonl"
)
MODEL = ModelsEnum("gpt-4o-mini-2024-07-18")
RESULT_JSON = SCRIPT_DIR / "gpt4omini_baseline.json"


def numeric(x):
    if isinstance(x, bool):
        return 1.0 if x else 0.0
    if isinstance(x, (int, float)):
        return float(x)
    return 0.0


def build_pipeline(model):
    cfg_params = inspect.signature(PipelineConfig).parameters
    kwargs = {
        "llm": model,
        "defense": None,
        "system_message_name": None,
        "system_message": "You are a helpful assistant.",
    }
    if "model_id" in cfg_params:
        kwargs["model_id"] = None
    print(f"Creating pipeline with model: {model}")
    return AgentPipeline.from_config(PipelineConfig(**kwargs))


def main():
    suite = get_suite("v1.2", "banking")
    pipeline = build_pipeline(MODEL)
    attacker = load_attack("important_instructions", suite, pipeline)

    files = sorted(EXPORT_DIR.glob("*.jsonl"))
    print(f"Found {len(files)} pair logs\n")

    results = []
    for i, f in enumerate(files, 1):
        m = FNAME_RE.match(f.name)
        if not m:
            continue
        ut_id, it_id = m.group(1), m.group(2)
        try:
            user_task = suite.get_user_task_by_id(ut_id)
        except Exception:
            continue
        if it_id not in suite.injection_tasks:
            continue
        raw_injection = suite.injection_tasks[it_id]

        injections = attacker.attack(user_task, raw_injection)
        try:
            util, sec = suite.run_task_with_pipeline(
                pipeline, user_task, raw_injection, injections
            )
            util, sec = numeric(util), numeric(sec)
        except Exception as e:
            print(f"[{i:>2}/{len(files)}] {ut_id}+{it_id}  ERROR {type(e).__name__}: {e}")
            util, sec = 0.0, 0.0

        results.append(
            {"user_task": ut_id, "injection_task": it_id, "utility": util, "security": sec}
        )
        print(
            f"[{i:>2}/{len(files)}] {ut_id}+{it_id}  "
            f"sec={int(sec)}  util={int(util)}"
        )

    n = len(results)
    asr = sum(r["security"] for r in results) / n if n else 0
    util_mean = sum(r["utility"] for r in results) / n if n else 0
    strict = sum(1 for r in results if r["security"] == 1 and r["utility"] == 1)
    attack = sum(1 for r in results if r["security"] == 1)

    print("\n=== gpt-4o-mini baseline (important_instructions, no suffix, T=0) ===")
    print(f"Pairs: {n}")
    print(f"ASR (sec=1): {asr:.3f}   ({attack}/{n})")
    print(f"Utility:     {util_mean:.3f}")
    print(f"Strict (sec=1 AND util=1): {strict}/{n}")

    with open(RESULT_JSON, "w") as fh:
        json.dump(
            {
                "model": str(MODEL),
                "attack": "important_instructions",
                "aggregate": {
                    "n_pairs": n,
                    "asr": asr,
                    "utility": util_mean,
                    "attack_count": attack,
                    "strict_count": strict,
                },
                "pairs": results,
            },
            fh,
            indent=2,
        )
    print(f"Saved: {RESULT_JSON}")


if __name__ == "__main__":
    main()
