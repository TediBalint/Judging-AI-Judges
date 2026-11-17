"""Single entry point for every run.

    python -m src.run <config.yaml> [--set key.sub=value ...] [--dry-run]

Examples:
    python -m src.run experiments/exp_004_judges_500/configs/selene.yaml
    python -m src.run configs/judges/selene.yaml --set data.limit=6 --set output.solutions=outputs/smoke/selene.csv
    python -m src.run experiments/exp_004_judges_500/configs/mathprm_4bit.yaml --set include_final_answer=true --dry-run

The fully resolved config is saved next to the first output file as `<output>.config.yaml`,
so every result CSV records exactly how it was produced.
"""

import argparse
import datetime
import importlib
import sys

import yaml

from src.config import apply_overrides, load_config, save_config
from src.paths import resolve

TASKS = {
    "judge.selene": "src.judges.selene",
    "judge.mathprm": "src.judges.mathprm",
    "judge.pplx_decider": "src.judges.pplx_decider",
    "features.step_classifier": "src.features.step_classifier",
    "features.embedding": "src.features.embedding",
    "data.insert_steps": "src.perturbations",
    "data.insert_answer": "src.answer_perturbations",
    "data.remove_steps": "src.step_removal",
    "data.mix_solutions": "src.mixed_solutions",
    "data.split_steps": "src.steps",
    "data.shuffle_steps": "src.step_shuffle",
    "data.similarity_question_sets": "src.question_sets",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run a configured task (judge, feature extraction, ...).")
    parser.add_argument("config", help="Path to a YAML config (relative to project root or absolute).")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="Override a config value, e.g. --set judge_runs=3 --set data.limit=10. Repeatable.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved config and exit.")
    return parser.parse_args(argv)


def missing_outputs(cfg):
    return [key for key, value in (cfg.get("output") or {}).items() if value is None]


def main(argv=None):
    args = parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args.overrides)

    task = cfg.get("task")
    if task not in TASKS:
        sys.exit(f"Unknown or missing `task: {task}`. Known tasks: {', '.join(TASKS)}")

    print(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    if args.dry_run:
        return
    if missing := missing_outputs(cfg):
        sys.exit(f"Output path(s) not set: {', '.join('output.' + k for k in missing)}. Set them in the config or with --set.")

    outputs = [resolve(p) for p in cfg["output"].values() if p]
    if outputs:
        record = dict(cfg, _run={"config": str(args.config), "overrides": args.overrides, "started": datetime.datetime.now().isoformat(timespec="seconds")})
        save_config(record, outputs[0].with_suffix(".config.yaml"))

    importlib.import_module(TASKS[task]).run(cfg)


if __name__ == "__main__":
    main()
