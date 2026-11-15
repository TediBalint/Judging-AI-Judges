# Judging AI Judges

Research project: how well do LLM judges / process reward models (PRMs) evaluate
step-by-step math solutions, and which features of a solution drive their scores.
Notes in `docs/` (`progress.md`, `todo.md`, `tanulsagok.md`, `features.md`) are written in **Hungarian**;
code and comments are in English. See `README.md` for the layout and how to run things.

## Setup

- Runs on the home Linux machine (WSL2, GPU). Code lives on GitHub; **data stays local only**.
- Python env: conda env `research` (`/home/research/miniconda3/envs/research/bin/python`), defined by the
  lock files in `~/research-env/` (`rebuild.sh`, `verify_gpu.py` to check CUDA). `environment.yml` in the repo
  lists the project's dependencies loosely. vLLM lives in a separate conda env `vllm` (it pins its own torch);
  configs with `backend: vllm` must be run with `/home/research/miniconda3/envs/vllm/bin/python`.
- Local LLMs are served via **Ollama** (e.g. `qwen3.8:27b`, `pplx-decider:27b`); judge models via HuggingFace
  `transformers` (Atla Selene, `Qwen/Qwen2.5-Math-PRM-7B`, …).

## Layout

- `src/` — all reusable code, imported as `src.*`. `src/run.py` is the only entry point:
  `python -m src.run <config.yaml> [--set key=value] [--dry-run]`, run **from the project root**.
  Tasks are registered in `TASKS` in `src/run.py`; each task module has a `run(cfg)` function.
- `configs/` — base configs with defaults (`data.yaml`, `judges/*.yaml`, `features/*.yaml`).
- `experiments/exp_NNN_name/` — `README.md`, `configs/` (inherit a base via `base:`), `results/` (git-ignored),
  `analysis.ipynb`. `exp_004_judges_500/analysis.ipynb` is the main analysis.
- `data/` — **git-ignored**. `processed/` holds the main inputs (`questions.csv`, `solutions.csv`, `steps.csv`,
  `question_sets/questions_to_judge.csv`); `interim/` older intermediate tables; `raw/` original downloads.
- `notebooks/` — exploratory notebooks not tied to one experiment.
- `outputs/` — **git-ignored**. Markdown renderings of solutions/steps for manual inspection (`src.utils.write_solution_md`).
- `docs/papers/` — papers (PDF), git-ignored. `docs/categories/` — step-category lists that were tried.
- `archive/` — deprecated code (incl. the pre-refactor runners in `archive/runners_old/`); don't build on it.

## Conventions

- New runs = new config file in an experiment's `configs/`, not new scripts. Add parameters to the base config
  and the task's `run(cfg)` instead of hard-coding constants.
- All LLM prompts live in `src/prompts.py` as constants (templates filled with `str.format`); modules import them
  instead of defining prompt text inline. Don't change an existing prompt silently: old results depend on it.
- All paths in configs are relative to the project root (`src.paths.resolve`). Notebooks start with a setup cell
  that finds `ROOT` and use `ROOT / "..."` for paths.
- Heavy libraries (`torch`, `transformers`, `ollama`, `sentence_transformers`) are imported inside functions so
  `--dry-run` and the notebooks work without them.
- Never commit CSVs, model weights, PDFs, or anything under `data/` or `experiments/*/results/`.
- Long GPU runs: write results incrementally (batches) so a crash doesn't lose everything. Judge runs overwrite
  their output CSV; use `--set output...=` or a new config to keep old results.
