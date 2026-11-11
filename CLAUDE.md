# Judging AI Judges

Research project: how well do LLM judges / process reward models (PRMs) evaluate
step-by-step math solutions, and which features of a solution drive their scores.
Notes (`Progress.md`, `Todo.md`, `Tanulsagok.md`) are written in **Hungarian**;
code and comments are in English.

## Setup

- Runs on the home Linux machine (WSL2, GPU). Code lives on GitHub; **data stays local only**.
- Python env: conda/pip env defined in `~/research-env/` (`requirements.lock.txt`,
  `environment.lock.yml`, `verify_gpu.py` to check CUDA).
- Local LLMs are served via **Ollama** (e.g. `qwen3.8:27b`); judge models via HuggingFace
  `transformers` (Atla Selene, `Qwen/Qwen2.5-Math-PRM-7B`, …).

## Layout

- `data/` — **git-ignored**, never commit. Main inputs in `data/final/`
  (`questions.csv`, `solutions.csv`, `steps.csv`, `questions_to_judge.csv`).
  Judge outputs in `data/judge/`, `data/data500/`; LLM step classifications in `data/llm_gendata/`;
  embedding similarity scores in `data/similarity_scores/`.
- `Judges/` — judge runners, one folder per judge (`atlarun/`, `mathprmrun/`, `pplxdeciderrun/`).
  Shared helpers in `Judges/utils.py` (data loading/merging, `remove_boxed_answer`, response parsing).
  Scripts add the project root to `sys.path` and import `Judges.utils`.
- `Features/` — feature extraction: LLM step classifier (`llm_question_run.py`, `utils.py`, uses Ollama),
  solution splitting (`split.ipynb`), embeddings (`embedding.py`, argparse CLI, SentenceTransformers).
- `Analysis/` — Jupyter notebooks analysing judge scores vs. features (`analysis500.ipynb` is the main one).
- `solutions/`, `Analysis/steps/` — rendered example solutions as Markdown for manual inspection.
- `Cikkek/` — papers (PDF), git-ignored.
- `old/` — deprecated code, kept for reference; don't build on it.

## Conventions

- Many scripts use paths relative to their own folder (e.g. `../data/final/...`), so run them
  **from their directory**: `cd Judges/atlarun && python atlarun.py`.
- Prefer parameterizable scripts (argparse, like `Features/embedding.py`) over hard-coded constants.
- Never commit CSVs, model weights, PDFs, or anything under `data/`.
- Long GPU runs: write results incrementally (batches) so a crash doesn't lose everything.
