# Judging AI Judges

How well do LLM judges and process reward models (PRMs) evaluate step-by-step math solutions,
and which features of a solution drive their scores?

Notes in `docs/` are in Hungarian; code and comments are in English.

## Layout

```
├── README.md
├── CLAUDE.md                 # instructions for Claude Code
├── environment.yml           # dependencies (exact env: ~/research-env/ lock files)
├── docs/                     # research notes, feature/category definitions, papers (papers/ git-ignored)
├── configs/                  # base configs with default parameters for every task
│   ├── data.yaml             #   shared input paths
│   ├── judges/               #   selene, mathprm, pplx_decider
│   ├── features/             #   step_classifier, embedding
│   └── perturbations/        #   insert_steps
├── data/                     # git-ignored, local only
│   ├── raw/                  #   original downloads (DeepMath-103K, ...)
│   ├── interim/              #   older intermediate tables
│   └── processed/            #   questions.csv, solutions.csv, steps.csv, question_sets/
├── src/                      # reusable code
│   ├── run.py                #   single entry point: python -m src.run <config>
│   ├── config.py paths.py data.py models.py utils.py perturbations.py
│   ├── judges/               #   selene.py, mathprm.py, pplx_decider.py
│   └── features/             #   step_classifier.py, embedding.py
├── experiments/              # one folder per experiment: README, configs/, results/, analysis.ipynb
│   ├── exp_001_judges_300/
│   ├── exp_002_step_classification/
│   ├── exp_003_solution_similarity/
│   ├── exp_004_judges_500/
│   ├── exp_005_logical_implication_bias/
│   └── exp_006_selene_backends/
├── notebooks/                # exploratory notebooks not tied to one experiment
├── outputs/                  # git-ignored: rendered solutions/steps for manual inspection, smoke-test runs
└── archive/                  # old code, kept for reference only
```

## Running

Every run is described by a YAML config and started from the project root:

```bash
conda activate research
python -m src.run experiments/exp_004_judges_500/configs/selene.yaml
```

Configs inherit with `base:`, so an experiment config only states what differs from the defaults in `configs/`.
Any value can be overridden from the command line with `--set` (values are parsed as YAML):

```bash
# show the fully resolved config without running anything
python -m src.run configs/judges/selene.yaml --dry-run

# reuse a base config with different parameters
python -m src.run configs/judges/selene.yaml \
  --set include_final_answer=true --set judge_runs=3 --set generation.temperature=0.7 \
  --set data.limit=20 --set output.solutions=outputs/smoke/selene_answer.csv

# other model / quantization
python -m src.run configs/judges/mathprm.yaml --set model.quantization=8bit \
  --set output.solutions=outputs/smoke/prm_sol.csv --set output.steps=outputs/smoke/prm_steps.csv
```

Each run saves its resolved config (including overrides and start time) as `<first output>.config.yaml`
next to its results.

| task | base config | main parameters |
|---|---|---|
| `judge.selene` | `configs/judges/selene.yaml` | `backend` (hf / vllm), `model.id`, `model.quantization`, `vllm.*`, `generation.*`, `judge_runs`, `include_final_answer`, `answer_removal` |
| `judge.mathprm` | `configs/judges/mathprm.yaml` | `model.id`, `model.quantization`, `model.dtype`, `include_final_answer`, `drop_last_step` |
| `judge.pplx_decider` | `configs/judges/pplx_decider.yaml` | `model.name`, `judge_runs`, `include_final_answer` |
| `features.step_classifier` | `configs/features/step_classifier.yaml` | `model.name`, `categories`, `classifier.multi_label`, `batch_size` |
| `features.embedding` | `configs/features/embedding.yaml` | `model.name`, `mode`, `n`, `top_n`, `seed` |
| `data.insert_steps` | `configs/perturbations/insert_steps.yaml` | `step_labels`, `insert.category`, `insert.k`, `strip_final_answer`, `seed` |

All tasks share `data.questions`, `data.solutions`, `data.steps`, `data.question_ids`, `data.limit`.
Paths in configs are always relative to the project root.

## Notebooks

The first cell of every notebook locates the project root and adds it to `sys.path`, so notebooks run from any
working directory and can `from src.utils import ...`. Paths are written as `ROOT / "..."`.

## Adding an experiment

See [`experiments/README.md`](experiments/README.md).
