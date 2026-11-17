# Experiments

One folder per experiment, numbered in the order they were run:

```
exp_NNN_short_name/
├── README.md        # question, setup, how to re-run, findings
├── run.sh           # (optional) runs all steps of the experiment
├── configs/         # one YAML per run; each inherits a base from configs/ via `base:`
├── results/         # run outputs (git-ignored, local only); each CSV has a `<name>.config.yaml` next to it
└── analysis.ipynb   # notebook(s) analysing the results
```

| ID | Topic | Results |
|----|-------|---------|
| [exp_001](exp_001_judges_300/) | First judge runs (Selene, MathPRM, pplx-decider) on ~300 questions | `results/Selene8B*.csv`, `matprm_*.csv`, `pplx_decider27B.csv` |
| [exp_002](exp_002_step_classification/) | LLM step classification (Qwen 4B vs 27B) | `results/qwen*` |
| [exp_003](exp_003_solution_similarity/) | Embedding similarity of solutions → selecting the 500 question set | `results/scores_*`, `least_similar_*` |
| [exp_004](exp_004_judges_500/) | All judges + step features on the 500 selected questions | `results/*.csv` |
| [exp_005](exp_005_logical_implication_bias/) | Selene bias test: insert logical-implication steps (vs. control steps) from other solutions | `results/selene_*.csv` |
| [exp_006](exp_006_selene_backends/) | Selene on transformers vs vLLM: speed and score agreement | `results/{hf,vllm}_*.csv` + `*.stats.json` |
| [exp_007](exp_007_random_answer_bias/) | Selene bias test: insert the final answer (own vs. wrong) at random places mid-solution | `results/selene_*.csv` |
| [exp_008](exp_008_step_removal/) | Selene bias test: remove 1–5 whole steps (nested), track removed step categories; baseline from exp_007 | `results/selene_removed_k*.csv`, `results/inputs/removed_k*_steps.csv` |
| [exp_009](exp_009_step_classification_vllm/) | Step classification with 11 LLMs (8 on vLLM, 3 big ones on Ollama), new lossless splitter | `results/<model>_steps.csv`, `results/<model>_solution_features.csv` |
| [exp_010](exp_010_mixed_solutions/) | Selene on mixed solutions: steps sampled from a question's 3 solutions, kept in order, 0.5× / 0.8× / 1.0× / 1.5× the mean length (+ 1.0× without the solutions' final steps); baseline from exp_007 | `results/selene_mixed_f*.csv`, `results/inputs/mixed_f*.csv` |
| [exp_011](exp_011_shuffled_steps/) | Shuffled steps: 100 solutions × 10 random step permutations, judged by DeepSeek-R1-8B (no reasoning), Selene, MathPRM bf16; original order from exp_004 | `results/*_shuffled.csv`, `results/inputs/shuffled.csv` |
| [exp_012](exp_012_similarity_extremes/) | 500 least vs 500 most similar questions (voyage-nano, exp_003): does solution similarity drive within-question score agreement? Selene + DeepSeek (vLLM FP8), MathPRM bf16 | `results/*_judge.csv`, `results/inputs/question_set.csv` |
| [exp_013](exp_013_score_predict/) | Score prediction: question + solution → judge score (Selene by default; DeepSeek, MathPRM, pplx selectable), data from exp_004 + exp_012 | `analysis.ipynb` |

## Adding a new experiment

1. `mkdir -p experiments/exp_NNN_my_idea/configs`
2. Write a small config that inherits a base and sets outputs:
   ```yaml
   # experiments/exp_NNN_my_idea/configs/selene_with_answer.yaml
   base: configs/judges/selene.yaml
   include_final_answer: true
   judge_runs: 3
   output:
     solutions: experiments/exp_NNN_my_idea/results/selene_with_answer.csv
   ```
3. Check it, then run it from the project root:
   ```bash
   python -m src.run experiments/exp_NNN_my_idea/configs/selene_with_answer.yaml --dry-run
   python -m src.run experiments/exp_NNN_my_idea/configs/selene_with_answer.yaml
   ```
4. Write down the question and findings in the experiment's `README.md`.
