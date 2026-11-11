# exp_003 — Solution similarity & question selection

**Question:** How different are the 3 solutions of a question? Select the questions with the most diverse solutions.

**Runs** (`configs/`):
| config | model | mode |
|---|---|---|
| `bge_m3.yaml` | BAAI/bge-m3 | per question |
| `voyage_nano.yaml` | voyageai/voyage-4-nano | per question |
| `voyage_nano_random.yaml` | voyageai/voyage-4-nano | random pairs (baseline) |

These configs were reconstructed from the old `embedding.py` CLI defaults and the output file names.

```bash
python -m src.run experiments/exp_003_solution_similarity/configs/voyage_nano.yaml
```

**Notebooks:** `analysis.ipynb` (similarity distributions), `select_questions.ipynb`
(builds `data/processed/question_sets/questions_to_judge.csv`, the 500 questions used in exp_004).

**Findings:** with bge-M3 the 3 solutions look too similar (`docs/progress.md`, 2026.10.22).
