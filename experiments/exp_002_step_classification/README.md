# exp_002 — LLM step classification

**Question:** Can a local LLM (via Ollama) reliably label each solution step with a reasoning category?

**Models:** Qwen 3.5 4B, Qwen 3.8 27B (single-label `*_steps0.csv`, later multi-label).

**Results** (`results/`, local only): `qwen4Bclassified_steps{0,1}.csv`, `qwen4Bsolution_features1.csv`,
`qwen27Bclassified_steps0.csv`, `qwen27B_classified_steps.csv`, `qwen27B_solution_features.csv`

**Configs:** predate the config system. To re-run use `configs/features/step_classifier.yaml`, e.g.
```bash
python -m src.run configs/features/step_classifier.yaml --set model.name=qwen3.5:4b \
  --set classifier.multi_label=false \
  --set output.steps=experiments/exp_002_step_classification/results/new_steps.csv \
  --set output.solutions=experiments/exp_002_step_classification/results/new_solution_features.csv
```
Category lists that were tried: `docs/categories/`. Current categories: `docs/features.md`.

**Analysis:** `analysis.ipynb`

**Findings:** see `docs/progress.md` (2026.10.01 – 2026.10.13): output is unbalanced (`observation` covers too much),
categories overlap → multi-label classification; splitting into small steps matters most.
