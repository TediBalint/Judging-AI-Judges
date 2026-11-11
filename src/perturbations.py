"""Solution perturbations: insert steps of a given category taken from other solutions of the same question.

Task `data.insert_steps` writes three judge-ready solution tables (same columns as data/processed/solutions.csv,
plus bookkeeping columns):
  baseline   original solution
  treatment  + up to k donor steps that HAVE the category (e.g. logical_implication)
  control    + the same number of donor steps WITHOUT the category, inserted at the same positions
Donor steps come only from the other solutions of the same question. Insertions happen at step boundaries
(ends of steps found verbatim in the solution text), never after the last step.
"""

import re

import numpy as np
import pandas as pd

from src.data import load_question_ids, read_csv, strip_final_answer
from src.utils import ensure_parent, write_solution_md


def step_boundaries(solution_text, step_texts):
    """End offsets of steps found verbatim (in order) in the solution. The last step is skipped,
    so nothing is ever inserted after the conclusion."""
    ends, pos = [], 0
    for step in step_texts[:-1]:
        step = step.strip()
        index = solution_text.find(step, pos)
        if index >= 0:
            pos = index + len(step)
            ends.append(pos)
    return ends


def insert_at(text, insertions):
    """insertions: list of (offset, step_text); inserted as separate paragraphs."""
    for offset, step in sorted(insertions, key=lambda item: item[0], reverse=True):
        text = text[:offset] + "\n\n" + step.strip() + text[offset:]
    return text


def build_donor_pool(steps_df, category, exclude_pattern, min_chars, exclude_first_last):
    pool = steps_df.copy()
    pool["step_text"] = pool["step_text"].astype(str)
    if exclude_first_last:
        first_last = pool.groupby("solution_id")["step_index"].agg(["min", "max"])
        pool = pool.join(first_last, on="solution_id")
        pool = pool[(pool["step_index"] != pool["min"]) & (pool["step_index"] != pool["max"])]
    if exclude_pattern:
        pool = pool[~pool["step_text"].str.contains(exclude_pattern, regex=True, flags=re.IGNORECASE)]
    pool = pool[pool["step_text"].str.strip().str.len() >= min_chars]
    pool = pool.assign(has_category=pool[category].fillna(0).astype(int) == 1)
    return pool[["solution_id", "question_id", "step_index", "step_text", "has_category"]]


def perturb_solution(row, own_steps, donors, k, rng):
    """Returns (treatment_insertions, control_insertions, meta)."""
    boundaries = step_boundaries(row["solution_text"], own_steps)
    treat_pool = donors[donors["has_category"]]
    control_pool = donors[~donors["has_category"]]
    n = min(k, len(treat_pool), len(control_pool)) if boundaries else 0
    if n == 0:
        return [], [], {"n_inserted": 0}

    positions = sorted(rng.choice(boundaries, size=n, replace=True).tolist())
    treat = treat_pool.iloc[rng.choice(len(treat_pool), size=n, replace=False)]
    control = control_pool.iloc[rng.choice(len(control_pool), size=n, replace=False)]
    meta = {
        "n_inserted": n,
        "insert_offsets": positions,
        "treatment_steps": [f"{s}:{i}" for s, i in zip(treat["solution_id"], treat["step_index"])],
        "control_steps": [f"{s}:{i}" for s, i in zip(control["solution_id"], control["step_index"])],
        "treatment_chars": int(treat["step_text"].str.len().sum()),
        "control_chars": int(control["step_text"].str.len().sum()),
    }
    return list(zip(positions, treat["step_text"])), list(zip(positions, control["step_text"])), meta


def render_example(text, insertions):
    marked = [(offset, f"> **[INSERTED]** {step.strip()}") for offset, step in insertions]
    return insert_at(text, marked)


def run(cfg):
    data, ins = cfg["data"], cfg["insert"]
    category, k = ins["category"], int(ins["k"])
    question_ids = load_question_ids(data["question_ids"])
    solutions = read_csv(data["solutions"])
    solutions = solutions[solutions["question_id"].isin(question_ids)].reset_index(drop=True)
    if data.get("limit"):
        solutions = solutions[solutions["question_id"].isin(question_ids[: int(data["limit"])])]

    steps = read_csv(cfg["step_labels"])
    if category not in steps.columns:
        raise ValueError(f"Category column {category!r} not in {cfg['step_labels']}")
    steps = steps[steps["solution_id"].isin(solutions["solution_id"])]
    steps = steps.merge(solutions[["solution_id", "question_id"]], on="solution_id")
    pool = build_donor_pool(steps, category, ins.get("exclude_pattern"), int(ins.get("min_chars", 0)), ins.get("exclude_first_last", True))
    steps_by_solution = {sid: g.sort_values("step_index")["step_text"].tolist() for sid, g in steps.groupby("solution_id")}
    pool_by_question = dict(tuple(pool.groupby("question_id")))

    strip = cfg.get("strip_final_answer", True)
    finish = strip_final_answer if strip else (lambda text: text)
    seed = int(cfg.get("seed", 42))
    rows = {"baseline": [], "treatment": [], "control": []}
    examples = []
    for _, row in solutions.iterrows():
        rng = np.random.default_rng([seed, int(row["solution_id"])])
        donors = pool_by_question.get(row["question_id"], pool.iloc[:0])
        donors = donors[donors["solution_id"] != row["solution_id"]]
        treat_ins, control_ins, meta = perturb_solution(row, steps_by_solution.get(row["solution_id"], []), donors, k, rng)

        base = row.to_dict()
        rows["baseline"].append({**base, "solution_text": finish(row["solution_text"]), **meta})
        if meta["n_inserted"] == 0 and cfg.get("drop_unperturbed", True):
            continue
        rows["treatment"].append({**base, "solution_text": finish(insert_at(row["solution_text"], treat_ins)), **meta})
        rows["control"].append({**base, "solution_text": finish(insert_at(row["solution_text"], control_ins)), **meta})
        if len(examples) < int(cfg.get("n_examples", 0)):
            examples.append((row, treat_ins, control_ins))

    for name, records in rows.items():
        df = pd.DataFrame(records)
        df.to_csv(ensure_parent(cfg["output"][name]), index=False)
        print(f"{name}: {len(df)} solutions -> {cfg['output'][name]}")
    n = pd.DataFrame(rows["baseline"])["n_inserted"]
    print(f"insertions per solution: {n.value_counts().sort_index().to_dict()}")

    for row, treat_ins, control_ins in examples:
        md = (
            f"# Solution {row['solution_id']} (question {row['question_id']})\n\n"
            f"## Treatment (+{category})\n\n{finish(render_example(row['solution_text'], treat_ins))}\n\n"
            f"## Control\n\n{finish(render_example(row['solution_text'], control_ins))}\n"
        )
        write_solution_md(md, f"{cfg.get('examples_dir', 'insert_steps')}/sol_{row['solution_id']}.md")
