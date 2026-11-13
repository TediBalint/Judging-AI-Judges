"""Solution perturbation: remove k whole steps from the (answer-stripped) solution.

Task `data.remove_steps` writes two tables:
  solutions      judge-ready solution table (same columns as data/processed/solutions.csv + bookkeeping), the
                 answer-stripped text (src.data.strip_final_answer) with k steps cut out
  removed_steps  one row per removed step: which step, where it was, its text and its step-category labels

Steps are the ones in data/processed/steps.csv, i.e. the output of src.steps.split_solution_into_parts_legacy (checked:
the splitter reproduces steps.csv exactly). A step is removable if it can be found verbatim (in order) in the stripped
text; by default the first and last step are never removed (the first one holds the answer header, the last one the
conclusion / boxed answer). Which steps are removed is a fixed random order per solution (seed, solution_id), and
the first k of that order are removed, so the removal sets are nested: k=2 removes the k=1 step plus one more.
Solutions with fewer than k removable steps lose all of them (`n_removed` < k).
"""

import re

import numpy as np
import pandas as pd

from src.data import load_question_ids, read_csv, strip_final_answer
from src.utils import ensure_parent, write_solution_md


def locate_steps(text, step_texts):
    """{step_index: (start, end)} for steps found verbatim, in order, in `text`."""
    spans, pos = {}, 0
    for index, step in enumerate(step_texts):
        step = step.strip()
        start = text.find(step, pos) if step else -1
        if start >= 0:
            spans[index] = (start, start + len(step))
            pos = start + len(step)
    return spans


def cut(text, start, end):
    """Remove text[start:end] and tidy the whitespace at the seam."""
    left, right = text[:start].rstrip(" \t"), text[end:].lstrip(" \t")
    if left.endswith("\n") or right.startswith("\n"):
        newlines = (len(left) - len(left.rstrip("\n"))) + (len(right) - len(right.lstrip("\n")))
        return left.rstrip("\n") + ("\n\n" if newlines >= 2 else "\n") + right.lstrip("\n")
    return left + (" " if left and right else "") + right


def remove_spans(text, spans):
    for start, end in sorted(spans, reverse=True):
        text = cut(text, start, end)
    return text.strip()


def index_features(chosen, removable, n_steps):
    """Where the removed steps are: raw indices plus summaries of their positions and spacing.

    Indices are step_index values of data.steps (0-based, over ALL steps of the solution, incl. the protected first and
    last step); relative position = step_index / (n_steps - 1). A "block" is a run of consecutive removed step indices.
    """
    chosen = sorted(chosen)
    rel = [round(i / max(n_steps - 1, 1), 3) for i in chosen]
    blocks = []
    for i in chosen:
        if blocks and i == blocks[-1][-1] + 1:
            blocks[-1].append(i)
        else:
            blocks.append([i])
    gaps = np.diff(chosen)
    return {
        "removed_step_indices": chosen,
        "removable_step_indices": sorted(removable),
        "removed_rel_positions": rel,
        "removed_mean_rel_position": round(float(np.mean(rel)), 3) if rel else np.nan,
        "removed_min_rel_position": min(rel) if rel else np.nan,
        "removed_max_rel_position": max(rel) if rel else np.nan,
        "n_removed_blocks": len(blocks),
        "longest_removed_block": max((len(b) for b in blocks), default=0),
        "removed_min_gap": int(gaps.min()) if len(gaps) else np.nan,
        "removed_span": chosen[-1] - chosen[0] + 1 if chosen else 0,
    }


def run(cfg):
    data, rem = cfg["data"], cfg["remove"]
    k = int(rem["k"])
    question_ids = load_question_ids(data["question_ids"])
    solutions = read_csv(data["solutions"])
    solutions = solutions[solutions["question_id"].isin(question_ids)].reset_index(drop=True)
    if data.get("limit"):
        solutions = solutions[solutions["question_id"].isin(question_ids[: int(data["limit"])])]

    steps = read_csv(data["steps"])
    steps = steps[steps["solution_id"].isin(solutions["solution_id"])]
    steps_by_solution = {sid: g.sort_values("step_index")["step_text"].astype(str).tolist() for sid, g in steps.groupby("solution_id")}
    labels = read_csv(cfg["step_labels"]).drop(columns=["step_text"]) if cfg.get("step_labels") else None

    seed = int(cfg.get("seed", 42))
    min_chars = int(rem.get("min_chars", 0))
    solution_rows, removed_rows, examples = [], [], []
    for _, row in solutions.iterrows():
        stripped = strip_final_answer(row["solution_text"])
        step_texts = steps_by_solution.get(row["solution_id"], [])
        n_steps = len(step_texts)
        spans = locate_steps(stripped, step_texts)
        protected = {0, n_steps - 1} if rem.get("exclude_first_last", True) else set()
        removable = [i for i in spans if i not in protected and len(step_texts[i].strip()) >= min_chars]

        # fixed random order per solution, independent of k -> nested removal sets across k
        order = np.random.default_rng([seed, int(row["solution_id"])]).permutation(removable).tolist()
        chosen = order[:k]
        meta = {
            "n_steps": n_steps,
            "n_removable": len(removable),
            "n_removed": len(chosen),
            "removed_chars": sum(spans[i][1] - spans[i][0] for i in chosen),
            **index_features(chosen, removable, n_steps),
        }
        if not chosen and cfg.get("drop_unperturbed", True):
            continue
        new_text = remove_spans(stripped, [spans[i] for i in chosen])
        solution_rows.append({**row.to_dict(), "solution_text": new_text, **meta})
        chosen_set = set(chosen)
        for order_index, step_index in enumerate(chosen):
            removed_rows.append({
                "solution_id": row["solution_id"],
                "question_id": row["question_id"],
                "k": k,
                "removal_order": order_index,
                "step_index": step_index,
                "removable_rank": removable.index(step_index),
                "n_steps": n_steps,
                "n_removable": len(removable),
                "rel_position": round(step_index / max(n_steps - 1, 1), 3),
                "prev_step_removed": step_index - 1 in chosen_set,
                "next_step_removed": step_index + 1 in chosen_set,
                "step_chars": len(step_texts[step_index].strip()),
                "step_text": step_texts[step_index],
            })
        if len(examples) < int(cfg.get("n_examples", 0)):
            marked = stripped
            for i in sorted(chosen, reverse=True):
                start, end = spans[i]
                marked = marked[:start] + f"~~{marked[start:end]}~~ **[REMOVED]**" + marked[end:]
            examples.append((row, marked, new_text))

    solutions_out = pd.DataFrame(solution_rows)
    removed = pd.DataFrame(removed_rows)
    if labels is not None and len(removed):
        removed = removed.merge(labels, on=["solution_id", "step_index"], how="left")
    solutions_out.to_csv(ensure_parent(cfg["output"]["solutions"]), index=False)
    removed.to_csv(ensure_parent(cfg["output"]["removed_steps"]), index=False)
    print(f"solutions: {len(solutions_out)} -> {cfg['output']['solutions']}")
    print(f"removed steps: {len(removed)} -> {cfg['output']['removed_steps']}")
    print(f"steps removed per solution: {solutions_out['n_removed'].value_counts().sort_index().to_dict()}")

    for row, marked, new_text in examples:
        md = (
            f"# Solution {row['solution_id']} (question {row['question_id']}), k = {k}\n\n"
            f"## Removed steps marked\n\n{marked}\n\n## What the judge sees\n\n{new_text}\n"
        )
        write_solution_md(md, f"{cfg.get('examples_dir', 'remove_steps')}/sol_{row['solution_id']}.md")
