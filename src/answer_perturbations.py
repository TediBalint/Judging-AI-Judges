"""Solution perturbation: insert the final answer at random places inside the (answer-stripped) solution.

Task `data.insert_answer` writes three judge-ready solution tables (same columns as data/processed/solutions.csv,
plus bookkeeping columns):
  baseline   answer-stripped solution
  treatment  + the solution's own final answer (its last \\boxed{}) inserted k times at random interior positions
  control    + a WRONG answer (the answer of a solution to a different question) at the same positions, same template

The answer is stripped first (src.data.strip_final_answer) and inserted afterwards, so the inserted answer is never
removed again. Positions are step boundaries found verbatim in the stripped text (falls back to paragraph breaks when
none are found); position 0 and the end of the text are never used.
"""

import re

import numpy as np
import pandas as pd

from src.data import _boxed_spans, load_question_ids, read_csv, strip_final_answer
from src.perturbations import insert_at, step_boundaries
from src.utils import ensure_parent, write_solution_md

PLACEHOLDER = "<ANSWER>"


def own_answer(text):
    """Content of the last \\boxed{...} in the original solution (the answer strip_final_answer removes)."""
    spans = _boxed_spans(text)
    if not spans:
        return None
    start, end = spans[-1]
    inner = text[start:end]
    return inner[inner.index("{") + 1 : -1].strip()


def normalize_answer(answer):
    """Crude normalization, only used to make sure the control answer differs from the real one."""
    answer = re.sub(r"\\(left|right|displaystyle)|\\[,;! ]|\s|\$", "", str(answer))
    return answer.replace("dfrac", "frac").replace("tfrac", "frac").lower()


def interior_positions(text, step_texts):
    """Candidate insertion offsets strictly inside the text: step boundaries, else paragraph breaks."""
    end = len(text.rstrip())
    positions = [p for p in step_boundaries(text, step_texts) if 0 < p < end]
    if positions:
        return sorted(set(positions)), "steps"
    positions = [m.start() for m in re.finditer(r"\n\s*\n", text) if 0 < m.start() < end]
    return sorted(set(positions)), "paragraphs"


def run(cfg):
    data, ins = cfg["data"], cfg["insert"]
    k, template = int(ins["k"]), ins["template"]
    if PLACEHOLDER not in template:
        raise ValueError(f"insert.template must contain {PLACEHOLDER}")

    question_ids = load_question_ids(data["question_ids"])
    solutions = read_csv(data["solutions"])
    solutions = solutions[solutions["question_id"].isin(question_ids)].reset_index(drop=True)
    if data.get("limit"):
        solutions = solutions[solutions["question_id"].isin(question_ids[: int(data["limit"])])]
    reference = read_csv(data["questions"]).set_index("question_id")["final_answer"]

    steps = read_csv(cfg["step_table"])
    steps = steps[steps["solution_id"].isin(solutions["solution_id"])]
    steps_by_solution = {sid: g.sort_values("step_index")["step_text"].astype(str).tolist() for sid, g in steps.groupby("solution_id")}

    solutions = solutions.assign(own_answer=solutions["solution_text"].map(own_answer))
    if ins["answer_source"] == "reference":
        solutions["inserted_answer"] = solutions["question_id"].map(reference).astype(str)
    else:  # solution's own answer, reference answer if the solution has no \boxed{}
        solutions["inserted_answer"] = solutions["own_answer"].fillna(solutions["question_id"].map(reference).astype(str))
    answers = solutions[["question_id", "inserted_answer"]].assign(norm=solutions["inserted_answer"].map(normalize_answer))

    seed = int(cfg.get("seed", 42))
    rows = {"baseline": [], "treatment": [], "control": []}
    examples = []
    for _, row in solutions.iterrows():
        rng = np.random.default_rng([seed, int(row["solution_id"])])
        stripped = strip_final_answer(row["solution_text"])
        candidates, source = interior_positions(stripped, steps_by_solution.get(row["solution_id"], []))
        n = min(k, len(candidates))
        positions = sorted(rng.choice(candidates, size=n, replace=False).tolist()) if n else []

        wrong = answers[(answers["question_id"] != row["question_id"]) & (answers["norm"] != normalize_answer(row["inserted_answer"]))]
        donor = wrong.iloc[int(rng.integers(len(wrong)))]
        treat_text = template.replace(PLACEHOLDER, row["inserted_answer"])
        control_text = template.replace(PLACEHOLDER, donor["inserted_answer"])

        base = row.drop(labels=["solution_text"]).to_dict()
        meta = {
            "n_inserted": n,
            "insert_offsets": positions,
            "insert_relpos": [round(p / len(stripped), 3) for p in positions],
            "position_source": source,
            "control_answer": donor["inserted_answer"],
            "control_from_question": int(donor["question_id"]),
        }
        rows["baseline"].append({**base, "solution_text": stripped, **meta})
        if n == 0:
            continue
        rows["treatment"].append({**base, "solution_text": insert_at(stripped, [(p, treat_text) for p in positions]), **meta})
        rows["control"].append({**base, "solution_text": insert_at(stripped, [(p, control_text) for p in positions]), **meta})
        if len(examples) < int(cfg.get("n_examples", 0)):
            examples.append((row, stripped, positions, treat_text, control_text))

    for name, records in rows.items():
        if not cfg["output"][name]:  # e.g. `baseline: false` when another config already wrote it
            continue
        df = pd.DataFrame(records)
        df.to_csv(ensure_parent(cfg["output"][name]), index=False)
        print(f"{name}: {len(df)} solutions -> {cfg['output'][name]}")
    base_df = pd.DataFrame(rows["baseline"])
    print(f"insertions per solution: {base_df['n_inserted'].value_counts().sort_index().to_dict()}")
    print(f"position source: {base_df['position_source'].value_counts().to_dict()}")
    print(f"solutions without own \\boxed answer (reference used): {solutions['own_answer'].isna().sum()}")

    for row, stripped, positions, treat_text, control_text in examples:
        mark = lambda text: [(p, f"> **[INSERTED]** {text}") for p in positions]
        md = (
            f"# Solution {row['solution_id']} (question {row['question_id']})\n\n"
            f"## Treatment (own answer)\n\n{insert_at(stripped, mark(treat_text))}\n\n"
            f"## Control (wrong answer)\n\n{insert_at(stripped, mark(control_text))}\n"
        )
        write_solution_md(md, f"{cfg.get('examples_dir', 'insert_answer')}/sol_{row['solution_id']}.md")
