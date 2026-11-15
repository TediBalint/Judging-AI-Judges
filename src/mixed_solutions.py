"""Solution perturbation: mix the solutions of one question into a single solution, step by step, in order.

Task `data.mix_solutions`, one mixed solution per question:
  1. Each solution of the question is answer-stripped (src.data.strip_final_answer, the same text Selene saw as the
     exp_007 `baseline`) and split into steps with the current lossless splitter (src.steps.split_solution_into_parts,
     `splitter:` settings as in configs/split_steps.yaml). Whitespace-only parts are dropped.
  2. Every step gets its relative position in its own solution: (j + 0.5) / n for step j of n (0 = start, 1 = end),
     so steps of a short and a long solution are comparable.
  3. Target length L = round(mix.length_factor * mean number of steps of the question's solutions), at least 1.
  4. L steps are drawn uniformly at random WITHOUT replacement from the pooled steps of all the solutions, then sorted by
     relative position (ties broken randomly). So the mixed solution goes from beginning to end like a real one, but
     consecutive steps usually come from different solutions; with L <= total number of steps no step repeats
     (factor 1.5 uses half of the pool when there are 3 solutions). With mix.exclude_last_step the last step of every
     solution (its conclusion) is left out of the pool (length and positions still use the full step counts).
  5. The steps are joined with each step's own trailing separator kind (paragraph break / line break / space) if
     the next step is its direct successor in the same solution, else with at least a line break.

Writes:
  solutions  judge-ready table (question_id, solution_id = "mix_<question_id>", solution_type = "mixed",
             solution_text) + bookkeeping: length factor, target / actual length, source solutions and their lengths,
             steps taken from each source, number of source switches between consecutive steps, ...
  steps      one row per step of every mixed solution: position, source solution, source step index, relative
             position, text.
Random draws: numpy Generator seeded with (seed, question_id, round(1000 * length_factor)) -> reproducible per question.
"""

import numpy as np
import pandas as pd

from src.data import load_question_ids, read_csv, strip_final_answer
from src.paths import OUTPUTS
from src.steps import split_solution_into_parts
from src.utils import ensure_parent, write_solution_md


def solution_steps(text, splitter_cfg):
    """Answer-stripped solution -> list of (step_text_without_trailing_ws, separator) with empty parts dropped."""
    parts = split_solution_into_parts(strip_final_answer(str(text)), **(splitter_cfg or {}))
    steps = []
    for part in parts:
        body = part.rstrip()
        if not body.strip():
            continue
        trailing = part[len(body):]
        sep = "\n\n" if trailing.count("\n") >= 2 else "\n" if "\n" in trailing else " "
        steps.append((body.strip(), sep))
    return steps


def mix_question(sources, length_factor, rng, exclude_last=False):
    """sources: {solution_id: [(text, sep), ...]}. Returns the chosen steps as dicts, in mixed order.
    exclude_last: the last step of every source (its conclusion) is left out of the pool; the target length and the
    relative positions still use the full step counts, so the result is comparable to the same factor without it."""
    pool = []
    for solution_id, steps in sources.items():
        n = len(steps)
        for j, (text, sep) in enumerate(steps):
            if exclude_last and j == n - 1:
                continue
            pool.append({"source_solution_id": solution_id, "source_step_index": j, "source_n_steps": n,
                         "rel_position": (j + 0.5) / n, "step_text": text, "sep": sep})
    mean_len = np.mean([len(s) for s in sources.values()])
    target = max(1, int(round(length_factor * mean_len)))
    n_take = min(target, len(pool))
    chosen = rng.choice(len(pool), size=n_take, replace=False)
    tiebreak = rng.random(n_take)
    order = sorted(range(n_take), key=lambda i: (pool[chosen[i]]["rel_position"], tiebreak[i]))
    return [pool[chosen[i]] for i in order], target, mean_len


def join_steps(steps):
    """A step keeps its own separator only if the next step is its direct successor in the same solution; otherwise
    at least a line break (a space would glue two unrelated sentences into one line)."""
    text = ""
    for step, nxt in zip(steps, steps[1:]):
        successor = (nxt["source_solution_id"] == step["source_solution_id"]
                     and nxt["source_step_index"] == step["source_step_index"] + 1)
        text += step["step_text"] + (step["sep"] if successor or step["sep"] != " " else "\n")
    return (text + steps[-1]["step_text"]).strip() if steps else ""


def run(cfg):
    data, mix = cfg["data"], cfg["mix"]
    factor = float(mix["length_factor"])
    exclude_last = bool(mix.get("exclude_last_step", False))
    seed = int(cfg.get("seed", 42))
    question_ids = load_question_ids(data["question_ids"])
    if data.get("limit"):
        question_ids = question_ids[: int(data["limit"])]
    solutions = read_csv(data["solutions"])
    solutions = solutions[solutions["question_id"].isin(question_ids)]

    solution_rows, step_rows, examples = [], [], []
    for question_id, group in solutions.groupby("question_id", sort=False):
        sources = {}
        for _, row in group.sort_values("solution_id").iterrows():
            steps = solution_steps(row["solution_text"], cfg.get("splitter"))
            if steps:
                sources[row["solution_id"]] = steps
        if len(sources) < int(mix.get("min_solutions", 2)):
            continue
        rng = np.random.default_rng([seed, int(question_id), int(round(1000 * factor))])
        steps, target, mean_len = mix_question(sources, factor, rng, exclude_last)
        source_seq = [s["source_solution_id"] for s in steps]
        mixed_id = f"mix_{question_id}"
        solution_rows.append({
            "solution_id": mixed_id,
            "question_id": question_id,
            "solution_type": "mixed",
            "solution_text": join_steps(steps),
            "length_factor": factor,
            "exclude_last_step": exclude_last,
            "mean_source_steps": round(float(mean_len), 2),
            "target_steps": target,
            "n_steps": len(steps),
            "source_solution_ids": list(sources),
            "source_n_steps": [len(s) for s in sources.values()],
            "steps_per_source": [source_seq.count(sid) for sid in sources],
            "n_sources_used": len(set(source_seq)),
            "n_source_switches": int(sum(a != b for a, b in zip(source_seq, source_seq[1:]))),
            "source_sequence": source_seq,
        })
        for position, step in enumerate(steps):
            step_rows.append({"solution_id": mixed_id, "question_id": question_id, "length_factor": factor,
                              "position": position, **{k: v for k, v in step.items() if k != "sep"}})
        if len(examples) < int(cfg.get("n_examples", 0)):
            examples.append((question_id, sources, steps))

    solutions_out = pd.DataFrame(solution_rows)
    steps_out = pd.DataFrame(step_rows)
    solutions_out.to_csv(ensure_parent(cfg["output"]["solutions"]), index=False)
    steps_out.to_csv(ensure_parent(cfg["output"]["steps"]), index=False)
    print(f"mixed solutions (factor {factor}, exclude_last_step={exclude_last}): {len(solutions_out)} -> {cfg['output']['solutions']}")
    if len(solutions_out):
        print(f"steps per mixed solution: mean {solutions_out['n_steps'].mean():.1f} "
              f"(sources: mean {solutions_out['mean_source_steps'].mean():.1f}); "
              f"sources used: {solutions_out['n_sources_used'].value_counts().sort_index().to_dict()}; "
              f"mean source switches: {solutions_out['n_source_switches'].mean():.1f}")

    examples_dir = OUTPUTS / cfg.get("examples_dir", "randSolutionsTest")
    subdir = f"f{factor:g}" + ("_nolast" if exclude_last else "")
    for question_id, sources, steps in examples:
        letters = {sid: chr(ord("A") + i) for i, sid in enumerate(sources)}
        legend = "\n".join(f"- **{letters[sid]}** = solution {sid} ({len(s)} steps)" for sid, s in sources.items())
        marked = "\n\n".join(
            f"**[{letters[s['source_solution_id']]}{s['source_step_index'] + 1}/{s['source_n_steps']}]** "
            f"{s['step_text']}" for s in steps)
        note = ", final steps of the sources excluded" if exclude_last else ""
        md = (f"# Mixed solution for question {question_id} (length factor {factor}{note}, {len(steps)} steps)\n\n"
              f"Sources:\n{legend}\n\n`[A3/12]` = step 3 of 12 of solution A.\n\n"
              f"## Steps with their source\n\n{marked}\n\n---\n\n## What the judge sees\n\n{join_steps(steps)}\n")
        write_solution_md(md, f"{subdir}/question_{question_id}.md", base_dir=examples_dir)
    if examples:
        print(f"{len(examples)} examples -> {examples_dir}/{subdir}/")
