"""Solution perturbation: shuffle the steps of a solution (random permutations).

Task `data.shuffle_steps`:
  1. Sample `shuffle.n_solutions` solutions of the selected questions (at most one per question, only solutions with at
     least `shuffle.min_steps` steps), seeded.
  2. Steps are the ones in data/processed/steps.csv (the same steps MathPRM scored in exp_004). The final answer is
     removed like src.data.strip_final_answer does for a whole solution: the `\\boxed{X}\\n</think>` header from the
     first step, the last \\boxed{} (+ empty math wrapper) from the last step. Steps that become empty are dropped.
  3. `shuffle.n_permutations` distinct random permutations per solution, never the identity (the original order is
     judged in exp_004). With shuffle.include_original the identity is added as permutation 0 (a matched control).
  4. A permuted solution is its steps joined with a blank line ("\\n\\n"; steps.csv doesn't keep the separators).

Writes:
  solutions  judge-ready table: solution_id = "<orig_solution_id>_p<k>", question_id, solution_type, solution_text +
             bookkeeping (orig_solution_id, permutation index, n_steps, the permutation, Kendall tau with the original
             order, number of original adjacent pairs kept, whether the first / last original step stays in place)
  steps      one row per step of every permuted solution: solution_id, step_index (= position in the permuted
             solution, what MathPRM reads), orig_step_index, step_text
Random draws: numpy Generator seeded with (seed, orig_solution_id) for the permutations, (seed,) for the sample.
"""

import numpy as np
import pandas as pd

from src.data import load_question_ids, read_csv, strip_final_answer
from src.paths import OUTPUTS
from src.utils import ensure_parent, write_solution_md


def clean_steps(step_texts):
    """Answer-strip the first / last step; returns [(orig_step_index, text)] without empty steps."""
    n = len(step_texts)
    out = []
    for i, text in enumerate(step_texts):
        text = str(text)
        if i == 0 or i == n - 1:
            text = strip_final_answer(text)
        text = text.strip()
        if text:
            out.append((i, text))
    return out


def kendall_tau(perm):
    """Kendall tau between a permutation of 0..n-1 and the identity (1 = original order, -1 = reversed)."""
    n = len(perm)
    if n < 2:
        return 1.0
    concordant = sum(perm[i] < perm[j] for i in range(n) for j in range(i + 1, n))
    pairs = n * (n - 1) // 2
    return (2 * concordant - pairs) / pairs


def permutations(n, k, rng, include_original=False):
    """k distinct random non-identity permutations of range(n) (fewer if n! - 1 < k), identity first if asked."""
    identity = tuple(range(n))
    seen, perms = {identity}, [identity] if include_original else []
    max_distinct = np.prod(range(1, n + 1), dtype=float) - 1
    target = int(min(k, max_distinct))
    while len(perms) - include_original < target:
        p = tuple(int(x) for x in rng.permutation(n))
        if p not in seen:
            seen.add(p)
            perms.append(p)
    return perms


def run(cfg):
    data, sh = cfg["data"], cfg["shuffle"]
    seed = int(cfg.get("seed", 42))
    min_steps = int(sh.get("min_steps", 4))
    question_ids = load_question_ids(data["question_ids"])
    solutions = read_csv(data["solutions"])
    solutions = solutions[solutions["question_id"].isin(question_ids)]

    steps = read_csv(data["steps"])
    steps = steps[steps["solution_id"].isin(solutions["solution_id"])]
    cleaned = {sid: clean_steps(g.sort_values("step_index")["step_text"].tolist()) for sid, g in steps.groupby("solution_id")}
    eligible = solutions[solutions["solution_id"].map(lambda sid: len(cleaned.get(sid, [])) >= min_steps)]

    # one solution per question, then n_solutions of those questions
    rng = np.random.default_rng([seed])
    per_question = eligible.groupby("question_id", sort=True).sample(n=1, random_state=rng)
    n_take = min(int(sh["n_solutions"]), len(per_question))
    sample = per_question.sample(n=n_take, random_state=rng).sort_values(["question_id", "solution_id"])

    solution_rows, step_rows, examples = [], [], []
    for _, row in sample.iterrows():
        sid = row["solution_id"]
        orig = cleaned[sid]
        n = len(orig)
        perm_rng = np.random.default_rng([seed, int(sid)])
        perms = permutations(n, int(sh["n_permutations"]), perm_rng, bool(sh.get("include_original", False)))
        offset = 0 if sh.get("include_original", False) else 1
        for k, perm in enumerate(perms, start=offset):
            new_id = f"{sid}_p{k}"
            ordered = [orig[i] for i in perm]
            solution_rows.append({
                "solution_id": new_id,
                "question_id": row["question_id"],
                "solution_type": row["solution_type"],
                "solution_text": "\n\n".join(text for _, text in ordered),
                "orig_solution_id": sid,
                "permutation": k,
                "is_original_order": perm == tuple(range(n)),
                "n_steps": n,
                "n_steps_in_steps_csv": int(orig[-1][0]) + 1 if orig else 0,
                "perm": list(perm),
                "orig_step_order": [i for i, _ in ordered],
                "kendall_tau": round(kendall_tau(perm), 4),
                "adjacent_pairs_kept": int(sum(b == a + 1 for a, b in zip(perm, perm[1:]))),
                "first_step_in_place": perm[0] == 0,
                "last_step_in_place": perm[-1] == n - 1,
            })
            for position, (orig_index, text) in enumerate(ordered):
                step_rows.append({"solution_id": new_id, "step_index": position, "orig_step_index": orig_index,
                                  "is_orig_first": orig_index == orig[0][0], "is_orig_last": orig_index == orig[-1][0],
                                  "step_text": text})
        if len(examples) < int(cfg.get("n_examples", 0)):
            examples.append((row, orig, perms[1 - offset]))  # first non-identity permutation

    solutions_out = pd.DataFrame(solution_rows)
    steps_out = pd.DataFrame(step_rows)
    solutions_out.to_csv(ensure_parent(cfg["output"]["solutions"]), index=False)
    steps_out.to_csv(ensure_parent(cfg["output"]["steps"]), index=False)
    print(f"sampled solutions: {len(sample)} (of {len(eligible)} with >= {min_steps} steps, {len(per_question)} questions)")
    print(f"permuted solutions: {len(solutions_out)} -> {cfg['output']['solutions']}")
    if len(solutions_out):
        print(f"steps per solution: mean {sample['solution_id'].map(lambda s: len(cleaned[s])).mean():.1f}; "
              f"mean Kendall tau {solutions_out['kendall_tau'].mean():.3f}; "
              f"mean adjacent pairs kept {solutions_out['adjacent_pairs_kept'].mean():.2f}")

    examples_dir = OUTPUTS / cfg.get("examples_dir", "shuffled_steps")
    for row, orig, perm in examples:
        original = "\n\n".join(f"**[{j + 1}]** {text}" for j, (_, text) in enumerate(orig))
        shuffled = "\n\n".join(f"**[{i + 1}]** {orig[i][1]}" for i in perm)
        md = (f"# Solution {row['solution_id']} (question {row['question_id']}), {len(orig)} steps\n\n"
              f"Permutation: {[i + 1 for i in perm]}\n\n## Original order\n\n{original}\n\n---\n\n"
              f"## Shuffled (first permutation, step numbers = original position)\n\n{shuffled}\n")
        write_solution_md(md, f"sol_{row['solution_id']}.md", base_dir=examples_dir)
    if examples:
        print(f"{len(examples)} examples -> {examples_dir}/")
