"""Split solutions with src.steps.split_solution_into_parts and write N random steps to outputs/splitTest/.

Each step goes to its own Markdown file (sol_<solution_id>_step_<k>.md) for manual inspection of the splitter.

Run from the project root:
    python notebooks/write_split_test.py [--n 100] [--seed 0] [--out outputs/splitTest]
"""

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.steps import split_solution_into_parts  # noqa: E402
from src.utils import write_solution_md  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="number of steps to write")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--solutions", default="data/processed/solutions.csv")
    parser.add_argument("--out", default="outputs/splitTest")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    solutions = pd.read_csv(ROOT / args.solutions)
    out_dir = ROOT / args.out

    # Split solutions in random order until there are enough steps to sample from,
    # then take N steps spread over many solutions (at most 2 per solution).
    order = list(range(len(solutions)))
    rng.shuffle(order)
    candidates = []
    for idx in order:
        row = solutions.iloc[idx]
        parts = split_solution_into_parts(str(row["solution_text"]))
        if not parts:
            continue
        for k in rng.sample(range(len(parts)), min(2, len(parts))):
            candidates.append((row, k, len(parts), parts[k]))
        if len(candidates) >= args.n:
            break
    chosen = candidates[: args.n]

    for row, k, n_parts, step in chosen:
        md = (
            f"# Solution {row['solution_id']} — step {k + 1}/{n_parts}\n\n"
            f"- question_id: {row['question_id']}\n"
            f"- solution_type: {row['solution_type']}\n"
            f"- length: {len(step)} chars\n\n"
            f"---\n\n{step}\n"
        )
        write_solution_md(md, f"sol_{row['solution_id']}_step_{k + 1}.md", base_dir=out_dir)

    print(f"Wrote {len(chosen)} steps to {out_dir}")


if __name__ == "__main__":
    main()
