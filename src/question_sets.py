"""Question sets from per-question solution-similarity scores (exp_003 output).

Task `data.similarity_question_sets`: the `n` questions with the LOWEST and the `n` with the HIGHEST mean pairwise
embedding similarity of their solutions (only questions with exactly `num_solutions` solutions). Writes one CSV with
question_id, avg_similarity, similarity_group ("least" / "most") and similarity_rank (0 = least similar overall);
judges read its question_id column via `data.question_ids`.
"""

import pandas as pd

from src.data import read_csv
from src.utils import ensure_parent


def run(cfg):
    sel = cfg["select"]
    n = int(sel["n_per_group"])
    scores = read_csv(sel["scores"])
    if sel.get("num_solutions"):
        scores = scores[scores["num_solutions"] == int(sel["num_solutions"])]
    scores = scores.sort_values(["avg_similarity", "question_id"]).reset_index(drop=True)
    scores["similarity_rank"] = range(len(scores))
    if 2 * n > len(scores):
        raise ValueError(f"{2 * n} questions requested, only {len(scores)} available")
    least = scores.head(n).assign(similarity_group="least")
    most = scores.tail(n).assign(similarity_group="most")
    out = pd.concat([least, most])[["question_id", "avg_similarity", "similarity_group", "similarity_rank"]]
    out.to_csv(ensure_parent(cfg["output"]["question_set"]), index=False)
    for name, g in [("least", least), ("most", most)]:
        print(f"{name}: {len(g)} questions, avg_similarity {g['avg_similarity'].min():.4f} - {g['avg_similarity'].max():.4f}")
    print(f"-> {cfg['output']['question_set']}")
