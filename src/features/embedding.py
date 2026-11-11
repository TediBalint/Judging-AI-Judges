"""Embedding similarity between solutions (SentenceTransformers).

mode: per_question  -> mean pairwise cosine similarity of the solutions of each sampled question
mode: random_pairs  -> similarity of N random solution pairs across different questions (baseline)
"""

import numpy as np
import pandas as pd

from src.data import read_csv
from src.utils import ensure_parent


def load_solution_texts(data_cfg):
    questions_df = read_csv(data_cfg["questions"])
    solutions_df = read_csv(data_cfg["solutions"])
    solutions_df = solutions_df.loc[solutions_df["question_id"].isin(questions_df["question_id"])]
    df = pd.merge(solutions_df, questions_df[["question_id", "question"]], on="question_id", how="left")
    df = df.dropna(subset=["solution_id", "question_id", "solution_text"]).copy()
    df["solution_text"] = df["solution_text"].astype(str)
    return df.reset_index(drop=True)


def encode(model, texts, batch_size):
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)


def per_question_similarity(df, model, n, batch_size, seed):
    valid_question_ids = df.groupby("question_id").filter(lambda group: len(group) >= 2)["question_id"].unique()
    np.random.seed(seed)
    sampled_qids = np.random.choice(valid_question_ids, size=n, replace=False) if len(valid_question_ids) > n else valid_question_ids

    df_sampled = df[df["question_id"].isin(sampled_qids)].reset_index(drop=True)
    print(f"Encoding solutions for {len(sampled_qids)} questions ({len(df_sampled)} solutions)...")
    embeddings = encode(model, df_sampled["solution_text"].tolist(), batch_size)

    rows = []
    for question_id, group in df_sampled.groupby("question_id", sort=False):
        indices = group.index.to_numpy()
        sims = embeddings[indices] @ embeddings[indices].T
        i, j = np.triu_indices(len(indices), k=1)
        rows.append({"question_id": question_id, "avg_similarity": float(sims[i, j].mean()), "num_solutions": len(indices)})
    return pd.DataFrame(rows), "avg_similarity"


def random_pair_similarity(df, model, n, batch_size, seed):
    np.random.seed(seed)
    num_solutions = len(df)
    idx1 = np.random.randint(0, num_solutions, size=n)
    idx2 = np.random.randint(0, num_solutions, size=n)
    same_mask = idx1 == idx2
    while same_mask.any():
        idx2[same_mask] = np.random.randint(0, num_solutions, size=same_mask.sum())
        same_mask = idx1 == idx2

    unique_indices, inverse_map = np.unique(np.concatenate([idx1, idx2]), return_inverse=True)
    print(f"Encoding {len(unique_indices)} unique solutions for {n} pairs...")
    unique_embeddings = encode(model, df.loc[unique_indices, "solution_text"].tolist(), batch_size)
    emb1 = unique_embeddings[inverse_map[:n]]
    emb2 = unique_embeddings[inverse_map[n:]]
    similarities = np.einsum("ij,ij->i", emb1, emb2)

    scores_df = pd.DataFrame({
        "solution_id_1": df.loc[idx1, "solution_id"].values,
        "solution_id_2": df.loc[idx2, "solution_id"].values,
        "question_id_1": df.loc[idx1, "question_id"].values,
        "question_id_2": df.loc[idx2, "question_id"].values,
        "similarity": similarities.astype(float),
    })
    return scores_df, "similarity"


def run(cfg):
    from sentence_transformers import SentenceTransformer

    df = load_solution_texts(cfg["data"])
    model_cfg = cfg["model"]
    print(f"Loading model: {model_cfg['name']}")
    model = SentenceTransformer(model_cfg["name"], trust_remote_code=True, device=model_cfg.get("device", "cuda"), model_kwargs={"torch_dtype": model_cfg.get("dtype", "bfloat16")})

    mode, n, batch_size, seed = cfg["mode"], int(cfg["n"]), int(cfg.get("batch_size", 128)), int(cfg.get("seed", 42))
    if mode == "per_question":
        scores_df, sim_col = per_question_similarity(df, model, n, batch_size, seed)
    elif mode == "random_pairs":
        scores_df, sim_col = random_pair_similarity(df, model, n, batch_size, seed)
    else:
        raise ValueError(f"Unknown mode {mode!r} (use per_question or random_pairs)")

    out = cfg["output"]
    if out.get("scores"):
        scores_df.to_csv(ensure_parent(out["scores"]), index=False)
        print(f"Saved all scores to {out['scores']}")
    if out.get("least_similar"):
        scores_df.nsmallest(int(cfg.get("top_n", n)), sim_col).to_csv(ensure_parent(out["least_similar"]), index=False)
        print(f"Saved least similar to {out['least_similar']}")
