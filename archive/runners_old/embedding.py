import argparse
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def parse_args():
    parser = argparse.ArgumentParser(description="Compute text embedding similarities across problem solutions.")
    parser.add_argument("--model_name", type=str, default="voyageai/voyage-4-nano", help="HuggingFace model name/path for SentenceTransformer")
    parser.add_argument("--top_questions_file_name", type=str, default=None, help="Path to save top N least similar questions/pairs. If omitted, file is not written.")
    parser.add_argument("--scores_file_name", type=str, default=None, help="Path to save all computed scores. If omitted, file is not written.")
    parser.add_argument("--is_random", action="store_true", help="If set, samples random solution pairs across different problems instead of grouping by problem.")
    parser.add_argument("-N", type=int, default=5000, help="Number of top least-similar items to extract (default: 5000).")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for embedding generation (default: 128).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed when --is_random is used (default: 42).")
    return parser.parse_args()


def main():
    args = parse_args()

    print("Loaded packages")

    # Load and clean datasets
    questions_df = pd.read_csv("data/final/questions.csv")
    solutions_df = pd.read_csv("data/final/solutions.csv")

    solutions_df = solutions_df.loc[solutions_df["question_id"].isin(questions_df["question_id"])]
    df = pd.merge(solutions_df, questions_df[["question_id", "question"]], on="question_id", how="left")
    df = df.dropna(subset=["solution_id", "question_id", "solution_text"]).copy()
    df["solution_text"] = df["solution_text"].astype(str)
    df = df.reset_index(drop=True)

    print(f"Starting to load model: {args.model_name}")
    model = SentenceTransformer(args.model_name, trust_remote_code=True, device="cuda", model_kwargs={"torch_dtype": "bfloat16"})

    if not args.is_random:
        # 1. Sample up to N questions first
        valid_question_ids = df.groupby("question_id").filter(lambda group: len(group) >= 2)["question_id"].unique()

        np.random.seed(args.seed)
        if len(valid_question_ids) > args.N:
            sampled_qids = np.random.choice(valid_question_ids, size=args.N, replace=False)
        else:
            sampled_qids = valid_question_ids

        # Filter dataset to only sampled questions
        df_sampled = df[df["question_id"].isin(sampled_qids)].copy()
        df_sampled = df_sampled.reset_index(drop=True)

        print(f"Encoding solutions for {len(sampled_qids)} sampled questions ({len(df_sampled)} solutions)...")
        embeddings = model.encode(df_sampled["solution_text"].tolist(), batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)

        # Compute intra-question similarity per sampled question
        question_scores = []
        for question_id, group in df_sampled.groupby("question_id", sort=False):
            indices = group.index.to_numpy()
            group_embeddings = embeddings[indices]

            similarities = group_embeddings @ group_embeddings.T
            i, j = np.triu_indices(len(indices), k=1)
            avg_similarity = similarities[i, j].mean()

            question_scores.append({"question_id": question_id, "avg_similarity": float(avg_similarity), "num_solutions": len(indices)})

        scores_df = pd.DataFrame(question_scores)
        sim_col = "avg_similarity"

    else:
        # 2. Random mode: Sample N pairs of solution indices first
        np.random.seed(args.seed)
        num_solutions = len(df)

        # Generate random distinct index pairs
        idx1 = np.random.randint(0, num_solutions, size=args.N)
        idx2 = np.random.randint(0, num_solutions, size=args.N)

        # Ensure no solution is paired with itself
        same_mask = idx1 == idx2
        while same_mask.any():
            idx2[same_mask] = np.random.randint(0, num_solutions, size=same_mask.sum())
            same_mask = idx1 == idx2

        # Extract unique text prompts to avoid redundant encoding
        unique_indices, inverse_map = np.unique(np.concatenate([idx1, idx2]), return_inverse=True)

        print(f"Encoding {len(unique_indices)} unique text solutions for {args.N} sampled pairs...")
        unique_embeddings = model.encode(df.loc[unique_indices, "solution_text"].tolist(), batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)

        # Map embeddings back to their pair slots
        n_unique = len(idx1)
        emb1 = unique_embeddings[inverse_map[:n_unique]]
        emb2 = unique_embeddings[inverse_map[n_unique:]]

        # Dot product for cosine similarity (since vectors are normalized)
        pair_similarities = np.einsum("ij,ij->i", emb1, emb2)

        scores_df = pd.DataFrame({"solution_id_1": df.loc[idx1, "solution_id"].values, "solution_id_2": df.loc[idx2, "solution_id"].values, "question_id_1": df.loc[idx1, "question_id"].values, "question_id_2": df.loc[idx2, "question_id"].values, "similarity": pair_similarities.astype(float)})
        sim_col = "similarity"

    # Save output dataframes if specified
    if args.top_questions_file_name:
        top_questions = scores_df.nsmallest(args.N, sim_col)
        os.makedirs(os.path.dirname(args.top_questions_file_name) or ".", exist_ok=True)
        top_questions.to_csv(args.top_questions_file_name, index=False)
        print(f"Saved top questions to {args.top_questions_file_name}")

    if args.scores_file_name:
        os.makedirs(os.path.dirname(args.scores_file_name) or ".", exist_ok=True)
        scores_df.to_csv(args.scores_file_name, index=False)
        print(f"Saved all scores to {args.scores_file_name}")


if __name__ == "__main__":
    main()
