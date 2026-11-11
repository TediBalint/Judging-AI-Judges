import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

print("Loaded packages")
# MODEL_NAME = "zeroentropy/zembed-1-embedding"
# MODEL_NAME = "BAAI/bge-m3"
MODEL_NAME = "voyageai/voyage-4-nano"
# MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
N = 5000
BATCH_SIZE = 128

questions_df = pd.read_csv('data/final/questions.csv')
solutions_df = pd.read_csv('data/final/solutions.csv')
solutions_df = solutions_df.loc[solutions_df['question_id'].isin(questions_df['question_id'])]
df = pd.merge(solutions_df, questions_df[["question_id", "question"]], on="question_id", how="left")
df = df.dropna(subset=["solution_id", "question_id", "solution_text"]).copy()
df["solution_text"] = df["solution_text"].astype(str)
df = df.reset_index(drop=True)

print("Started loading model")
model = SentenceTransformer(
    MODEL_NAME,
    trust_remote_code=True,
    device='cuda',
    model_kwargs={"torch_dtype": "bfloat16"},

)
print("Starting embedding")
embeddings = model.encode(
    df["solution_text"].tolist(),
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)
print("Finished embedding")

question_scores = []

for question_id, group in df.groupby("question_id", sort=False):
    indices = group.index.to_numpy()
    if len(indices) < 2:
        continue

    group_embeddings = embeddings[indices]
    similarities = group_embeddings @ group_embeddings.T
    i, j = np.triu_indices(len(indices), k=1)
    avg_similarity = similarities[i, j].mean()
    question_scores.append({
        "question_id": question_id,
        "avg_similarity": float(avg_similarity),
        "num_solutions": len(indices),
    })

scores_df = pd.DataFrame(question_scores)
top_questions = scores_df.nsmallest(N, "avg_similarity")
top_questions.to_csv("data/least_similar_voyagenano.csv", index=False)
scores_df.to_csv("data/scores_vayagenano.csv", index=False)