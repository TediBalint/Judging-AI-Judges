import pandas as pd
from utils import classify_step, classify_step_multi
from time import perf_counter
import os

MODEL_NAME = "qwen3.8:27b"
SOLUTION_FEATURE_FILE = "qwen27B_solution_features.csv"
STEP_OUTPUT_FILE = "qwen27B_classified_steps.csv"

OUTPUT_DIR = "../data/data500"
BATCH_SIZE = 50

# os.makedirs(OUTPUT_DIR, exist_ok=True)

STEP_OUTPUT_PATH = os.path.join(OUTPUT_DIR, STEP_OUTPUT_FILE)
SOLUTION_OUTPUT_PATH = os.path.join(OUTPUT_DIR, SOLUTION_FEATURE_FILE)

categories = ["construction", "definition", "reduction", "observation", "algebraic_manipulation", "logical_implication", "theorem_application", "bounding_inequality", "formalization", "assumption", "base_case"]

steps_df = pd.read_csv("../data/final/steps.csv")
questions_df = pd.read_csv("../data/final/questions.csv")
solutions_df = pd.read_csv("../data/final/solutions.csv")
question_ids_df = pd.read_csv("../data/final/questions_to_judge.csv")["question_id"].dropna()
t1 = perf_counter()

print("Starting LLM prediction")


def classify_n_questions_pipeline(questions_df, solutions_df, steps_df, n):
    sampled_questions = questions_df.loc[questions_df.index < n]
    sampled_q_ids = sampled_questions["question_id"].tolist()
    target_solutions = solutions_df[solutions_df["question_id"].isin(sampled_q_ids)]
    target_sol_ids = target_solutions["solution_id"].tolist()
    target_steps = steps_df[steps_df["solution_id"].isin(target_sol_ids)].copy()

    predictions = []
    for _, row in target_steps.iterrows():
        step_text = row["step_text"]
        prediction = classify_step(step_text, categories, MODEL_NAME)
        predictions.append(prediction)

    target_steps["prediction"] = predictions
    target_steps.to_csv(f"data/llm_gendata/{STEP_OUTPUT_FILE}", index=False)
    category_counts = target_steps.groupby(["solution_id", "prediction"]).size().unstack(fill_value=0)
    for cat in categories:
        if cat not in category_counts.columns:
            category_counts[cat] = 0

    category_counts = category_counts[categories]
    category_counts = category_counts.reset_index()
    enriched_solutions_df = target_solutions.merge(category_counts, on="solution_id", how="left")
    enriched_solutions_df[categories] = enriched_solutions_df[categories].fillna(0).astype(int)
    return target_steps, enriched_solutions_df


def classify_all_questions_pipeline(solutions_df, steps_df, question_ids, batch_size):
    target_solutions = solutions_df[solutions_df["question_id"].isin(question_ids)].copy()
    target_sol_ids = target_solutions["solution_id"].tolist()
    target_steps = steps_df[steps_df["solution_id"].isin(target_sol_ids)].copy()
    target_steps["prediction"] = None

    if os.path.exists(STEP_OUTPUT_PATH):
        saved_steps = pd.read_csv(STEP_OUTPUT_PATH)
        saved_steps = saved_steps.dropna(subset=["prediction"])
        saved_predictions = saved_steps.set_index(["solution_id", "step_index"])["prediction"]
        target_steps = target_steps.set_index(["solution_id", "step_index"])
        target_steps.update(saved_predictions.rename("prediction"))
        target_steps = target_steps.reset_index()

    pending_indices = target_steps.index[target_steps["prediction"].isna()].tolist()

    total_pending = len(pending_indices)
    total_steps = len(target_steps)

    print(f"Total steps: {total_steps}")
    print(f"Already classified: {total_steps - total_pending}")
    print(f"Remaining steps: {total_pending}")

    for batch_start in range(0, total_pending, batch_size):
        batch_indices = pending_indices[batch_start : batch_start + batch_size]
        for idx in batch_indices:
            row = target_steps.loc[idx]
            prediction = classify_step_multi(row["step_text"], categories, MODEL_NAME)
            target_steps.at[idx, "prediction"] = ",".join(prediction)
        target_steps.to_csv(STEP_OUTPUT_PATH, index=False)
        print(f"Saved {min(batch_start + batch_size, total_pending)}" f"/{total_pending} newly classified steps")

    for cat in categories:
        target_steps[cat] = target_steps["prediction"].apply(lambda pred: int(cat in [label.strip() for label in str(pred).split(",")]) if pd.notna(pred) else 0)
    category_counts = target_steps.groupby("solution_id")[categories].sum().reset_index()
    enriched_solutions_df = target_solutions.merge(category_counts, on="solution_id", how="left")
    enriched_solutions_df[categories] = enriched_solutions_df[categories].fillna(0).astype(int)
    enriched_solutions_df.to_csv(SOLUTION_OUTPUT_PATH, index=False)
    return target_steps, enriched_solutions_df


target_steps, solution_features = classify_all_questions_pipeline(solutions_df, steps_df, question_ids_df, batch_size=BATCH_SIZE)
solution_features.to_csv(SOLUTION_OUTPUT_PATH, index=False)
target_steps.to_csv(STEP_OUTPUT_PATH, index=False)
