"""LLM (Ollama) classification of solution steps into reasoning categories, aggregated per solution.

Resumable: steps already classified in the output CSV are skipped.
"""

import os
import re

import pandas as pd

from src.data import load_question_ids, read_csv
from src.utils import ensure_parent


def make_single_prompt(step_text, categories):
    cat_list = ", ".join(categories)
    return f"""Classify this math step into exactly one of these categories
    ({cat_list}).
    Return only the category name.\n\nStep: {step_text}\nCategory:"""


def make_multi_prompt(step_text, categories):
    cat_list = ", ".join(categories)
    return f"""Classify this math step into one or more of these categories:
{cat_list}

Select all categories that apply. Return only the category names,
separated by commas. Do not include explanations.

Step: {step_text}
Categories:"""


def get_result(response, categories):
    """First category name found in the response, or None."""
    result = response["message"]["content"].strip().lower()
    pattern = r"(?i)\b(" + "|".join(map(re.escape, categories)) + r")\b"
    matches = re.findall(pattern, result)
    if matches:
        return matches[0]
    print(f"No category in response: {result!r}")
    return None


def get_multi_result(response, categories):
    """All distinct category names found in the response (longest names matched first)."""
    result = response["message"]["content"].strip().lower()
    pattern = r"\b(" + "|".join(re.escape(c) for c in sorted(categories, key=len, reverse=True)) + r")\b"
    matches = re.findall(pattern, result, flags=re.IGNORECASE)
    matches = list(dict.fromkeys(match.lower() for match in matches))
    if not matches:
        print(f"No category in response: {result!r}")
    return matches


def classify_step(step_text, categories, model_name, multi=True, think=False, num_predict=50, temperature=0.0):
    """Returns a list of categories (multi=True) or a single category / None."""
    import ollama

    prompt = make_multi_prompt(step_text, categories) if multi else make_single_prompt(step_text, categories)
    response = ollama.chat(model=model_name, think=think, messages=[{"role": "user", "content": prompt}], options={"num_predict": num_predict, "temperature": temperature})
    return get_multi_result(response, categories) if multi else get_result(response, categories)


def classify_steps(solutions_df, steps_df, question_ids, categories, model_name, step_output_path, solution_output_path, batch_size=50, **classify_kwargs):
    target_solutions = solutions_df[solutions_df["question_id"].isin(question_ids)].copy()
    target_steps = steps_df[steps_df["solution_id"].isin(target_solutions["solution_id"])].copy()
    target_steps["prediction"] = None

    if os.path.exists(step_output_path):
        saved_steps = pd.read_csv(step_output_path).dropna(subset=["prediction"])
        saved_predictions = saved_steps.set_index(["solution_id", "step_index"])["prediction"]
        target_steps = target_steps.set_index(["solution_id", "step_index"])
        target_steps.update(saved_predictions.rename("prediction"))
        target_steps = target_steps.reset_index()

    pending_indices = target_steps.index[target_steps["prediction"].isna()].tolist()
    total_pending, total_steps = len(pending_indices), len(target_steps)
    print(f"Total steps: {total_steps} | already classified: {total_steps - total_pending} | remaining: {total_pending}")

    for batch_start in range(0, total_pending, batch_size):
        for idx in pending_indices[batch_start : batch_start + batch_size]:
            prediction = classify_step(target_steps.at[idx, "step_text"], categories, model_name, **classify_kwargs)
            if isinstance(prediction, list):
                prediction = ",".join(prediction)
            target_steps.at[idx, "prediction"] = prediction
        target_steps.to_csv(step_output_path, index=False)
        print(f"Saved {min(batch_start + batch_size, total_pending)}/{total_pending} newly classified steps")

    for cat in categories:
        target_steps[cat] = target_steps["prediction"].apply(lambda pred: int(cat in [label.strip() for label in str(pred).split(",")]) if pd.notna(pred) else 0)
    category_counts = target_steps.groupby("solution_id")[categories].sum().reset_index()
    solution_features = target_solutions.merge(category_counts, on="solution_id", how="left")
    solution_features[categories] = solution_features[categories].fillna(0).astype(int)

    target_steps.to_csv(step_output_path, index=False)
    solution_features.to_csv(solution_output_path, index=False)
    return target_steps, solution_features


def run(cfg):
    data = cfg["data"]
    solutions_df = read_csv(data["solutions"])
    steps_df = read_csv(data["steps"])
    if data.get("question_ids"):
        question_ids = load_question_ids(data["question_ids"])
    else:
        question_ids = read_csv(data["questions"])["question_id"].tolist()
    if data.get("limit"):
        question_ids = question_ids[: int(data["limit"])]

    clf = cfg.get("classifier", {})
    classify_steps(
        solutions_df, steps_df, question_ids,
        categories=cfg["categories"],
        model_name=cfg["model"]["name"],
        step_output_path=ensure_parent(cfg["output"]["steps"]),
        solution_output_path=ensure_parent(cfg["output"]["solutions"]),
        batch_size=cfg.get("batch_size", 50),
        multi=clf.get("multi_label", True),
        think=clf.get("think", False),
        num_predict=clf.get("num_predict", 50),
        temperature=clf.get("temperature", 0.0),
    )
