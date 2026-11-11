"""Loading and merging the processed questions / solutions / steps tables."""

import re

import pandas as pd

from src.paths import resolve


def read_csv(path):
    return pd.read_csv(resolve(path))


def load_question_ids(path):
    return read_csv(path)["question_id"].dropna().tolist()


def merge_question_data(questions_df, solutions_df, include_final_answer):
    """Attach question text (and optionally the reference final answer) to each solution row."""
    target_solutions = solutions_df[solutions_df["question_id"].isin(questions_df["question_id"])].copy()
    columns = ["question_id", "question"]
    if include_final_answer:
        columns.append("final_answer")
    return pd.merge(target_solutions, questions_df[columns], on="question_id", how="left")


def get_data(questions_df, solutions_df, n, include_final_answer):
    """Solutions of the first `n` questions (by index)."""
    return merge_question_data(questions_df.loc[questions_df.index < n], solutions_df, include_final_answer)


def get_data_for_question_ids(questions_df, solutions_df, question_ids, include_final_answer):
    questions = questions_df.loc[questions_df["question_id"].isin(question_ids)]
    return merge_question_data(questions, solutions_df, include_final_answer)


def load_solutions(data_cfg, include_final_answer):
    """Build the solution table described by a config's `data:` section.

    data_cfg keys:
      questions, solutions  paths to processed CSVs
      question_ids          CSV with a `question_id` column (null = all questions)
      limit                 keep only the first N solutions (null = all), handy for smoke tests
    """
    questions_df = read_csv(data_cfg["questions"])
    solutions_df = read_csv(data_cfg["solutions"])
    if data_cfg.get("question_ids"):
        question_ids = load_question_ids(data_cfg["question_ids"])
    else:
        question_ids = questions_df["question_id"].tolist()
    df = get_data_for_question_ids(questions_df, solutions_df, question_ids, include_final_answer)
    if data_cfg.get("limit"):
        df = df.head(int(data_cfg["limit"]))
    return df.reset_index(drop=True)


def remove_boxed_answer(text):
    """Remove the first and last \\boxed{...} (with nested braces) from a solution."""
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return text.strip()

    targets = [matches[0]]
    if len(matches) > 1:
        targets.append(matches[-1])

    removal_ranges = []
    for match in targets:
        brace_start = match.end() - 1
        depth = 0
        for index in range(brace_start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    removal_ranges.append((match.start(), index + 1))
                    break
    for start, end in reversed(removal_ranges):
        text = text[:start] + text[end:]

    return text.strip()
