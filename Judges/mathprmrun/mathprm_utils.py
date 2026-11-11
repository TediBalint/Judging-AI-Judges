"""Compatibility imports for the consolidated judge utilities."""

from Judges.utils import evaluate_df, evaluate_steps, get_data as _get_data, make_step_rewards

evaluate = evaluate_steps


def get_data(questions_df, solutions_df, steps_df, n):
    """Preserve the original PRM helper return shape for existing callers."""
    solutions = _get_data(questions_df, solutions_df, n)
    steps = steps_df[steps_df["solution_id"].isin(solutions["solution_id"])]
    return solutions, steps


__all__ = ["evaluate", "evaluate_df", "evaluate_steps", "get_data", "make_step_rewards"]
