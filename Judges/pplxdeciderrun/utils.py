"""Compatibility imports for the consolidated judge utilities."""

from Judges.utils import evaluate_with_decider, get_data, judge_decider_df, parse_decider_response

judge_df = judge_decider_df

__all__ = ["evaluate_with_decider", "get_data", "judge_decider_df", "judge_df", "parse_decider_response"]
