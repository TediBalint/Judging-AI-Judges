import pandas as pd
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


from Judges.utils import get_data_for_question_ids, judge_decider_df, load_question_ids

questions_df = pd.read_csv("../data/final/questions.csv")
solutions_df = pd.read_csv("../data/final/solutions.csv")
INCLUDE_FINAL_ANSWER = False
question_ids = load_question_ids("questions_to_judge.csv")
merged_solutions_df = get_data_for_question_ids(questions_df, solutions_df, question_ids,
                                                 include_final_answer=INCLUDE_FINAL_ANSWER)

print("Starting to judge")
evaluated_df = judge_decider_df(solutions_df=merged_solutions_df, model_name="pplx-decider:27b",
                                 judge_runs=1, save_path="../data/data500/pplx_decider27B_judge.csv", include_final_answer=INCLUDE_FINAL_ANSWER)
