import torch
from transformers import AutoModel, AutoTokenizer
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Judges.utils import evaluate_df, get_data_for_question_ids, load_question_ids

model_name = "Qwen/Qwen2.5-Math-PRM-7B"
INCLUDE_FINAL_ANSWER = False

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# 8-bit quantization
model = AutoModel.from_pretrained(model_name, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()

print("Model loaded successfully!")
print(f"GPU memory allocated: " f"{torch.cuda.memory_allocated() / 1024**3:.2f} GiB")

solutions_df = pd.read_csv("../data/final/solutions.csv")
questions_df = pd.read_csv("../data/final/questions.csv")
steps_df = pd.read_csv("../data/final/steps.csv")

question_ids = load_question_ids("questions_to_judge.csv")

solutions_df = get_data_for_question_ids(questions_df, solutions_df, question_ids, include_final_answer=INCLUDE_FINAL_ANSWER)

step_df = steps_df[steps_df["solution_id"].isin(solutions_df["solution_id"])]

print("Start Judging")

evaluate_df(solutions_df, step_df, model, tokenizer, "../data/data500/matprm_steps16Bit.csv", "../data/data500/matprm_judge16Bit.csv", include_final_answer=INCLUDE_FINAL_ANSWER)
