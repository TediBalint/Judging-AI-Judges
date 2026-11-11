import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import BitsAndBytesConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from Judges.utils import get_data_for_question_ids, judge_df, load_question_ids
import pandas as pd

T = 0.01
MAX_NEW_TOKENS = 512
JUDGE_RUNS = 1
INCLUDE_FINAL_ANSWER = False

device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
atla_model_id = "AtlaAI/Selene-1-Mini-Llama-3.1-8B"
atla_model = AutoModelForCausalLM.from_pretrained(atla_model_id, device_map="auto", quantization_config=bnb_config)
atla_tokenizer = AutoTokenizer.from_pretrained(atla_model_id)
solutions_df = pd.read_csv(ROOT / "data" / "final" / "solutions.csv")
questions_df = pd.read_csv(ROOT / "data" / "final" / "questions.csv")
question_ids = load_question_ids(ROOT / "Judges" / "questions_to_judge.csv")
solutions_df = get_data_for_question_ids(questions_df, solutions_df, question_ids, include_final_answer=INCLUDE_FINAL_ANSWER)
print("Starting judging")
judge_df(solutions_df, atla_model, atla_tokenizer, JUDGE_RUNS, T, MAX_NEW_TOKENS, device, ROOT / "data" / "data500" / "selene_judge.csv", include_final_answer=INCLUDE_FINAL_ANSWER)
