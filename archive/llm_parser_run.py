import pandas as pd
import os
from time import perf_counter
from parser import parse_math_solution
import json

MODEL_NAME = 'qwen3.5:4b'
FILE_PATH = 'data/qwen_split_data.json'

df = pd.read_csv('data/SplitRunData.csv')

if not os.path.exists(FILE_PATH):
    with open(FILE_PATH, "w") as f:
        pass

t1 = perf_counter()
for idx, row in df.sample(3).iterrows():
    try:
        text = row['solution']
        problem_category = row['problem_cat']
        parsed_solution = parse_math_solution(text, MODEL_NAME)
        print(parsed_solution)
        parsed_dict = parsed_solution.model_dump()
        print(parsed_dict)
        new_record = {
            "text": text,                
            "category": problem_category, 
            "parsed_data": parsed_dict
        }
        with open(FILE_PATH, "a") as f:
            f.write(json.dumps(new_record) + "\n")
    except Exception as e:
        print(f"Erorr: {e} in row {idx}")


print(perf_counter() - t1)