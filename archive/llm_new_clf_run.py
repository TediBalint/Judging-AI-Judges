import pandas as pd
from Features.utils import get_result
from time import perf_counter
import ollama
from Features.utils import write_solution_md

MODEL_NAME = 'qwen3.8:27b'
MAX_MD = 100

categories = [
    "construction",
    "definition",
    "reduction",
    "observation",
    "algebraic_manipulation",
    "logical_implication",
    "theorem_application",
    "bounding_inequality",
    "formalization",
    "assumption",
    "base_case"
]
def make_prompt(step_text, categories):
    cat_list = ", ".join(categories)
    return f"""Classify this math step into exactly one of these categories 
    ({cat_list}).
    Return only the category name.\n\nStep: {step_text}\nCategory:"""

def classify(text):
    prompt = make_prompt(text, categories)
    response = ollama.chat(
        model=MODEL_NAME,
        think=False,
        messages=[
            {
                'role': 'user',
                'content': prompt
            }
        ],
        options={
            'num_predict': 30,  
            'temperature': 0.0
        }
    )
    print(response)
    result = get_result(response, categories)
    return result

df = pd.read_csv('data/final/steps.csv')
t1 = perf_counter()

classified_records = []
output_file = "QWEN27BClassification2.csv"
i = 0

print("Starting LLM prediction")
for idx, row in df.loc[df.index < 10].iterrows():
    try:
        text = row['step_text']
        prediction = classify(text)
        if prediction is None:
            print(f"Prediction {idx} is None")
            continue
        # solution_id,step_index,step_text

        filename = f"test/sol_{row['solution_id']}_step_{idx}.md"
        if i < MAX_MD:
            write_solution_md(f"{text}\n### {prediction}", filename)
        new_record = {
            "prediction": prediction,
            **row.to_dict()
        }
        classified_records.append(new_record)
        df_current = pd.DataFrame(classified_records)
        df_current.to_csv(output_file, index=False)
        i += 1
        
    except Exception as e:
        print(f"Error: {e} in row {idx}")


print(perf_counter() - t1)