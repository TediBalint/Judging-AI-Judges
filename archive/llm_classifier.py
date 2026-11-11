import pandas as pd
from Features.utils import load_categories, classify_step

MODEL_NAME = 'qwen3.5:4b'
FILE_NAME = 'qwen_data.csv'

df = pd.read_csv('data/steps.csv')
df = df.loc[(df['step'].str.startswith('**').notna()) & (df['step'].str.startswith('**'))].reset_index(drop=True)

categories = load_categories("categorylists/NewCatRun.md")
output = []
print("Loaded categories and df")

for _, row in df.sample(3).iterrows():
    text = row['step']
    problem_category = row['category']
    reasoning_category = classify_step(text, categories, MODEL_NAME)
    with open(FILE_NAME, "w", encoding='utf-8') as f:
        f.write(f"\{text},{problem_category}")
    output.append({'text': text, 'problem_cat': problem_category, 'reasoning_cat': reasoning_category})
    print(reasoning_category)

output = pd.DataFrame(output)
output.to_csv('test_output.csv', index=False)