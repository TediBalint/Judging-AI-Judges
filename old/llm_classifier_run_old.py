import pandas as pd
from Features.utils import load_categories, classify_step
from time import perf_counter

MODEL_NAME = 'qwen3.5:4b'
FILE_NAME = 'qwen_data.csv'

df = pd.read_csv('data/steps.csv')
df = df.loc[(df['step'].str.startswith('**').notna()) & (df['step'].str.startswith('**'))].reset_index(drop=True)

categories = load_categories("categorylists/NewCatRun.md")
output = []
print("Loaded categories and df")

t1 = perf_counter()
for _, row in df.sample(500).iterrows():
    text = row['step']
    problem_category = row['category']
    reasoning_category = classify_step(text, categories, MODEL_NAME)
    with open(f"data/{FILE_NAME}", "a", encoding='utf-8') as f:
        f.write(f"\n{text}SPACE{problem_category}SPACE{reasoning_category}")

print(perf_counter() - t1)