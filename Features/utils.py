import ollama
import re


def get_prompt(text, selected_categories):
    categories_text = "\n".join(selected_categories)
    return f"""You are a text classification system
    Your task is to classify the text below into exactly ONE of the provided categories.
    **Formalization**: Translating problem text into mathematical notation.
    **Definition**: Introducing new variables, sets, functions, or indexing.
    **Assumption_WLOG**: Stating "Without Loss of Generality" or setting baseline constraints (e.g., a≤b≤c).
    **Base_Case**: Establishing the initial step for an induction or recursion process.
    **Auxiliary_Construction**: Adding a new element that isn't in the original problem (e.g., drawing an auxiliary circle/line in geometry, defining a helper sequence).
    **Reduction_Goal_Shift**: Stating "It suffices to show..." or simplifying the main goal to an equivalent intermediate target.
    **Claim_Conjecture**: Explicitly stating an intermediate lemma or hypothesis that needs to be proven before moving forward.
    **Algebraic_Manipulation**: Expanding, factoring, substituting, or rearranging terms without introducing new logical concepts.
    **Logical_Implication**: Moving from one truth to the next (e.g., "Because the quadrilateral is cyclic, angle X=angle Y").
    **Theorem_Application**: Invoking a named theorem or established principle (e.g., AM-GM, Vieta jumping, Ptolemy's Theorem).
    **Bounding_Inequality**: Establishing upper or lower limits (crucial for analysis and Diophantine equations).
    **Case_Analysis:** Splitting the logic into exhaustive, mutually exclusive branches (e.g., checking when a variable is odd vs. even).
    **Synthesis:** Combining multiple proven claims or cases back together to satisfy the main goal.
    **Verification:** Checking if found solutions satisfy the original constraints or domain bounds.
    **Final_Conclusion:** The concluding statement (e.g., Q.E.D., "Therefore the only solution is...").
- 
    TEXT:
    {text}

    AVAILABLE CATEGORIES:
    {categories_text}

    Instructions:
    - Choose the single category that best matches the meaning and intent of the text.
    - Use only one of the categories provided above.
    - Dont think for too long
    - Return the category exactly as it appears in the list.
    - Do not modify, translate, or rephrase the category name.
    - Do not provide an explanation or any additional text.
    - If multiple categories seem relevant, choose the one that is the most specific and relevant to the main purpose of the text.

    Output only the selected category. Selected Category: 
    """


def get_selected_categories(categories, main_cat=None):
    if main_cat is None:
        return [category for subcategories in categories.values() for category in subcategories]
    return categories[main_cat] + categories["General"]


def classify_step(text, categories, model_name, main_cat=None):
    selected_categories = get_selected_categories(categories, main_cat)
    prompt = get_prompt(text, selected_categories)
    response = ollama.chat(model=model_name, messages=[{"role": "user", "content": prompt}])
    return get_result(response, selected_categories)


def get_result(response, selected_categories):
    result = response["message"]["content"].strip().lower()
    pattern = r"(?i)\b(" + "|".join(map(re.escape, selected_categories)) + r")\b"
    matches = re.findall(pattern, result)
    if matches:
        if len(matches) > 1:
            print(matches)
        return matches[0]
    else:
        print(result)
        return None


def load_categories(path="categorylists/cat.md"):
    categories = {}

    with open(path, "r", encoding="utf-8") as f:
        content = f.read().lower()

    current_category = None

    for line in content.splitlines():
        main_match = re.match(r"^\s*-\s+([^:]+):\s*$", line)

        if main_match:
            current_category = main_match.group(1).strip()
            categories[current_category] = []
            continue
        sub_match = re.match(r"^\s+-\s+([a-zA-Z0-9_]+)\s*$", line)

        if sub_match and current_category:
            categories[current_category].append(sub_match.group(1))

    return categories


def write_solution_md(solution, file_name):
    with open(f"../solutions/{file_name}", "w", encoding="utf-8") as f:
        f.write(solution)


import re


def get_multi_result(response, selected_categories):
    result = response["message"]["content"].strip().lower()
    pattern = r"\b(" + "|".join(re.escape(category) for category in sorted(selected_categories, key=len, reverse=True)) + r")\b"
    matches = re.findall(pattern, result, flags=re.IGNORECASE)
    matches = list(dict.fromkeys(match.lower() for match in matches))

    if matches:
        return matches
    else:
        print(result)
        return []


def make_multi_prompt(step_text, categories):
    cat_list = ", ".join(categories)
    return f"""Classify this math step into one or more of these categories:
{cat_list}

Select all categories that apply. Return only the category names,
separated by commas. Do not include explanations.

Step: {step_text}
Categories:"""


def classify_step_multi(step_text, categories, model_name):
    prompt = make_multi_prompt(step_text, categories)

    response = ollama.chat(model=model_name, think=False, messages=[{"role": "user", "content": prompt}], options={"num_predict": 50, "temperature": 0.0})

    return get_multi_result(response, categories)


def make_small_prompt(step_text, categories):
    cat_list = ", ".join(categories)
    return f"""Classify this math step into exactly one of these categories 
    ({cat_list}).
    Return only the category name.\n\nStep: {step_text}\nCategory:"""


def classify_step(step_text, categories, model_name):
    prompt = make_small_prompt(step_text, categories)
    response = ollama.chat(model=model_name, think=False, messages=[{"role": "user", "content": prompt}], options={"num_predict": 30, "temperature": 0.0})
    result = get_result(response, categories)
    return result
