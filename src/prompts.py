"""All LLM prompts of the project, in one place. Other modules import these constants; change a prompt here only
on purpose (results of earlier experiments were made with these exact texts).

Templates are filled with `str.format`, so literal braces inside them would have to be doubled (none do today).
"""

# --- step classification (src.features.step_classifier) ---------------------------------------------------------
# {categories} = comma-separated category names, {step} = the step text.

STEP_SINGLE_LABEL_PROMPT = """Classify this math step into exactly one of these categories
    ({categories}).
    Return only the category name.\n\nStep: {step}\nCategory:"""

STEP_MULTI_LABEL_PROMPT = """Classify this math step into one or more of these categories:
{categories}

Select all categories that apply. Return only the category names,
separated by commas. Do not include explanations.

Step: {step}
Categories:"""


# --- Atla Selene rubric judge (src.judges.selene) ------------------------------------------------------------------
# SELENE_PROMPT placeholders: {user_input} (question), {assistant_response} (solution), {final_answer_section},
# {rubric} (SELENE_RUBRIC).

SELENE_RUBRIC = """
Score Rubrics:
[Mathematical Rigor, Logical Coherence, and Calculation Accuracy]
The evaluation must strictly penalize factual or mathematical errors (Scores 1-2),
account for minor execution slips without failing the core logic (Score 3), reward
complete and sound problem solving (Score 4), and reserve the highest tier (Score 5)
strictly for pristine, exceptional, and exceptionally elegant mathematical reasoning.
Score 1: Fundamentally Flawed. Severe conceptual errors, circular reasoning, broken
logic, or no meaningful progress.
Score 2: Major Structural Breakdown. A valid initial setup is derailed by catastrophic
errors or an unrecoverable dead-end.
Score 3: Incomplete or Slipping. A generally valid approach has minor arithmetic,
algebraic, or logical gaps that prevent complete accuracy.
Score 4: Standard Correctness. The framework and derivation are logically sound and
correct, with only minor exposition gaps.
Score 5: Extraordinary / Masterclass (Rare). Pristine, insightful, elegant, and
completely rigorous mathematical reasoning.
"""

SELENE_PROMPT = """You are tasked with evaluating a response based on a given instruction (which may contain an Input) and a scoring rubric that serve as the evaluation standard. Provide a comprehensive feedback on the response quality strictly adhering to the scoring rubric, without any general evaluation. Follow this with a score between 1 and 5, referring to the scoring rubric. Avoid generating any additional opening, closing, or explanations.
  Here are some rules of the evaluation:
  (1) You should prioritize evaluating whether the response satisfies the provided rubric. The basis of your score should depend exactly on the rubric. However, the response does not need to explicitly address points raised in the rubric. Rather, evaluate the response based on the criteria outlined in the rubric.

  Your reply should strictly follow this format:
**Reasoning:** <Your feedback>

**Result:** <an integer between 1 and 5>

Instruction:
```
{user_input}
```

Response:
```
{assistant_response}
```

{final_answer_section}
{rubric}
"""

SELENE_FINAL_ANSWER_SECTION = "The correct final answer is: {final_answer}"
SELENE_NO_FINAL_ANSWER_SECTION = "The final answer is missing on purpose; evaluate the derivation itself."


# --- pplx-decider judge (src.judges.pplx_decider) ------------------------------------------------------------------

PPLX_INSTRUCTIONS_WITH_ANSWER = (
    "Evaluate the mathematical solution for correctness and rigor. "
    "Check whether methods, calculations, logic, and the final answer "
    "are correct relative to the provided ground truth final answer. "
    "Penalize unsupported claims, invalid assumptions, arithmetic errors, "
    "and missing necessary steps."
)
PPLX_INSTRUCTIONS_WITHOUT_ANSWER = (
    "Evaluate the mathematical solution for internal correctness and rigor. "
    "Since no reference final answer is provided, independently verify each step, "
    "method, calculation, and intermediate deduction to determine if the "
    "reasoning leads to a valid solution. Penalize unsupported claims, invalid "
    "assumptions, arithmetic errors, and missing necessary steps."
)
PPLX_SCORE_CRITERIA = ["Score 1: Fundamentally Flawed.", "Score 2: Major Structural Breakdown.", "Score 3: Incomplete or Slipping.", "Score 4: Standard Correctness.", "Score 5: Extraordinary / Masterclass."]
PPLX_VALIDITY_INSTRUCTIONS = "Does the student solution successfully solve the problem?"
PPLX_VALIDITY_CRITERIA = {"valid_pass": "The solution arrives at a correct result through sound reasoning.", "invalid_fail": "The solution fails or contains critical flaws."}


# --- Qwen2.5-Math-PRM (src.judges.mathprm) -------------------------------------------------------------------------

MATHPRM_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
MATHPRM_FINAL_ANSWER_SUFFIX = "\nCorrect final answer: {final_answer}"   # appended to the question
