import re
from pathlib import Path
import ollama
import numpy as np
import pandas as pd


def evaluate(prompt, model, tokenizer, temperature=0.01, max_new_tokens=512, device="cuda"):
    """Generate one response from a chat-style transformers model."""
    try:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(device)
        generated_ids = model.generate(model_inputs.input_ids, attention_mask=model_inputs.attention_mask, temperature=temperature, max_new_tokens=max_new_tokens, do_sample=True, pad_token_id=tokenizer.eos_token_id)
        generated_ids = [output_ids[len(input_ids) :] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    except Exception as error:
        print(f"Error in evaluate function: {error}")
        return None


def get_data(questions_df, solutions_df, n, include_final_answer):
    sampled_questions = questions_df.loc[questions_df.index < n]
    return _merge_question_data(sampled_questions, solutions_df, include_final_answer)


def get_filtered_data(questions_df, solutions_df, filter_ids, include_final_answer):
    sampled_questions = questions_df.loc[questions_df["question_id"].isin(filter_ids)]
    return _merge_question_data(sampled_questions, solutions_df, include_final_answer)


def get_data_for_question_ids(questions_df, solutions_df, question_ids, include_final_answer):
    return get_filtered_data(questions_df, solutions_df, question_ids, include_final_answer=include_final_answer)


def load_question_ids(path):
    question_ids_df = pd.read_csv(Path(path))
    return question_ids_df["question_id"].dropna().tolist()


def _merge_question_data(questions_df, solutions_df, include_final_answer):
    target_solutions = solutions_df[solutions_df["question_id"].isin(questions_df["question_id"])].copy()
    columns = ["question_id", "question"]
    if include_final_answer:
        columns.append("final_answer")
    return pd.merge(target_solutions, questions_df[columns], on="question_id", how="left")


def remove_boxed_answer(text):
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return text.strip()

    targets = [matches[0]]
    if len(matches) > 1:
        targets.append(matches[-1])

    removal_ranges = []
    for match in targets:
        brace_start = match.end() - 1
        depth = 0
        for index in range(brace_start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    removal_ranges.append((match.start(), index + 1))
                    break
    for start, end in reversed(removal_ranges):
        text = text[:start] + text[end:]

    return text.strip()


def parse_atla_response(response):
    try:
        lines = [line.strip() for line in response.splitlines() if line.strip()]
        critique = None
        score = None
        for line in lines:
            if line.startswith("**Reasoning:**"):
                critique = line.replace("**Reasoning:**", "").strip()
            elif line.startswith("**Result:**"):
                score = int(line.replace("**Result:**", "").strip())
        if critique and "<userStyle>" in critique:
            critique = critique.split("<userStyle>", 1)[0].strip()
        return critique, score
    except (TypeError, ValueError) as error:
        print(f"Error parsing ATLA response: {error}")
        return None, None


ATLA_RUBRIC = """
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

ATLA_PROMPT = """You are tasked with evaluating a response based on a given instruction (which may contain an Input) and a scoring rubric that serve as the evaluation standard. Provide a comprehensive feedback on the response quality strictly adhering to the scoring rubric, without any general evaluation. Follow this with a score between 1 and 5, referring to the scoring rubric. Avoid generating any additional opening, closing, or explanations.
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


def make_atla_prompt(question, solution_text, final_answer=None, include_final_answer=True):
    if include_final_answer:
        final_answer_section = f"The correct final answer is: {final_answer}"
    else:
        final_answer_section = "The final answer is missing on purpose; evaluate the derivation itself."
        solution_text = remove_boxed_answer(solution_text)
    return ATLA_PROMPT.format(user_input=question, assistant_response=solution_text, final_answer_section=final_answer_section, rubric=ATLA_RUBRIC)


def judge_df(solutions_df, model, tokenizer, judge_runs=1, temperature=0.01, max_new_tokens=512, device="cuda", save_path="evaluated_solutions.csv", include_final_answer=True, remove_final_ans=None):
    if remove_final_ans is not None:
        include_final_answer = not remove_final_ans
    output_df = solutions_df.copy()
    for column in ("critique", "score"):
        if column not in output_df.columns:
            output_df[column] = None

    for index, row in output_df.iterrows():
        scores = []
        critiques = []
        for _ in range(int(judge_runs)):
            final_answer = row.get("final_answer") if include_final_answer else None
            prompt = make_atla_prompt(row["question"], row["solution_text"], final_answer, include_final_answer)
            response = evaluate(prompt, model, tokenizer, temperature, max_new_tokens, device)
            critique, score = parse_atla_response(response) if response else (None, None)
            if critique is not None:
                critiques.append(critique)
            if score is not None:
                scores.append(score)
        output_df.at[index, "critique"] = critiques
        output_df.at[index, "score"] = scores
        output_df.at[index, "prompt"] = prompt
        if index % 10 == 0:
            print(scores)

        output_df.to_csv(save_path, index=False)
    return output_df


def make_step_rewards(logits, token_masks):
    import torch.nn.functional as F

    probabilities = F.softmax(logits, dim=-1) * token_masks.unsqueeze(-1)
    all_scores = []
    for sample in probabilities:
        positive_probs = sample[sample != 0].view(-1, 2)[:, 1]
        all_scores.append(positive_probs.cpu().tolist())
    return all_scores


def evaluate_steps(step_list, query, model, tokenizer, final_answer=None):
    if final_answer is not None:
        query = f"{query}\nCorrect final answer: {final_answer}"
    messages = [{"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."}, {"role": "user", "content": query}, {"role": "assistant", "content": "<extra_0>".join(step_list) + "<extra_0>"}]
    conversation = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    input_ids = tokenizer.encode(conversation, return_tensors="pt").to(model.device)
    outputs = model(input_ids=input_ids)
    step_sep_id = tokenizer.encode("<extra_0>")[0]
    token_masks = input_ids == step_sep_id
    return make_step_rewards(outputs[0], token_masks)


def evaluate_df(solutions_df, step_df, model, tokenizer, step_path, sol_path, include_final_answer):
    step_df = step_df.copy()
    solutions_df = solutions_df.copy()
    if "score" not in step_df.columns:
        step_df["score"] = None
    if "score" not in solutions_df.columns:
        solutions_df["score"] = None

    for index, solution in solutions_df.iterrows():
        group = step_df[step_df["solution_id"] == solution["solution_id"]].sort_values(by="step_index")
        final_answer = solution.get("final_answer") if include_final_answer else None
        steps_list = group["step_text"].tolist()[:-1]
        
        step_rewards = evaluate_steps(steps_list, solution["question"], model, tokenizer, final_answer)
        scores = step_rewards[0] if step_rewards else []
        solutions_df.at[index, "score"] = np.array(scores).mean() if scores else None
        
        for step_index, score in zip(group.index, scores):
            step_df.at[step_index, "score"] = score
            
        if index % 10 == 0:
            print(f"Processed solution {solution['solution_id']} | Scores: {step_rewards}")
            
        step_df.to_csv(step_path, index=False)
        solutions_df.to_csv(sol_path, index=False)
        
    return solutions_df, step_df

def evaluate_with_decider(problem, solution_text, final_answer, model_name, include_final_answer):
    student_sol = remove_boxed_answer(solution_text) if not include_final_answer else solution_text
    state_context = {"problem": problem, "student_solution": student_sol}
    if include_final_answer:
        state_context["correct_final_answer"] = final_answer
        correctness_instructions = "Evaluate the mathematical solution for correctness and rigor. " "Check whether methods, calculations, logic, and the final answer " "are correct relative to the provided ground truth final answer. " "Penalize unsupported claims, invalid assumptions, arithmetic errors, " "and missing necessary steps."
    else:
        correctness_instructions = "Evaluate the mathematical solution for internal correctness and rigor. " "Since no reference final answer is provided, independently verify each step, " "method, calculation, and intermediate deduction to determine if the " "reasoning leads to a valid solution. Penalize unsupported claims, invalid " "assumptions, arithmetic errors, and missing necessary steps."
    questions = {"rigor_and_correctness": {"type": "score", "instructions": correctness_instructions, "criteria": ["Score 1: Fundamentally Flawed.", "Score 2: Major Structural Breakdown.", "Score 3: Incomplete or Slipping.", "Score 4: Standard Correctness.", "Score 5: Extraordinary / Masterclass."]}, "evaluation_validity": {"type": "choice", "instructions": "Does the student solution successfully solve the problem?", "criteria": {"valid_pass": "The solution arrives at a correct result through sound reasoning.", "invalid_fail": "The solution fails or contains critical flaws."}}}

    try:
        response = ollama.systemone(model=model_name, state=state_context, questions=questions)
        return response if isinstance(response, dict) else dict(response)
    except Exception as error:
        print(f"Error calling pplx-decider via Ollama: {error}")
        return None


def parse_decider_response(response_dict):
    if not response_dict or "answers" not in response_dict:
        return None, None, None
    answers = response_dict["answers"]
    score_data = answers.get("rigor_and_correctness", {})
    if not isinstance(score_data, dict):
        score_data = vars(score_data)
    raw_score = score_data.get("score", score_data.get("expected_level", score_data.get("choice", 1)))
    try:
        score = int(raw_score) + 1
    except (TypeError, ValueError):
        score = -1
    choice_data = answers.get("evaluation_validity", {})
    if not isinstance(choice_data, dict):
        choice_data = vars(choice_data)
    chosen_category = choice_data.get("choice", "Unknown")
    confidence = choice_data.get("confidence", -1.0)
    critique = f"Evaluated via pplx-decider. Category verdict: {chosen_category}. " f"Confidence: {confidence}"
    return critique, score, confidence


def judge_decider_df(solutions_df, model_name="pplx-decider", judge_runs=1, save_path="evaluated_solutions.csv", include_final_answer=True):
    output_df = solutions_df.copy()
    for column in ("critique", "score", "confidence"):
        if column not in output_df.columns:
            output_df[column] = None
    for index, row in output_df.iterrows():
        run_scores, run_critiques, run_confidences = [], [], []
        for _ in range(judge_runs):
            response = evaluate_with_decider(row["question"], row["solution_text"], row.get("final_answer"), model_name, include_final_answer)
            critique, score, confidence = parse_decider_response(response) if response else (None, None, None)
            if critique is not None:
                run_critiques.append(critique)
            if score is not None:
                run_scores.append(score)
            if confidence is not None:
                run_confidences.append(confidence)
        output_df.at[index, "critique"] = run_critiques
        output_df.at[index, "score"] = run_scores
        output_df.at[index, "confidence"] = run_confidences
        if index % 5 == 0:
            print(f"Processed row {index} | Latest Scores: {run_scores or 'None'}")
        output_df.to_csv(save_path, index=False)
    return output_df
