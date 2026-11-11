"""Atla Selene (or any chat LLM) as a 1-5 rubric judge over whole solutions."""

from src.data import load_solutions, remove_boxed_answer
from src.utils import ensure_parent

RUBRIC = """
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

PROMPT = """You are tasked with evaluating a response based on a given instruction (which may contain an Input) and a scoring rubric that serve as the evaluation standard. Provide a comprehensive feedback on the response quality strictly adhering to the scoring rubric, without any general evaluation. Follow this with a score between 1 and 5, referring to the scoring rubric. Avoid generating any additional opening, closing, or explanations.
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


def make_prompt(question, solution_text, final_answer=None, include_final_answer=True):
    if include_final_answer:
        final_answer_section = f"The correct final answer is: {final_answer}"
    else:
        final_answer_section = "The final answer is missing on purpose; evaluate the derivation itself."
        solution_text = remove_boxed_answer(solution_text)
    return PROMPT.format(user_input=question, assistant_response=solution_text, final_answer_section=final_answer_section, rubric=RUBRIC)


def generate(prompt, model, tokenizer, temperature=0.01, max_new_tokens=512, device="cuda"):
    """Generate one response from a chat-style transformers model."""
    try:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(device)
        generated_ids = model.generate(model_inputs.input_ids, attention_mask=model_inputs.attention_mask, temperature=temperature, max_new_tokens=max_new_tokens, do_sample=True, pad_token_id=tokenizer.eos_token_id)
        generated_ids = [output_ids[len(input_ids) :] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    except Exception as error:
        print(f"Error in generate: {error}")
        return None


def parse_response(response):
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
        print(f"Error parsing Selene response: {error}")
        return None, None


def judge_df(solutions_df, model, tokenizer, save_path, judge_runs=1, temperature=0.01, max_new_tokens=512, device="cuda", include_final_answer=True, log_every=10):
    output_df = solutions_df.copy()
    for column in ("critique", "score", "prompt"):
        if column not in output_df.columns:
            output_df[column] = None

    for index, row in output_df.iterrows():
        scores, critiques = [], []
        final_answer = row.get("final_answer") if include_final_answer else None
        prompt = make_prompt(row["question"], row["solution_text"], final_answer, include_final_answer)
        for _ in range(int(judge_runs)):
            response = generate(prompt, model, tokenizer, temperature, max_new_tokens, device)
            critique, score = parse_response(response) if response else (None, None)
            if critique is not None:
                critiques.append(critique)
            if score is not None:
                scores.append(score)
        output_df.at[index, "critique"] = critiques
        output_df.at[index, "score"] = scores
        output_df.at[index, "prompt"] = prompt
        if index % log_every == 0:
            print(f"[{index}/{len(output_df)}] scores={scores}")
        output_df.to_csv(save_path, index=False)
    return output_df


def run(cfg):
    from src.models import get_device, load_hf_model

    device = get_device(cfg.get("device", "auto"))
    print(f"Device: {device}")
    include_final = cfg["include_final_answer"]
    solutions_df = load_solutions(cfg["data"], include_final)
    print(f"Judging {len(solutions_df)} solutions")

    model, tokenizer = load_hf_model(cfg["model"])
    gen = cfg.get("generation", {})
    judge_df(
        solutions_df, model, tokenizer,
        save_path=ensure_parent(cfg["output"]["solutions"]),
        judge_runs=cfg.get("judge_runs", 1),
        temperature=gen.get("temperature", 0.01),
        max_new_tokens=gen.get("max_new_tokens", 512),
        device=device,
        include_final_answer=include_final,
    )
