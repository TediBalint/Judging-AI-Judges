"""Qwen2.5-Math-PRM: per-step reward scores; solution score = mean of step scores."""

import numpy as np

from src.data import load_solutions, read_csv
from src.prompts import MATHPRM_FINAL_ANSWER_SUFFIX, MATHPRM_SYSTEM_PROMPT
from src.utils import ensure_parent

STEP_SEPARATOR = "<extra_0>"


def make_step_rewards(logits, token_masks):
    import torch.nn.functional as F

    probabilities = F.softmax(logits, dim=-1) * token_masks.unsqueeze(-1)
    all_scores = []
    for sample in probabilities:
        positive_probs = sample[sample != 0].view(-1, 2)[:, 1]
        all_scores.append(positive_probs.cpu().tolist())
    return all_scores


def evaluate_steps(step_list, query, model, tokenizer, final_answer=None):
    import torch

    if final_answer is not None:
        query = query + MATHPRM_FINAL_ANSWER_SUFFIX.format(final_answer=final_answer)
    messages = [
        {"role": "system", "content": MATHPRM_SYSTEM_PROMPT},
        {"role": "user", "content": query},
        {"role": "assistant", "content": STEP_SEPARATOR.join(step_list) + STEP_SEPARATOR},
    ]
    conversation = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    input_ids = tokenizer.encode(conversation, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, use_cache=False)  # single forward pass; the remote code's legacy-cache path breaks on transformers 5
    step_sep_id = tokenizer.encode(STEP_SEPARATOR)[0]
    token_masks = input_ids == step_sep_id
    return make_step_rewards(outputs[0], token_masks)


def evaluate_df(solutions_df, step_df, model, tokenizer, step_path, sol_path, include_final_answer, drop_last_step=True, log_every=10):
    step_df = step_df.copy()
    solutions_df = solutions_df.copy()
    if "score" not in step_df.columns:
        step_df["score"] = None
    if "score" not in solutions_df.columns:
        solutions_df["score"] = None

    for index, solution in solutions_df.iterrows():
        group = step_df[step_df["solution_id"] == solution["solution_id"]].sort_values(by="step_index")
        final_answer = solution.get("final_answer") if include_final_answer else None
        steps_list = group["step_text"].tolist()
        if drop_last_step:
            steps_list = steps_list[:-1]

        step_rewards = evaluate_steps(steps_list, solution["question"], model, tokenizer, final_answer)
        scores = step_rewards[0] if step_rewards else []
        solutions_df.at[index, "score"] = np.array(scores).mean() if scores else None
        for step_index, score in zip(group.index, scores):
            step_df.at[step_index, "score"] = score

        if index % log_every == 0:
            print(f"[{index}/{len(solutions_df)}] solution {solution['solution_id']} | scores: {step_rewards}")
        step_df.to_csv(step_path, index=False)
        solutions_df.to_csv(sol_path, index=False)
    return solutions_df, step_df


def run(cfg):
    import torch

    from src.models import load_hf_model

    include_final = cfg["include_final_answer"]
    solutions_df = load_solutions(cfg["data"], include_final)
    steps_df = read_csv(cfg["data"]["steps"])
    step_df = steps_df[steps_df["solution_id"].isin(solutions_df["solution_id"])]
    print(f"Judging {len(solutions_df)} solutions / {len(step_df)} steps")

    model, tokenizer = load_hf_model(cfg["model"], auto_class="AutoModel")
    if torch.cuda.is_available():
        print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB")

    evaluate_df(
        solutions_df, step_df, model, tokenizer,
        step_path=ensure_parent(cfg["output"]["steps"]),
        sol_path=ensure_parent(cfg["output"]["solutions"]),
        include_final_answer=include_final,
        drop_last_step=cfg.get("drop_last_step", True),
    )
