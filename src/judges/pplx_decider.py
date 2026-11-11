"""pplx-decider (served by Ollama) as a 1-5 judge plus a pass/fail verdict with confidence."""

from src.data import load_solutions, remove_boxed_answer
from src.utils import ensure_parent

INSTRUCTIONS_WITH_ANSWER = (
    "Evaluate the mathematical solution for correctness and rigor. "
    "Check whether methods, calculations, logic, and the final answer "
    "are correct relative to the provided ground truth final answer. "
    "Penalize unsupported claims, invalid assumptions, arithmetic errors, "
    "and missing necessary steps."
)
INSTRUCTIONS_WITHOUT_ANSWER = (
    "Evaluate the mathematical solution for internal correctness and rigor. "
    "Since no reference final answer is provided, independently verify each step, "
    "method, calculation, and intermediate deduction to determine if the "
    "reasoning leads to a valid solution. Penalize unsupported claims, invalid "
    "assumptions, arithmetic errors, and missing necessary steps."
)


def build_questions(include_final_answer):
    return {
        "rigor_and_correctness": {
            "type": "score",
            "instructions": INSTRUCTIONS_WITH_ANSWER if include_final_answer else INSTRUCTIONS_WITHOUT_ANSWER,
            "criteria": ["Score 1: Fundamentally Flawed.", "Score 2: Major Structural Breakdown.", "Score 3: Incomplete or Slipping.", "Score 4: Standard Correctness.", "Score 5: Extraordinary / Masterclass."],
        },
        "evaluation_validity": {
            "type": "choice",
            "instructions": "Does the student solution successfully solve the problem?",
            "criteria": {"valid_pass": "The solution arrives at a correct result through sound reasoning.", "invalid_fail": "The solution fails or contains critical flaws."},
        },
    }


def evaluate(problem, solution_text, final_answer, model_name, include_final_answer):
    import ollama

    student_sol = solution_text if include_final_answer else remove_boxed_answer(solution_text)
    state_context = {"problem": problem, "student_solution": student_sol}
    if include_final_answer:
        state_context["correct_final_answer"] = final_answer
    try:
        response = ollama.systemone(model=model_name, state=state_context, questions=build_questions(include_final_answer))
        return response if isinstance(response, dict) else dict(response)
    except Exception as error:
        print(f"Error calling pplx-decider via Ollama: {error}")
        return None


def parse_response(response_dict):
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
    critique = f"Evaluated via pplx-decider. Category verdict: {chosen_category}. Confidence: {confidence}"
    return critique, score, confidence


def judge_df(solutions_df, model_name, save_path, judge_runs=1, include_final_answer=True, log_every=5):
    output_df = solutions_df.copy()
    for column in ("critique", "score", "confidence"):
        if column not in output_df.columns:
            output_df[column] = None
    for index, row in output_df.iterrows():
        run_scores, run_critiques, run_confidences = [], [], []
        for _ in range(int(judge_runs)):
            response = evaluate(row["question"], row["solution_text"], row.get("final_answer"), model_name, include_final_answer)
            critique, score, confidence = parse_response(response) if response else (None, None, None)
            if critique is not None:
                run_critiques.append(critique)
            if score is not None:
                run_scores.append(score)
            if confidence is not None:
                run_confidences.append(confidence)
        output_df.at[index, "critique"] = run_critiques
        output_df.at[index, "score"] = run_scores
        output_df.at[index, "confidence"] = run_confidences
        if index % log_every == 0:
            print(f"[{index}/{len(output_df)}] scores={run_scores or 'None'}")
        output_df.to_csv(save_path, index=False)
    return output_df


def run(cfg):
    include_final = cfg["include_final_answer"]
    solutions_df = load_solutions(cfg["data"], include_final)
    print(f"Judging {len(solutions_df)} solutions with {cfg['model']['name']}")
    judge_df(
        solutions_df,
        model_name=cfg["model"]["name"],
        save_path=ensure_parent(cfg["output"]["solutions"]),
        judge_runs=cfg.get("judge_runs", 1),
        include_final_answer=include_final,
    )
