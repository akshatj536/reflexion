from google import genai
from config import MAX_RETRIES
from core import actor, evaluator, reflector
from memory.store import get_reflections, save_reflection


def run(client: genai.Client, task: str, task_id: str, verbose: bool = True) -> str:
    """
    The main Reflexion loop:
      1. Actor generates output (informed by past critiques)
      2. Evaluator scores it
      3. If passed → return output
      4. If failed → Reflector writes critique → store → retry

    Returns the best output produced (last attempt if never passed).
    """
    last_output = ""

    for attempt in range(1, MAX_RETRIES + 1):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Attempt {attempt}/{MAX_RETRIES}")
            print("="*60)

        # 1. Retrieve memory
        past_reflections = get_reflections(task_id)

        # 2. Actor
        if verbose:
            print("[Actor] Generating response...")
        output = actor.run(client, task, past_reflections)
        last_output = output
        if verbose:
            print(f"[Actor] Output:\n{output}\n")

        # 3. Evaluator
        if verbose:
            print("[Evaluator] Scoring...")
        eval_result = evaluator.run(client, task, output)
        if verbose:
            print(f"[Evaluator] Score: {eval_result.score:.2f} | Passed: {eval_result.passed}")
            print(f"[Evaluator] Reasoning: {eval_result.reasoning}\n")

        # 4. Pass → done
        if eval_result.passed:
            if verbose:
                print(f"Task passed on attempt {attempt}.")
            return output

        # 5. Fail → reflect
        if verbose:
            print("[Reflector] Writing self-critique...")
        critique = reflector.run(client, task, output, eval_result.reasoning)
        if verbose:
            print(f"[Reflector] Critique:\n{critique}\n")

        # 6. Persist critique
        save_reflection(task_id, attempt, critique)

    if verbose:
        print(f"\nMax retries ({MAX_RETRIES}) reached. Returning last output.")

    return last_output
