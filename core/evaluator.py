from google import genai
from google.genai import types
from pydantic import BaseModel
from config import EVALUATOR_MODEL, PASS_THRESHOLD
from core.retry import with_retry


class EvalResult(BaseModel):
    score: float   # 0.0 – 1.0
    passed: bool
    reasoning: str


def run(client: genai.Client, task: str, actor_output: str) -> EvalResult:
    """
    Score the actor's output against the original task.
    Uses Gemini JSON mode with a strict response schema for reliable parsing.
    """
    prompt = (
        f"Task:\n{task}\n\n"
        f"Actor's response:\n{actor_output}\n\n"
        f"Evaluate how well the response solves the task. "
        f"Give a score between 0.0 (completely wrong) and 1.0 (perfect). "
        f"A score >= {PASS_THRESHOLD} means the task is solved well enough to stop retrying. "
        f"Be strict and precise."
    )

    response = with_retry(
        client.models.generate_content,
        model=EVALUATOR_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EvalResult,
        ),
    )

    result = EvalResult.model_validate_json(response.text)
    # Enforce the threshold — the model sets passed, but we double-check
    result.passed = result.score >= PASS_THRESHOLD
    return result
