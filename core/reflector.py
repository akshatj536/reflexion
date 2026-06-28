from google import genai
from google.genai import types
from config import REFLECTOR_MODEL
from core.retry import with_retry


def run(
    client: genai.Client,
    task: str,
    actor_output: str,
    evaluator_reasoning: str,
) -> str:
    """
    Generate a short verbal self-critique explaining what went wrong and
    what to do differently next time.

    This natural-language critique — not a scalar score — is what gets stored
    in memory and re-injected into the Actor's next prompt. That's the core
    idea behind Reflexion: verbal feedback steers future attempts better than
    scalar reward signals alone.
    """
    prompt = (
        f"Task:\n{task}\n\n"
        f"Previous attempt:\n{actor_output}\n\n"
        f"Evaluator's feedback:\n{evaluator_reasoning}\n\n"
        "Write a concise self-critique (2-4 sentences) that:\n"
        "1. Identifies the specific reason this attempt failed.\n"
        "2. Gives a concrete, actionable instruction for the next attempt.\n"
        "Do NOT repeat the task or the full previous answer — just the critique."
    )

    response = with_retry(
        client.models.generate_content,
        model=REFLECTOR_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(),
    )

    return response.text.strip()
