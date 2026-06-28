import os
from google import genai
from google.genai import types
from config import ACTOR_MODEL, MAX_MEMORY_ENTRIES
from core.tools import ALL_TOOLS
from core.retry import with_retry


def run(client: genai.Client, task: str, past_reflections: list[str]) -> str:
    """
    Generate a solution for the task, informed by any past self-critiques.

    Returns the actor's text output (may include tool call results automatically
    resolved by Gemini's automatic function calling).
    """
    # Truncate old reflections to avoid ballooning context
    recent = past_reflections[-MAX_MEMORY_ENTRIES:]

    memory_block = ""
    if recent:
        formatted = "\n".join(f"  Attempt {i+1}: {c}" for i, c in enumerate(recent))
        memory_block = (
            f"\n\nPast attempts for this task and their critiques:\n{formatted}"
            "\n\nAvoid repeating the mistakes described above."
        )

    system_instruction = (
        f"You are a helpful assistant solving the following task.\n"
        f"Think carefully, use available tools if needed, and produce a complete answer."
        f"{memory_block}"
    )

    response = with_retry(
        client.models.generate_content,
        model=ACTOR_MODEL,
        contents=task,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=ALL_TOOLS,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=5
            ),
        ),
    )

    return response.text
