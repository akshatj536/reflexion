"""
Reflexion Agent — entrypoint.

Usage:
    python main.py                          # interactive mode (prompts for task)
    python main.py "Your task here"         # single-shot from CLI arg
    python main.py --clear-memory TASK_ID   # wipe stored reflections for a task
"""

import os
import sys
import hashlib
from dotenv import load_dotenv
from google import genai

load_dotenv()

from core.orchestrator import run as reflexion_run
from memory.store import clear_reflections


def make_task_id(task: str) -> str:
    """Stable short ID derived from the task text."""
    return hashlib.md5(task.encode()).hexdigest()[:10]


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not set. Add it to .env or export it.")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    args = sys.argv[1:]

    # --clear-memory flag
    if args and args[0] == "--clear-memory":
        if len(args) < 2:
            print("Usage: python main.py --clear-memory TASK_ID")
            sys.exit(1)
        clear_reflections(args[1])
        print(f"Cleared reflections for task_id: {args[1]}")
        return

    # Task from CLI arg or interactive prompt
    if args:
        task = " ".join(args)
    else:
        print("Reflexion Agent — type your task (Ctrl+C to exit)")
        print("-" * 50)
        try:
            task = input("Task: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            return

    if not task:
        print("No task provided.")
        return

    task_id = make_task_id(task)
    print(f"\nTask ID: {task_id}")
    print(f"Task: {task}")

    final_output = reflexion_run(client, task, task_id, verbose=True)

    print("\n" + "="*60)
    print("FINAL OUTPUT")
    print("="*60)
    print(final_output)


if __name__ == "__main__":
    main()
