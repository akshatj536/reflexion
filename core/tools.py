"""
Tool registry for the Reflexion agent.

Add plain Python functions with type hints and docstrings here.
Gemini's automatic function calling reads these directly — no manual schema needed.
"""

import math
import sys
import io
import traceback
import textwrap
from datetime import datetime


def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result as a string.

    Args:
        expression: A safe mathematical expression, e.g. '2 + 2', 'sqrt(16)', '3 ** 4'

    Returns:
        The result of the expression as a string, or an error message.
    """
    allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
    allowed_names["abs"] = abs
    allowed_names["round"] = round
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


def word_count(text: str) -> str:
    """
    Count the number of words in a given text.

    Args:
        text: The text to count words in.

    Returns:
        A string describing the word count.
    """
    count = len(text.split())
    return f"The text contains {count} words."


def run_python(code: str) -> str:
    """
    Execute a Python code snippet and return its stdout output and any errors.
    Use this to verify logic, test algorithms, or compute results programmatically.

    Args:
        code: Valid Python code to execute. Use print() to produce output.

    Returns:
        The combined stdout and stderr from running the code, or an error message.
    """
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    try:
        exec(textwrap.dedent(code))  # noqa: S102
        error_output = ""
    except Exception:
        error_output = traceback.format_exc()
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr

    output = stdout_capture.getvalue()
    result = output
    if error_output:
        result += f"\n[stderr]\n{error_output}"
    return result.strip() or "(no output)"


def get_current_datetime() -> str:
    """
    Return the current date and time.
    Use this whenever the task involves today's date, current time, or scheduling
    relative to now.

    Returns:
        The current date and time as a human-readable string, e.g. 'Tuesday, 2026-06-27 14:35:02'.
    """
    now = datetime.now()
    return now.strftime("%A, %Y-%m-%d %H:%M:%S")


def web_search(query: str) -> str:
    """
    Search the web using DuckDuckGo and return a summary of the top results.
    Use this for real-time or factual information that may not be in training data,
    such as current events, prices, or recent data.

    Args:
        query: The search query string.

    Returns:
        A text summary of the top search results including titles, URLs, and snippets.
    """
    try:
        import urllib.request
        import urllib.parse
        import re

        params = urllib.parse.urlencode({"q": query, "kl": "us-en"})
        url = f"https://html.duckduckgo.com/html/?{params}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        # Extract result snippets — DuckDuckGo HTML result blocks
        snippets = re.findall(
            r'class="result__snippet"[^>]*>(.*?)</a>',
            html,
            re.DOTALL,
        )
        titles = re.findall(
            r'class="result__a"[^>]*>(.*?)</a>',
            html,
            re.DOTALL,
        )
        urls = re.findall(
            r'class="result__url"[^>]*>(.*?)</a>',
            html,
            re.DOTALL,
        )

        def strip_tags(s: str) -> str:
            return re.sub(r"<[^>]+>", "", s).strip()

        results = []
        for i, (title, snippet) in enumerate(zip(titles[:5], snippets[:5])):
            url_str = strip_tags(urls[i]) if i < len(urls) else ""
            results.append(
                f"{i+1}. {strip_tags(title)}\n   {url_str}\n   {strip_tags(snippet)}"
            )

        if not results:
            return f"No results found for: {query}"

        return "\n\n".join(results)

    except Exception as e:
        return f"Search failed: {e}"


# Registry of all available tools — pass this list to GenerateContentConfig
ALL_TOOLS = [calculator, word_count, run_python, get_current_datetime, web_search]
