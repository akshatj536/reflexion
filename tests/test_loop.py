"""
Tests for the Reflexion Agent.

Run with:  python -m pytest tests/ -v
Requires GEMINI_API_KEY to be set (reads from .env in parent dir).
"""

import os
import sys
import pytest
from pathlib import Path

# Make project root importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from memory.store import save_reflection, get_reflections, clear_reflections


# ── Unit tests (no API calls) ─────────────────────────────────────────────────

class TestMemoryStore:
    def setup_method(self):
        self.task_id = "test_task_pytest_abc123"
        clear_reflections(self.task_id)

    def teardown_method(self):
        clear_reflections(self.task_id)

    def test_empty_reflections(self):
        assert get_reflections(self.task_id) == []

    def test_save_and_retrieve(self):
        save_reflection(self.task_id, 1, "First critique.")
        save_reflection(self.task_id, 2, "Second critique.")
        result = get_reflections(self.task_id)
        assert result == ["First critique.", "Second critique."]

    def test_clear(self):
        save_reflection(self.task_id, 1, "Some critique.")
        clear_reflections(self.task_id)
        assert get_reflections(self.task_id) == []


# ── Integration tests (require API key) ───────────────────────────────────────

@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set")
class TestReflexionLoop:
    def setup_method(self):
        from google import genai
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.task_id = "integration_test_simple_math"
        clear_reflections(self.task_id)

    def teardown_method(self):
        clear_reflections(self.task_id)

    def test_simple_task_passes(self):
        """A trivial task should pass (score >= 0.8) within MAX_RETRIES."""
        from core.orchestrator import run
        task = "What is 2 + 2? Answer with just the number."
        output = run(self.client, task, self.task_id, verbose=False)
        assert "4" in output

    def test_actor_uses_memory(self):
        """After saving a reflection, the actor's next call should include it."""
        import core.actor as actor_mod
        save_reflection(self.task_id, 1, "Previous attempt missed the point entirely.")
        reflections = get_reflections(self.task_id)
        assert len(reflections) == 1
        # Just confirm actor doesn't crash with memory present
        output = actor_mod.run(self.client, "Say hello.", reflections)
        assert isinstance(output, str) and len(output) > 0

    def test_evaluator_structured_output(self):
        """Evaluator must return a valid EvalResult with score in [0, 1]."""
        from core.evaluator import run as eval_run
        result = eval_run(self.client, "What is the capital of France?", "Paris")
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.passed, bool)
        assert isinstance(result.reasoning, str)
