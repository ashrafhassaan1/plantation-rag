"""Limits that protect my free Gemini quota on the public demo.

- A question must be 1 to 300 characters.
- Only a question that really reaches Gemini counts. A reply that is already in the disk cache (plantrag/llm.py)
  costs nothing, so repeated questions are free.
- Each visitor gets PER_VISITOR new questions, and the whole app gets DAILY_LIMIT new questions a day.
  The daily count lives in memory, so it restarts when the app restarts; that is enough for a demo.
- Gemini's "too many requests" is retried once only, so a visitor is not left waiting for a minute.
"""
import datetime
import os
import threading

from plantrag import config
from plantrag.llm import ask_llm, cache_key

MAX_QUESTION_CHARS = 300
PER_VISITOR = 5
DAILY_LIMIT = int(os.environ.get("DEMO_DAILY_LIMIT", "100"))


class LimitReached(Exception):
    """kind is "visitor" or "day"."""

    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


def check_question(text):
    """None if the question can be asked, otherwise the reason it cannot."""
    text = (text or "").strip()
    if not text:
        return "Type a question first."
    if len(text) > MAX_QUESTION_CHARS:
        return f"Please keep the question under {MAX_QUESTION_CHARS} characters (yours has {len(text)})."
    return None


class DailyCounter:
    """Counts new Gemini calls per calendar day (UTC), safely across visitors."""

    def __init__(self, limit=DAILY_LIMIT, today=lambda: datetime.datetime.now(datetime.timezone.utc).date()):
        self.limit, self.today = limit, today
        self.day, self.used = today(), 0
        self._lock = threading.Lock()

    def take(self):
        with self._lock:
            if self.today() != self.day:
                self.day, self.used = self.today(), 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


def is_cached(prompt, model=config.LLM_MODEL, temperature=0.0, cache_dir=config.LLM_CACHE):
    return (cache_dir / f"{cache_key(prompt, model, temperature)}.json").exists()


def guarded_ask(visitor, daily, ask=ask_llm, cached=is_cached):
    """An ask(prompt) function for answer_question that enforces the limits.

    visitor is a dict-like store for one visitor (Streamlit's session_state); it keeps the count under "used".
    """
    def ask_with_limits(prompt):
        if not cached(prompt):
            if visitor.get("used", 0) >= PER_VISITOR:
                raise LimitReached("visitor")
            if not daily.take():
                raise LimitReached("day")
            visitor["used"] = visitor.get("used", 0) + 1
        return ask(prompt, max_retries=1)
    return ask_with_limits


def remaining(visitor):
    return max(0, PER_VISITOR - visitor.get("used", 0))
