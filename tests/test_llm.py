"""Tests for plantrag.llm using a fake model: no internet, no API key."""
import pytest

from plantrag.llm import ask_llm


class ApiError(Exception):
    """Stands in for the Gemini error, which carries the HTTP status number in .code."""

    def __init__(self, code):
        super().__init__(f"error {code}")
        self.code = code


class FakeLLM:
    """Plays back a script: each item is either a reply to return or an error to raise."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0

    def __call__(self, prompt, model, temperature):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_same_question_is_answered_from_the_cache(tmp_path):
    fake = FakeLLM("first reply")
    assert ask_llm("hello", cache_dir=tmp_path, call=fake) == "first reply"
    assert ask_llm("hello", cache_dir=tmp_path, call=fake) == "first reply"
    assert fake.calls == 1


@pytest.mark.parametrize("change", [{"prompt": "other"}, {"model": "other-model"}, {"temperature": 0.7}])
def test_changing_the_request_asks_again(tmp_path, change):
    fake = FakeLLM("one", "two")
    request = {"prompt": "hello", "model": "some-model", "temperature": 0.0}
    assert ask_llm(**request, cache_dir=tmp_path, call=fake) == "one"
    assert ask_llm(**{**request, **change}, cache_dir=tmp_path, call=fake) == "two"


@pytest.mark.parametrize("code", [429, 503])
def test_busy_server_is_retried_with_growing_waits(tmp_path, code):
    fake = FakeLLM(ApiError(code), ApiError(code), "done")
    waits = []  # the fake sleep only records the waits, so the test is instant
    assert ask_llm("hello", cache_dir=tmp_path, call=fake, sleep=waits.append) == "done"
    assert waits == [2.0, 4.0]


def test_gives_up_after_the_last_retry(tmp_path):
    fake = FakeLLM(*[ApiError(429)] * 3)
    waits = []
    with pytest.raises(ApiError):
        ask_llm("hello", cache_dir=tmp_path, call=fake, max_retries=2, sleep=waits.append)
    assert fake.calls == 3
    assert waits == [2.0, 4.0]
    assert not list(tmp_path.iterdir())


def test_other_errors_are_not_retried(tmp_path):
    fake = FakeLLM(ApiError(400))
    waits = []
    with pytest.raises(ApiError):
        ask_llm("hello", cache_dir=tmp_path, call=fake, sleep=waits.append)
    assert fake.calls == 1
    assert waits == []


@pytest.mark.parametrize("empty", [None, "", "  "])
def test_empty_reply_is_an_error_and_is_not_saved(tmp_path, empty):
    with pytest.raises(RuntimeError):
        ask_llm("hello", cache_dir=tmp_path, call=FakeLLM(empty))
    assert not list(tmp_path.iterdir())
