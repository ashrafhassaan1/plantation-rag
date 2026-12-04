"""Tests for plantrag.answer using a fake model and a fake search: no internet, no API key."""
import json

import pytest

from plantrag.answer import REFUSAL, answer_question, build_prompt

CHUNKS = [
    {"id": "klk_0", "company": "klk_2025", "page_start": 28, "page_end": 29, "text": "KLK landbank text\nmore text",
     "line_pages": [28, 29]},
    {"id": "ioi_0", "company": "ioi_2025", "page_start": 5, "page_end": 5, "text": "IOI mills text"},
    {"id": "sdg_0", "company": "sdguthrie_2025", "page_start": 7, "page_end": 7, "text": "SD Guthrie text"},
]


class FakeRetriever:
    """Always returns the chunks in the same order."""
    chunks = CHUNKS

    def search(self, question):
        return [0, 1, 2]


def run(reply, k=2):
    """Answer with a model that always says `reply`. k=2 means sdg_0 is NOT sent."""
    text = reply if isinstance(reply, str) else json.dumps(reply)
    return answer_question("How large?", FakeRetriever(), k=k, ask=lambda prompt: text)


def cited(chunk_id="klk_0", page=29):
    return {"found": True, "answer": "300 ha", "citations": [{"chunk_id": chunk_id, "page": page}]}


def test_prompt_holds_the_question_and_each_passage_with_id_and_pages():
    prompt = build_prompt("How large?", CHUNKS[:2])
    for part in ("How large?", 'id="klk_0"', "pages 28-29", "KLK landbank text", 'id="ioi_0"', "page 5"):
        assert part in prompt
    assert "SD Guthrie text" not in prompt


def test_prompt_marks_where_each_page_starts():
    prompt = build_prompt("How large?", CHUNKS[:2])
    assert "[page 28]\nKLK landbank text\n[page 29]\nmore text" in prompt
    assert "[page 5]\nIOI mills text" in prompt


def test_old_chunks_without_line_pages_are_reported():
    old = {k: v for k, v in CHUNKS[0].items() if k != "line_pages"}
    with pytest.raises(ValueError, match="03_chunk"):
        build_prompt("How large?", [old])


def test_good_answer_keeps_its_citation():
    result = run(cited())
    assert result["status"] == "answered"
    assert result["answer"] == "300 ha"
    assert result["citations"] == [{"chunk_id": "klk_0", "company": "klk_2025", "page": 29}]
    assert result["retrieved"] == ["klk_0", "ioi_0"]


def test_json_wrapped_in_code_marks_is_still_read():
    assert run("```json\n" + json.dumps(cited()) + "\n```")["status"] == "answered"


def test_model_can_say_the_passages_do_not_have_it():
    result = run({"found": False, "answer": "", "citations": []})
    assert (result["status"], result["answer"]) == ("not_stated", REFUSAL)


@pytest.mark.parametrize("reply", [
    cited(chunk_id="made_up"),
    cited(chunk_id="sdg_0", page=7),   # a real chunk, but it was not among those sent
    cited(page=99),                    # right chunk, wrong page
    cited(page="29"),
    {"found": True, "answer": "300 ha", "citations": []},
    {"found": True, "answer": "300 ha",
     "citations": [{"chunk_id": "klk_0", "page": 29}, {"chunk_id": "made_up", "page": 1}]},
    {"found": True, "answer": "", "citations": [{"chunk_id": "klk_0", "page": 29}]},
    {"found": "false", "answer": "300 ha", "citations": []},
    "I think it is 300 ha.",
    "{not json}",
])
def test_bad_replies_are_not_shown_as_answers(reply):
    result = run(reply)
    assert result["status"] == "invalid"
    assert result["answer"] == REFUSAL
    assert result["citations"] == []
    assert result["problems"]
