from plantrag.retrieval import Retriever, companies_named, interleave, rrf

CHUNKS = [
    {"id": "klk_0", "company": "klk_2025", "text": "KLK external auditor is BDO PLT for the financial year"},
    {"id": "ioi_0", "company": "ioi_2025", "text": "IOI external auditor is BDO PLT for the financial year"},
    {"id": "sdg_0", "company": "sdguthrie_2025", "text": "SD Guthrie auditor is PricewaterhouseCoopers PLT"},
    {"id": "klk_1", "company": "klk_2025", "text": "KLK palm oil mills number thirty four across Malaysia and Indonesia"},
]


def test_rrf_rewards_items_that_both_lists_like():
    assert rrf([1, 2, 3], [3, 4, 1])[:2] == [1, 3]      # 1 and 3 are in both lists, so they beat 2 and 4
    assert set(rrf([1], [2])) == {1, 2}


def test_interleave_alternates_between_lists():
    assert interleave([["a1", "a2"], ["b1"]]) == ["a1", "b1", "a2"]


def test_companies_named():
    assert companies_named("Which has more mills, KLK or SD Guthrie?") == ["klk_2025", "sdguthrie_2025"]
    assert companies_named("What does IOI audit?") == ["ioi_2025"]
    assert len(companies_named("Which two of the three companies share an auditor?")) == 3
    assert companies_named("What is the stock code of Kuala Lumpur Kepong?") == ["klk_2025"]
    assert companies_named("ioigroup.com") == []          # 'ioi' inside a longer word must not count


def test_bm25_finds_the_right_chunk_first():
    R = Retriever(CHUNKS, mode="bm25")
    assert R.search("how many palm oil mills")[0] == 3


def test_per_company_search_puts_each_named_company_near_the_top():
    R = Retriever(CHUNKS, mode="bm25")
    order = R.search("auditor of KLK or IOI", per_company=True)
    assert {CHUNKS[i]["company"] for i in order[:2]} == {"klk_2025", "ioi_2025"}
