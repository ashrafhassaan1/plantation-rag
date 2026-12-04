from plantrag.textutil import norm, tokens


def test_norm_straightens_quotes_and_whitespace():
    assert norm("KLK’s  “palms”\n stood") == 'klk\'s "palms" stood'


def test_tokens_split_numbers_and_words():
    assert tokens("355,828 hectares, BDO PLT") == ["355", "828", "hectares", "bdo", "plt"]
