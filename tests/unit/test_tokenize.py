from ragwatch.index.tokenize import normalize, reference_tokens, tokenize


def test_references_become_canonical_tokens():
    assert reference_tokens(normalize("Art. 5(1)(f) and Article 6(2), recital 47, Annex III")) == [
        "ref_art_5",
        "ref_art_5_1",
        "ref_art_5_1_f",
        "ref_art_6",
        "ref_art_6_2",
        "ref_rct_47",
        "ref_anx_iii",
    ]


def test_tokenize_drops_stopwords_and_keeps_reference_tokens():
    tokens = tokenize("Is emotion recognition prohibited under Article 5(1)(f)?")
    assert "is" not in tokens and "under" not in tokens
    assert {"emotion", "recognition", "prohibited", "ref_art_5_1_f"} <= set(tokens)


def test_normalize_folds_case_and_curly_quotes():
    assert normalize("‘AI System’") == "'ai system'"
