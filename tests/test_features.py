import pytest
import spacy

from common.data import normalize_hatecheck
from phase_a.features.candidates import CANDIDATES
from phase_a.features.extract import custom_features, lftk_keys
from phase_a.features.lexicon import NgramLexicon


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


def test_normalize_hatecheck_matches_hatexplain_style():
    assert normalize_hatecheck("I don't HATE you, Muslims!") == "i dont hate you muslims"
    assert normalize_hatecheck("Women are great 😊.") == "women are great 😊"


def test_lexicon_matches_surface_and_lemma_ngrams(nlp):
    lex = NgramLexicon({"law": ["govern by", "law of"], "risk": ["as is", "own risk"]})
    doc = nlp("These terms are governed by the laws of Ireland and provided as is at your own risk.")
    assert lex.count(doc) == {"law": 2, "risk": 2}


def test_custom_features_basic_values(nlp):
    doc = nlp("We may not terminate your account.")
    f = custom_features(doc)
    words = 6  # We may not terminate your account (punctuation excluded)
    assert f["provider_pronoun_ratio"] == pytest.approx(1 / words)
    assert f["user_pronoun_ratio"] == pytest.approx(1 / words)
    assert f["modal_may_ratio"] == pytest.approx(1 / words)
    assert f["negation_ratio"] == pytest.approx(1 / words)
    assert f["mean_dep_length"] > 0


def test_passive_and_rare_words(nlp):
    f = custom_features(nlp("The account was terminated by the administrator."))
    assert f["passive_ratio"] > 0
    assert custom_features(nlp("the cat sat"))["rare_word_ratio"] == 0
    assert custom_features(nlp("perspicacious sesquipedalian"))["rare_word_ratio"] == 1


def test_candidates_have_unique_names_and_valid_lftk_keys():
    import lftk

    valid = {f["key"] for f in lftk.search_features(return_format="list_dict")}
    for dataset, feats in CANDIDATES.items():
        assert len({f.name for f in feats}) == len(feats), dataset
        assert set(lftk_keys(feats)) <= valid, dataset
