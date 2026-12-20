import numpy as np
import pytest

from common.data import load_split
from phase_b.crossfit import N_INNER, inner_folds


@pytest.mark.parametrize("fold", range(5))
def test_onestop_inner_folds_keep_articles_together(fold):
    split = load_split("onestop")
    train = split[split[f"split_f{fold}"] == "train"]
    inner = inner_folds("onestop", fold, train["sample_id"].to_numpy(), seed=0)
    assert sorted(set(inner)) == list(range(N_INNER))
    per_article = train.assign(inner=inner).groupby("group_id")["inner"].nunique()
    assert (per_article == 1).all()  # the three versions of an article share one inner fold


def test_random_inner_folds_are_balanced_and_seeded():
    ids = np.array([f"s{i}" for i in range(1000)])
    a, b = inner_folds("hatexplain", None, ids, seed=0), inner_folds("hatexplain", None, ids, seed=0)
    assert (a == b).all()
    assert np.bincount(a).min() >= 333
    assert not (a == inner_folds("hatexplain", None, ids, seed=1)).all()


def test_duplicate_texts_share_an_inner_fold():
    rng = np.random.default_rng(0)
    base = [f"clause {i}" for i in range(300)]
    texts = base + [t.upper() + "  " for t in rng.choice(base, 120)]  # same text after normalization
    ids = np.array([f"s{i}" for i in range(len(texts))])
    inner = inner_folds("unfair_tos", None, ids, seed=0, texts=texts)
    norm = [" ".join(t.lower().split()) for t in texts]
    per_text = {}
    for t, k in zip(norm, inner):
        per_text.setdefault(t, set()).add(int(k))
    assert all(len(v) == 1 for v in per_text.values())
    counts = np.bincount(inner, minlength=N_INNER)
    assert counts.max() - counts.min() <= 3  # still balanced in samples
    assert (inner == inner_folds("unfair_tos", None, ids, seed=0, texts=texts)).all()
