import numpy as np
import pytest

from phase_a.experiment import CHECKPOINTS
from phase_a.faithfulness import (_top_mask, attribute, eval_set, faithfulness, rank_order, rowwise_spearman,
                                  target_proba, target_scores)
from phase_a.interpret import LoadedModel

ADDITIVE = ["A-hx-linear-fv0-s0", "A-hx-gam-fv0-s0", "A-hx-kan1-fv0-s0",
            "A-ut-linear-fv0-s0", "A-ut-gam-fv0-s0", "A-ut-kan1-fv0-s0", "A-ose-kan1-fv0-f0-s0"]


def _load(exp_id):
    if not (CHECKPOINTS / exp_id).exists():
        pytest.skip("checkpoints not available (run scripts/run_baselines.py)")
    return LoadedModel(exp_id)


def _subset(es, n=40):
    es.X, es.target, es.row = es.X[:n], es.target[:n], es.row[:n]
    return es


def test_rank_order_breaks_ties_randomly_but_keeps_magnitude_order():
    E = np.array([[0.0, -3.0, 1.0, 0.0, 0.0]])
    firsts = {tuple(rank_order(E, np.random.default_rng(s))[0, :2]) for s in range(20)}
    assert firsts == {(1, 2)}
    tails = {rank_order(E, np.random.default_rng(s))[0, 2] for s in range(50)}
    assert tails == {0, 3, 4}


def test_rowwise_spearman():
    A = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    r = rowwise_spearman(A, np.array([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]]))
    assert r[0] == pytest.approx(-1.0) and np.isnan(r[1])


@pytest.mark.parametrize("exp_id", ADDITIVE)
def test_native_attribution_is_exact_score_difference(exp_id):
    """Completeness: for additive models sum_i e_i(x) = score_t(x) - score_t(b)."""
    lm = _load(exp_id)
    es = _subset(eval_set(lm))
    E = attribute(lm, "native", es.X, es.target, es.b)
    ar = np.arange(len(es.X))
    diff = target_scores(lm, es.X)[ar, es.target] - target_scores(lm, es.b[None])[0, es.target]
    np.testing.assert_allclose(E.sum(axis=1), diff, atol=1e-3)


def test_ig_matches_native_for_one_layer_kan():
    lm = _load("A-hx-kan1-fv0-s0")
    es = _subset(eval_set(lm), 20)
    native = attribute(lm, "native", es.X, es.target, es.b)
    ig = attribute(lm, "ig", es.X, es.target, es.b)
    np.testing.assert_allclose(ig, native, atol=2e-3)


def test_faithfulness_limits():
    """Removing every feature gives p(x) - p(b); keeping every feature gives sufficiency 0."""
    lm = _load("A-hx-linear-fv0-s0")
    es = _subset(eval_set(lm))
    d = es.X.shape[1]
    order = rank_order(np.ones_like(es.X), np.random.default_rng(0))
    M = _top_mask(order, d)
    assert M.all()
    p0 = target_proba(lm, es.X, es.target)
    pb = target_proba(lm, np.repeat(es.b[None], len(es.X), 0), es.target)
    import phase_a.faithfulness as F

    old = F.KS
    F.KS = (d,)
    try:
        row = faithfulness(lm, es, np.ones_like(es.X), np.random.default_rng(0))[0]
    finally:
        F.KS = old
    assert row["comprehensiveness"] == pytest.approx(np.mean(p0 - pb), abs=1e-6)
    assert row["sufficiency"] == pytest.approx(0.0, abs=1e-6)
