import numpy as np
import pytest
import torch

from phase_a.experiment import CHECKPOINTS
from phase_a.features.table import load_table
from phase_a.interpret import LoadedModel, direction

RUNS = ["A-hx-kan1-fv0-s0", "A-hx-gam-fv0-s0", "A-hx-linear-fv0-s0", "A-ut-kan1-fv0-s0", "A-ut-gam-fv0-s0"]


def test_direction_thresholds():
    z = np.linspace(-1, 1, 5)
    assert direction(z, z)[1] == "+"
    assert direction(z, -z)[1] == "-"
    assert direction(z, np.zeros(5))[1] == "flat"
    assert direction(np.array([-1.0, 1.0]), np.array([0.0, 2.0]))[1] == "+"


@pytest.mark.parametrize("exp_id", RUNS)
def test_native_terms_reconstruct_logits(exp_id):
    """RQ1 relies on native shape functions being an exact additive decomposition of the logits."""
    if not (CHECKPOINTS / exp_id).exists():
        pytest.skip("checkpoints not available (run scripts/run_baselines.py)")
    lm = LoadedModel(exp_id)
    X = load_table(lm.dataset, "val", lm.fold).X[:50]
    d = X.shape[1]
    total = sum(np.stack([lm.native_terms(i, X[j:j + 1, i], d)[0] for j in range(len(X))]) for i in range(d))

    if lm.model == "kan1":
        with torch.no_grad():
            logits = lm.est(torch.tensor(X)).numpy()
    elif lm.task == "multilabel":
        logits = np.column_stack([m.decision_function(X) for m in lm.est])
    else:
        logits = lm.est.decision_function(X)
    if lm.task == "multiclass":
        # Native terms are centred across classes. Centring removes the mean intercept but not the
        # per-class intercept differences (b_c - mean b), so logits - terms is constant per class.
        logits = logits - logits.mean(axis=1, keepdims=True)
    diff = logits - total
    np.testing.assert_allclose(diff, np.broadcast_to(diff[:1], diff.shape), atol=1e-4)
