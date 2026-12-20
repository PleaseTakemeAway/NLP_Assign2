import numpy as np
import pandas as pd
import pytest

from phase_a.features.normalize import QuantileNormalizer
from phase_a.features.table import load_table, normalizer_path, table_path


@pytest.fixture()
def train():
    rng = np.random.default_rng(0)
    zero_inflated = np.where(rng.random(2000) < 0.8, 0.0, rng.exponential(0.1, 2000))
    return pd.DataFrame({"sparse": zero_inflated, "dense": rng.lognormal(1.0, 1.0, 2000)})


def test_bounded_monotone_and_clipped(train):
    norm = QuantileNormalizer(["sparse", "dense"]).fit(train)
    z = norm.transform(train)
    assert z.min().min() >= -1 and z.max().max() <= 1
    order = np.argsort(train["dense"].to_numpy())
    assert np.all(np.diff(z["dense"].to_numpy()[order]) >= 0)  # monotone
    outside = pd.DataFrame({"sparse": [-5.0, 99.0], "dense": [-1.0, 1e9]})
    assert norm.transform(outside).to_numpy().tolist() == [[-1.0, -1.0], [1.0, 1.0]]


def test_zero_inflated_zeros_collapse_to_one_point(train):
    z = QuantileNormalizer(["sparse", "dense"]).fit(train).transform(train)
    assert z.loc[train["sparse"] == 0, "sparse"].nunique() == 1


def test_save_load_roundtrip_and_inverse(train, tmp_path):
    norm = QuantileNormalizer(["sparse", "dense"]).fit(train)
    norm.save(tmp_path / "n.json")
    loaded = QuantileNormalizer.load(tmp_path / "n.json")
    pd.testing.assert_frame_equal(norm.transform(train), loaded.transform(train))
    dense = train[["dense"]].assign(sparse=0.0)
    back = loaded.inverse_transform(loaded.transform(dense))
    np.testing.assert_allclose(back["dense"], dense["dense"], rtol=1e-2)


built = pytest.mark.skipif(not table_path("hatexplain").exists(),
                           reason="run scripts/build_feature_tables.py first")


@built
def test_normalizer_fitted_on_train_only():
    # On the training rows a quantile transform is ~uniform; refitting on train must reproduce it.
    norm = QuantileNormalizer.load(normalizer_path("hatexplain"))
    raw = pd.read_parquet(table_path("hatexplain").parent / "candidates_v0.parquet")
    train_ids = set(load_table("hatexplain", "train").sample_id)
    raw_train = raw[raw["sample_id"].isin(train_ids)]
    refit = QuantileNormalizer(norm.feature_names).fit(raw_train)
    np.testing.assert_allclose(norm.transform(raw_train), refit.transform(raw_train))


@built
def test_load_table_shapes():
    t = load_table("unfair_tos", "test")
    assert t.X.shape == (1607, len(t.feature_names)) and t.y.shape == (1607, 8)
    o = load_table("onestop", "train", fold=0)
    assert o.X.shape[1] == 24 and set(np.unique(o.y)) == {0, 1, 2}
    with pytest.raises(ValueError):
        load_table("onestop", "train")
