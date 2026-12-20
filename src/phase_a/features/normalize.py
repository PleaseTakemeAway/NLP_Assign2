"""Quantile normalization of linguistic features to [-1, 1] (decided 2026-11-28).

Each feature is mapped through its training-set empirical CDF to U(0, 1), then to [-1, 1]:
  - bounded, so it matches pykan's default grid_range [-1, 1];
  - robust to heavy tails/outliers (z-scores reached 79 sigma on HateXplain);
  - zero-inflated lexicon features keep their zeros at one point (-1 when 0 is the minimum)
    and spread the informative non-zero values;
  - monotone, so the direction of a feature effect (RQ1 alignment) is unchanged.
Values outside the training range are clipped to the boundary (HateCheck: at most 0.32% of values per feature).

Fit on training data only. The fitted quantile tables are saved as JSON so the transform is
reproducible, shareable with Phase B, and invertible for plotting shape functions on the raw axis.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

MAX_QUANTILES = 1000


class QuantileNormalizer:
    def __init__(self, feature_names: list[str]):
        self.feature_names = list(feature_names)
        self._qt: QuantileTransformer | None = None

    # --- fitting / transforming ------------------------------------------------------
    def fit(self, train: pd.DataFrame) -> "QuantileNormalizer":
        x = train[self.feature_names].to_numpy(dtype=float)
        self._qt = QuantileTransformer(
            n_quantiles=min(MAX_QUANTILES, len(x)), output_distribution="uniform", subsample=None
        ).fit(x)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        u = self._fitted().transform(df[self.feature_names].to_numpy(dtype=float))  # clips to [0, 1]
        return pd.DataFrame(2.0 * u - 1.0, columns=self.feature_names, index=df.index)

    def inverse_transform(self, z: pd.DataFrame) -> pd.DataFrame:
        """[-1, 1] -> raw feature units (piecewise-linear between stored quantiles)."""
        u = (np.clip(z[self.feature_names].to_numpy(dtype=float), -1.0, 1.0) + 1.0) / 2.0
        return pd.DataFrame(self._fitted().inverse_transform(u), columns=self.feature_names, index=z.index)

    # --- persistence -----------------------------------------------------------------
    def to_dict(self) -> dict:
        qt = self._fitted()
        return {
            "method": "quantile_uniform_to_[-1,1]",
            "feature_names": self.feature_names,
            "n_quantiles": int(qt.n_quantiles_),
            "references": qt.references_.tolist(),
            "quantiles": {n: qt.quantiles_[:, j].tolist() for j, n in enumerate(self.feature_names)},
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict()) + "\n")

    @classmethod
    def load(cls, path: Path) -> "QuantileNormalizer":
        d = json.loads(path.read_text())
        obj = cls(d["feature_names"])
        qt = QuantileTransformer(n_quantiles=d["n_quantiles"], output_distribution="uniform", subsample=None)
        qt.n_quantiles_ = d["n_quantiles"]
        qt.references_ = np.asarray(d["references"])
        qt.quantiles_ = np.column_stack([d["quantiles"][n] for n in obj.feature_names])
        qt.n_features_in_ = len(obj.feature_names)
        obj._qt = qt
        return obj

    def _fitted(self) -> QuantileTransformer:
        if self._qt is None:
            raise RuntimeError("QuantileNormalizer is not fitted")
        return self._qt
