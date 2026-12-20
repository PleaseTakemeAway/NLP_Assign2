"""Build model-ready, quantile-normalized feature tables for Phase A.

Inputs : data/processed/phase_a/<dataset>/candidates_v0.parquet (scripts/extract_features.py),
         configs/phase_a/features/*_v0.yaml, data/splits/, data/labels/
Outputs: data/processed/phase_a/<dataset>/features_v0[_f<k>].parquet  (git-ignored)
         data/processed/phase_a/<dataset>/normalizer_v0[_f<k>].json    (fitted on train only)

OneStopEnglish gets one table and one normalizer per CV fold (fit on that fold's train).
HateCheck is transformed with the HateXplain-train normalizer.

Usage:
    uv run python scripts/build_feature_tables.py
"""

from phase_a.features.table import build_all

if __name__ == "__main__":
    for line in build_all():
        print(line)
