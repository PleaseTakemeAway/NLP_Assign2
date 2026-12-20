"""Smoke test for the experiment environment.

Checks that the core Phase A stack imports and runs end to end:
spaCy + LFTK feature extraction, pykan (fit / grid extension / prune),
EBM and pyGAM, and the post-hoc explanation libraries.

Usage:
    uv run python scripts/check_env.py
"""

import importlib.metadata as md
import platform
import tempfile
import warnings

warnings.filterwarnings("ignore")

PACKAGES = [
    "torch", "numpy", "scipy", "pandas", "scikit-learn", "spacy", "en-core-web-sm",
    "lftk", "wordfreq", "pykan", "interpret-core", "pygam", "shap", "captum", "datasets",
]


def check_versions() -> None:
    print(f"python        {platform.python_version()}")
    for name in PACKAGES:
        print(f"{name:13} {md.version(name)}")


def check_features() -> None:
    import lftk
    import spacy

    nlp = spacy.load("en_core_web_sm")
    doc = nlp("The committee, which had been debating the proposal for several hours, finally reached a decision.")
    extractor = lftk.Extractor(docs=doc)
    feats = extractor.extract()
    assert len(feats) > 0, "LFTK returned no features"
    print(f"[ok] spaCy + LFTK: {len(feats)} features extracted")


def check_kan(device: str) -> None:
    import torch
    from kan import KAN

    g = torch.Generator().manual_seed(0)
    x = torch.rand(400, 4, generator=g) * 2 - 1
    y = ((x[:, 0] * x[:, 1] + x[:, 2]) > 0).long()
    ds = {
        "train_input": x[:300].to(device), "train_label": y[:300].to(device),
        "test_input": x[300:].to(device), "test_label": y[300:].to(device),
    }
    loss_fn = torch.nn.CrossEntropyLoss()
    # pykan 0.2.8 always writes logs on refine()/prune(), so give it a writable ckpt_path.
    with tempfile.TemporaryDirectory() as ckpt:
        model = KAN(width=[4, 3, 2], grid=5, k=3, seed=0, device=device, ckpt_path=ckpt)
        model.fit(ds, opt="Adam", lr=1e-2, steps=50, lamb=1e-3, loss_fn=loss_fn, log=10**9)
        model = model.refine(10)  # grid extension
        model.fit(ds, opt="Adam", lr=1e-2, steps=20, lamb=1e-3, loss_fn=loss_fn, log=10**9)
        model(ds["train_input"])
        model = model.prune()
        acc = (model(ds["test_input"]).argmax(1) == ds["test_label"]).float().mean().item()
    print(f"[ok] pykan on {device}: fit + refine + prune, toy test acc={acc:.2f}")


def check_gam() -> None:
    import numpy as np
    from interpret.glassbox import ExplainableBoostingClassifier
    from pygam import LogisticGAM

    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(400, 4))
    y = (x[:, 0] + np.sin(3 * x[:, 1]) > 0).astype(int)
    ebm = ExplainableBoostingClassifier(interactions=0, random_state=0).fit(x[:300], y[:300])
    assert len(ebm.term_features_) == 4, "EBM should have only main-effect terms"
    gam = LogisticGAM().fit(x[:300], y[:300])
    print(f"[ok] EBM (additive) acc={ebm.score(x[300:], y[300:]):.2f}, pyGAM acc={gam.accuracy(x[300:], y[300:]):.2f}")


def main() -> None:
    import torch

    check_versions()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device        {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    check_features()
    check_kan(device)
    check_gam()
    import captum  # noqa: F401
    import shap  # noqa: F401
    print("[ok] shap, captum import")
    print("Environment check passed.")


if __name__ == "__main__":
    main()
