"""Extract candidate linguistic features (raw, un-normalized values).

The fixed extractor psi(t) of Phase A: spaCy parse -> LFTK + custom features.
Normalization is NOT done here; it is fitted on training data only at training time.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import pandas as pd
from spacy.tokens import Doc

from phase_a.features.candidates import CANDIDATES, Feature

SPACY_MODEL = "en_core_web_sm"
RARE_ZIPF_THRESHOLD = 3.0  # Zipf 3.0 = once per million words
SUBCLAUSE_DEPS = {"advcl", "ccomp", "xcomp", "acl", "relcl", "csubj", "csubjpass"}
NEGATION_WORDS = {"not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "nowhere", "without", "n't", "nt"}
PRONOUNS = {
    "first_singular_ratio": {"i", "me", "my", "mine", "myself", "im"},
    "first_plural_ratio": {"we", "us", "our", "ours", "ourselves"},
    "second_person_ratio": {"you", "your", "yours", "yourself", "yourselves", "u", "ur"},
    "third_plural_ratio": {"they", "them", "their", "theirs", "themselves"},
}
PRONOUNS["provider_pronoun_ratio"] = PRONOUNS["first_plural_ratio"]
PRONOUNS["user_pronoun_ratio"] = PRONOUNS["second_person_ratio"] - {"u", "ur"}
PLACEHOLDER = re.compile(r"<(\w+)>")


def _is_emoji(token_text: str) -> bool:
    return any(ord(ch) >= 0x1F000 or 0x2600 <= ord(ch) <= 0x27BF for ch in token_text)


@lru_cache(maxsize=200_000)
def _zipf(word: str) -> float:
    from wordfreq import zipf_frequency

    return zipf_frequency(word, "en")


def _tree_depth(token) -> int:
    depth = 0
    while token.head.i != token.i:
        token = token.head
        depth += 1
    return depth


def custom_features(doc: Doc, n_user_mentions: int = 0, lexicons: dict | None = None) -> dict[str, float]:
    """Features computed directly from the spaCy parse (no LFTK)."""
    words = [t for t in doc if not (t.is_punct or t.is_space)]
    nw = max(len(words), 1)
    alpha = [t for t in words if t.is_alpha]
    verbs = sum(t.pos_ == "VERB" for t in words)
    dep_lengths = [abs(t.i - t.head.i) for t in words if t.head.i != t.i]
    sent_depths = [max((_tree_depth(t) for t in sent), default=0) for sent in doc.sents]

    feats: dict[str, float] = {
        "mean_dep_length": sum(dep_lengths) / len(dep_lengths) if dep_lengths else 0.0,
        "mean_tree_depth": sum(sent_depths) / len(sent_depths) if sent_depths else 0.0,
        "subclause_ratio": sum(t.dep_ in SUBCLAUSE_DEPS for t in words) / nw,
        "passive_ratio": sum(t.dep_ == "auxpass" for t in words) / max(verbs, 1),
        "negation_ratio": sum(t.dep_ == "neg" or t.lower_ in NEGATION_WORDS for t in words) / nw,
        "rare_word_ratio": (sum(_zipf(t.lower_) < RARE_ZIPF_THRESHOLD for t in alpha) / len(alpha)) if alpha else 0.0,
        "emoji_ratio": sum(_is_emoji(t.text) for t in words) / nw,
        "user_mention_ratio": n_user_mentions / nw,
        "modal_may_ratio": sum(t.lower_ == "may" and t.tag_ == "MD" for t in words) / nw,
        "modal_obligation_ratio": sum(t.lower_ in {"shall", "must"} and t.tag_ == "MD" for t in words) / nw,
    }
    for name, vocab in PRONOUNS.items():
        feats[name] = sum(t.lower_ in vocab for t in words) / nw
    for prefix, lexicon in (lexicons or {}).items():
        for group, count in lexicon.count(doc).items():
            feats[f"{prefix}_{group}"] = count / nw
    return feats


def lftk_keys(features: list[Feature]) -> list[str]:
    keys = set()
    for f in features:
        if f.source.startswith("lftk:"):
            keys.update(f.source.removeprefix("lftk:").split("/"))
    return sorted(keys)


def _resolve_lftk(feature: Feature, values: dict[str, float]) -> float:
    expr = feature.source.removeprefix("lftk:")
    if "/" in expr:
        num, den = expr.split("/")
        return values[num] / values[den] if values[den] else 0.0
    return values[expr]


# --- Worker process state ------------------------------------------------------------
_W: dict = {}


def _init_worker(dataset: str) -> None:
    import spacy

    from phase_a.features.lexicon import load_hurtlex, load_yaml_lexicon

    _W["nlp"] = spacy.load(SPACY_MODEL)
    _W["features"] = CANDIDATES[dataset]
    lexicons = {}
    if dataset in ("hatexplain", "hatecheck"):
        lexicons = {"hurtlex": load_hurtlex(), "identity": load_yaml_lexicon("identity_terms", "groups")}
    elif dataset == "unfair_tos":
        lexicons = {"kw": load_yaml_lexicon("unfair_tos", "categories")}
        general = load_yaml_lexicon("unfair_tos", "general")
        lexicons["kw_general"] = general
    _W["lexicons"] = lexicons


def _rename_general(feats: dict[str, float]) -> dict[str, float]:
    # kw_general_<group> -> kw_<group> (discretion, conditional)
    return {(k.replace("kw_general_", "kw_", 1) if k.startswith("kw_general_") else k): v for k, v in feats.items()}


def _process_chunk(texts: list[str]) -> list[dict[str, float]]:
    import lftk

    nlp, features = _W["nlp"], _W["features"]
    mentions = [len([m for m in PLACEHOLDER.findall(t) if m == "user"]) for t in texts]
    # HateXplain placeholders "<user>", "<number>" -> plain words so spaCy keeps one token.
    docs = list(nlp.pipe([PLACEHOLDER.sub(r"\1", t) for t in texts], batch_size=64))
    extractor = lftk.Extractor(docs=docs)
    # round_decimal=None would round to integers inside LFTK (round(x, None)); keep 6 decimals.
    extractor.customize(stop_words=True, punctuations=False, round_decimal=6)
    lftk_values = extractor.extract(features=lftk_keys(features))
    if isinstance(lftk_values, dict):  # single doc
        lftk_values = [lftk_values]

    rows = []
    for doc, n_user, lv in zip(docs, mentions, lftk_values):
        custom = _rename_general(custom_features(doc, n_user, _W["lexicons"]))
        row = {}
        for f in features:
            row[f.name] = _resolve_lftk(f, lv) if f.source.startswith("lftk:") else custom[f.name]
        rows.append(row)
    return rows


def extract_candidates(dataset: str, texts: pd.DataFrame, workers: int | None = None,
                       chunk_size: int = 100) -> pd.DataFrame:
    """texts: DataFrame[sample_id, text] -> DataFrame[sample_id, <candidate features>]."""
    workers = workers or max(1, min(16, (os.cpu_count() or 2) - 2))
    chunks = [texts["text"].iloc[i:i + chunk_size].tolist() for i in range(0, len(texts), chunk_size)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(dataset,)) as pool:
        rows = [row for chunk_rows in pool.map(_process_chunk, chunks) for row in chunk_rows]
    out = pd.DataFrame(rows, columns=[f.name for f in CANDIDATES[dataset]])
    out.insert(0, "sample_id", texts["sample_id"].to_numpy())
    return out
