"""Lexicon matching over spaCy docs.

A pattern (single word or multiword phrase) matches a token span if it equals either the
lowercased surface tokens or the lowercased lemmas of that span. Matching both forms lets
lexicon authors write natural phrases ("as is", "governed by") or lemma forms ("by use")
without depending on how spaCy lemmatizes a phrase out of context.
"""

from __future__ import annotations

import csv
from collections import defaultdict

import yaml
from spacy.tokens import Doc

from common.data import RAW, ROOT

LEXICON_DIR = ROOT / "configs" / "phase_a" / "lexicons"

# HurtLex v1.2 categories grouped a priori by relevance to hate/offensive speech.
# Low-relevance categories (plants, professions, locations, social disadvantage,
# deadly sins, potentially negative connotations) are not used.
HURTLEX_GROUPS = {
    "ethnic_slur": ["ps"],            # negative stereotypes, ethnic slurs
    "derogatory": ["cds"],            # derogatory words
    "moral_defect": ["dmc"],          # moral and behavioural defects
    "disability": ["ddp", "ddf"],     # cognitive / physical disabilities
    "animal": ["an"],                 # animals
    "sexual": ["asm", "asf", "pr"],   # genitalia, prostitution
    "homophobic": ["om"],             # homosexuality-related
    "crime": ["re"],                  # felonies, immoral behaviour
}


class NgramLexicon:
    """Counts pattern matches per group in a spaCy Doc."""

    def __init__(self, groups: dict[str, list[str]]):
        self.patterns: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for group, phrases in groups.items():
            for phrase in phrases:
                key = tuple(phrase.lower().split())
                if key:
                    self.patterns[key].add(group)
        self.groups = list(groups)
        self.max_n = max((len(k) for k in self.patterns), default=1)

    def count(self, doc: Doc) -> dict[str, int]:
        tokens = [t for t in doc if not (t.is_space or t.is_punct)]
        lower = [t.lower_ for t in tokens]
        lemma = [t.lemma_.lower() for t in tokens]
        counts = dict.fromkeys(self.groups, 0)
        for n in range(1, self.max_n + 1):
            for i in range(len(tokens) - n + 1):
                matched = self.patterns.get(tuple(lower[i:i + n]), set()) | self.patterns.get(tuple(lemma[i:i + n]), set())
                for group in matched:
                    counts[group] += 1
        return counts


def load_hurtlex() -> NgramLexicon:
    path = RAW / "hurtlex" / "hurtlex_EN.tsv"
    by_category: dict[str, list[str]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["level"] == "conservative":  # exclude the noisier "inclusive" level
                by_category[row["category"]].append(row["lemma"])
    groups = {g: [w for c in cats for w in by_category[c]] for g, cats in HURTLEX_GROUPS.items()}
    return NgramLexicon(groups)


def load_yaml_lexicon(name: str, section: str) -> NgramLexicon:
    spec = yaml.safe_load((LEXICON_DIR / f"{name}.yaml").read_text())
    return NgramLexicon(spec[section])


def lexicon_version(name: str) -> str:
    return yaml.safe_load((LEXICON_DIR / f"{name}.yaml").read_text())["version"]
