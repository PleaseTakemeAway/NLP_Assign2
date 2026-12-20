"""Download the raw benchmark datasets into data/raw/ at pinned revisions.

Every source is pinned to a fixed commit (GitHub) or revision (Hugging Face Hub)
and verified with a SHA-256 checksum, so all team members get identical bytes.
data/raw/ is git-ignored; see data/README.md for sources and licenses.

Usage:
    uv run python scripts/download_data.py                 # all datasets
    uv run python scripts/download_data.py hatexplain      # selected datasets
    uv run python scripts/download_data.py --print-hashes  # skip verification, print hashes
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

ONESTOP_COMMIT = "37f8db3945cd2f3cc0caafe45674147b224349be"
HATEXPLAIN_COMMIT = "01d742279dac941981f53806154481c0e15ee686"
HATECHECK_COMMIT = "3490854f969111a32c55c05f0d9788b471337fa9"
LEXGLUE_REVISION = "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c"
HURTLEX_COMMIT = "d4d5cf1199c09868486f978fcea58af0e8936a1e"


@dataclass(frozen=True)
class Source:
    url: str
    dest: str  # path relative to data/raw/<dataset>/
    sha256: str
    extract: tuple[str, ...] = ()  # for .tar.gz archives: path prefixes to extract (others are skipped)


GH_RAW = "https://raw.githubusercontent.com"
HF = "https://huggingface.co/datasets/coastalcph/lex_glue/resolve"

DATASETS: dict[str, list[Source]] = {
    "onestop": [
        Source(
            f"https://github.com/nishkalavallabhi/OneStopEnglishCorpus/archive/{ONESTOP_COMMIT}.tar.gz",
            "OneStopEnglishCorpus.tar.gz",
            "318f283c673b88b3ddf32bcc0b3ce627635de902168ba85bb6cf47a597ecfa0b",
            # Raw texts only; the repo also ships ~360 MB of CoreNLP/parse outputs we do not need.
            extract=("Texts-SeparatedByReadingLevel/", "README.md", "LICENSE.markdown"),
        ),
    ],
    "hatexplain": [
        Source(f"{GH_RAW}/hate-alert/HateXplain/{HATEXPLAIN_COMMIT}/Data/dataset.json", "dataset.json", "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb"),
        Source(f"{GH_RAW}/hate-alert/HateXplain/{HATEXPLAIN_COMMIT}/Data/post_id_divisions.json", "post_id_divisions.json", "c2fb0d89862e7897b11ea3e9380753f15a793482b4b70ad0532dfb1212212835"),
        Source(f"{GH_RAW}/hate-alert/HateXplain/{HATEXPLAIN_COMMIT}/Data/README.md", "README.md", "dc7d1cc4a8e42ecfe73802434dcf55938196ee0f5c4f30eabc0e97119d6095ce"),
    ],
    "hatecheck": [
        Source(f"{GH_RAW}/paul-rottger/hatecheck-data/{HATECHECK_COMMIT}/test_suite_cases.csv", "test_suite_cases.csv", "ecf0dc1e93fccc90b6f880e632b19e635c0f0a68b3157915a9e20b6938f121cf"),
        Source(f"{GH_RAW}/paul-rottger/hatecheck-data/{HATECHECK_COMMIT}/README.md", "README.md", "4b609fe3c0978c03d70c6db19eafb5cd74664c69608a6a7a4de5a6cfff4f2531"),
    ],
    # Lexicon (not a benchmark): HurtLex v1.2 English, used for HateXplain/HateCheck features.
    # License: CC BY-NC-SA 4.0 (non-commercial research use).
    "hurtlex": [
        Source(f"{GH_RAW}/valeriobasile/hurtlex/{HURTLEX_COMMIT}/lexica/EN/1.2/hurtlex_EN.tsv", "hurtlex_EN.tsv", "a734820a63c87994781d182692e6dc7ec262c402016971a7fa31946ced0d470c"),
    ],
    "unfair_tos": [
        Source(f"{HF}/{LEXGLUE_REVISION}/unfair_tos/{split}-00000-of-00001.parquet", f"{split}.parquet", digest)
        for split, digest in (
            ("train", "09d6d53aa05a1338d399da97f36cae171ca0a85990402318d134a8c668c86182"),
            ("validation", "6429ccec1085241b05083880fb73548361bc8fd05a6764152f9b8e43e4c177e6"),
            ("test", "cf3a30be32f5635bc269b12685290a27b144ad837391e776a2070ff0c3a521c4"),
        )
    ],
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(archive: Path, target: Path, prefixes: tuple[str, ...]) -> None:
    """Extract selected files from a GitHub tarball, dropping its top-level '<repo>-<sha>/' dir."""
    with tarfile.open(archive) as tar:
        members = []
        for m in tar.getmembers():
            parts = Path(m.name).parts[1:]
            if not parts or not m.isfile() or parts[-1] == ".DS_Store":
                continue
            rel = "/".join(parts)
            if rel.startswith(prefixes):
                m.name = rel
                members.append(m)
        tar.extractall(target, members=members, filter="data")


def fetch(name: str, src: Source, print_hashes: bool) -> None:
    out_dir = RAW_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Temp dir inside out_dir so the final rename never crosses filesystems.
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp_path = Path(tmp) / Path(src.dest).name
        req = urllib.request.Request(src.url, headers={"User-Agent": "dataset-downloader"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
        digest = sha256_of(tmp_path)
        if print_hashes:
            print(f"  {src.dest}: sha256={digest}")
        elif digest != src.sha256:
            raise SystemExit(f"Checksum mismatch for {name}/{src.dest}: expected {src.sha256}, got {digest}")
        if src.extract:
            safe_extract(tmp_path, out_dir, src.extract)
        else:
            tmp_path.replace(out_dir / src.dest)
    print(f"[ok] {name}/{src.dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"datasets to download (default: all of {', '.join(DATASETS)})")
    parser.add_argument("--print-hashes", action="store_true", help="print SHA-256 instead of verifying")
    args = parser.parse_args()
    if unknown := set(args.datasets) - set(DATASETS):
        parser.error(f"unknown dataset(s): {', '.join(sorted(unknown))}")
    for name in args.datasets or DATASETS:
        for src in DATASETS[name]:
            fetch(name, src, args.print_hashes)
    print(f"Done. Files are in {RAW_DIR}", file=sys.stderr)


if __name__ == "__main__":
    main()
