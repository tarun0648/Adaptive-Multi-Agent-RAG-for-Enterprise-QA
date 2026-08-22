"""Fetch the public-domain corpus used for retrieval benchmarking.

The documents are **not committed**. They are several megabytes of unchanging
public-domain PDF, and a manifest of URLs plus SHA-256 digests makes them exactly
reproducible for anyone without carrying the bytes in git history.

Why real documents rather than generated ones: the retrieval numbers this corpus
produces are only meaningful if the text has the properties real documents have --
inconsistent heading conventions, page furniture repeated on every page, tables
flattened into prose, sentences that run across page boundaries. Generated corpora
are uniformly well-behaved, and a retriever tuned on them is tuned on a fiction.

Each digest is recorded on first download and verified afterwards, so a document
silently changing upstream is caught rather than quietly shifting the benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / "datasets" / "corpus"
MANIFEST = CORPUS_DIR / "manifest.json"
USER_AGENT = "argus-corpus-fetcher/0.1 (research project; contact via repository)"
TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class CorpusDocument:
    """One document in the benchmark corpus."""

    name: str
    url: str
    sha256: str
    description: str


# US federal government publications are public domain (17 U.S.C. Sec. 105).
# Publication 15 is chosen because it is genuinely the right *shape* for this
# system: 59 pages of employer policy prose covering payroll, benefits, leave and
# reporting obligations -- the sort of document an employee actually asks about.
DOCUMENTS = [
    CorpusDocument(
        name="irs-p15-employers-tax-guide.pdf",
        url="https://www.irs.gov/pub/irs-pdf/p15.pdf",
        sha256="b46c3622439d8521e3a0faca4cd5b5ece3451b526f65f06a5e38d5c9f804c88b",
        description="IRS Publication 15, Employer's Tax Guide (2026). Public domain.",
    ),
]


def digest(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(document: CorpusDocument, *, force: bool = False) -> tuple[Path, bool]:
    """Download one document if needed. Returns the path and whether it changed."""
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    target = CORPUS_DIR / document.name

    if target.exists() and not force:
        if digest(target) == document.sha256:
            return target, False
        sys.stderr.write(f"{document.name}: checksum mismatch, re-downloading\n")

    request = urllib.request.Request(document.url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
        target.write_bytes(response.read())

    actual = digest(target)
    if document.sha256 and actual != document.sha256:
        # The upstream document changed. Failing loudly matters: silently
        # accepting new bytes would move every benchmark number without anyone
        # noticing the corpus had shifted underneath them.
        raise SystemExit(
            f"{document.name}: expected sha256 {document.sha256}, got {actual}.\n"
            "The upstream document has changed. Update DOCUMENTS after checking "
            "what changed -- benchmark numbers are not comparable across corpus "
            "versions."
        )
    return target, True


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Fetch the benchmark corpus.")
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()

    records = []
    for document in DOCUMENTS:
        path, downloaded = fetch(document, force=args.force)
        size = path.stat().st_size
        records.append(
            {
                "name": document.name,
                "url": document.url,
                "sha256": digest(path),
                "size_bytes": size,
                "description": document.description,
            }
        )
        action = "downloaded" if downloaded else "cached"
        sys.stdout.write(f"{action:11} {document.name}  ({size / 1_048_576:.1f} MiB)\n")

    MANIFEST.write_text(json.dumps(records, indent=2) + "\n")
    sys.stdout.write(f"manifest    {MANIFEST}\n")


if __name__ == "__main__":
    main()
