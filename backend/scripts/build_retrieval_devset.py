"""Build and validate the retrieval development query set.

**This is not the Phase 8 evaluation dataset.** It is a small, page-labelled set
used to tune retrieval configuration before any agent exists, because agent
quality is bounded by retrieval quality and tuning them together makes it
impossible to tell which one moved. The evaluation benchmark -- with unanswerable
questions, human-verified ground truth and a calibrated judge -- is built in
Phase 8 and lives elsewhere.

**Labels are pages, not chunk ids, and that is the whole point.** The retrieval
sweep varies ``chunk_size``, which changes how many chunks a document produces
and what ids they get. A chunk-id label would therefore be valid for exactly one
configuration and silently meaningless for every other -- the comparison would be
measuring nothing. A page label survives re-chunking, so all configurations are
scored against the same ground truth.

Every item is validated against the actual corpus before it is written: each
labelled page must contain the keywords the question is about. An item that fails
validation is reported and excluded rather than shipped unverified.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from dataclasses import dataclass, field

from pypdf import PdfReader

CORPUS = pathlib.Path(__file__).resolve().parents[2] / "datasets" / "corpus"
DOCUMENT = CORPUS / "irs-p15-employers-tax-guide.pdf"
OUTPUT = pathlib.Path(__file__).resolve().parents[2] / "datasets" / "retrieval_dev_v1.jsonl"

# Page furniture repeated on every page of the source. Left in, it makes every
# page look like it contains every other page's boilerplate.
FURNITURE = ("Fileid:", "MUST be removed", "type and rule above")


@dataclass
class DevQuery:
    """One labelled retrieval query."""

    id: str
    question: str
    # Pages that genuinely answer the question. Hand-picked, then verified.
    relevant_pages: list[int]
    # Terms that must appear on every labelled page. This is what makes the
    # labelling checkable rather than asserted.
    required_keywords: list[str]
    category: str
    notes: str = ""
    warnings: list[str] = field(default_factory=list)


QUERIES = [
    DevQuery(
        "dev-001",
        "Who is a monthly schedule depositor?",
        [33],
        ["monthly schedule depositor"],
        "lookup",
    ),
    DevQuery(
        "dev-002",
        "When do I become a semiweekly schedule depositor?",
        [33],
        ["semiweekly schedule depositor"],
        "lookup",
    ),
    DevQuery(
        "dev-003",
        "What is the trust fund recovery penalty?",
        [36],
        ["trust fund recovery penalty"],
        "lookup",
    ),
    DevQuery(
        "dev-004",
        "What should I do if an employee gives me an invalid Form W-4?",
        [28],
        ["invalid form"],
        "procedural",
    ),
    DevQuery(
        "dev-005",
        "Where do I find the government per diem rates for meals and lodging?",
        [20],
        ["per diem"],
        "lookup",
    ),
    DevQuery(
        "dev-006",
        "How is third-party sick pay treated for withholding?",
        [41, 42],
        ["sick pay"],
        "multi_page",
    ),
    DevQuery(
        "dev-007",
        "What happens if an employee repays wages from a previous year?",
        [43],
        ["repayment"],
        "procedural",
    ),
    DevQuery(
        "dev-008",
        "What are the penalties for depositing employment taxes late?",
        [36],
        ["deposit penalt"],
        "lookup",
    ),
    DevQuery(
        "dev-009",
        "How do I pay employment taxes electronically?",
        [35, 36],
        ["eftps"],
        "procedural",
    ),
    DevQuery(
        "dev-010",
        "Are wages paid to my child subject to social security tax?",
        [16],
        ["child employed by parent"],
        "rare_term",
    ),
    DevQuery(
        "dev-011",
        "Who counts as a statutory employee?",
        [14, 15],
        ["statutory employee"],
        "definition",
    ),
    DevQuery(
        "dev-012",
        "What is backup withholding and when does it apply?",
        [39, 40],
        ["backup withholding"],
        "definition",
    ),
    DevQuery(
        "dev-013",
        "What is the social security wage base limit?",
        [29, 30],
        ["wage base"],
        "numeric",
    ),
    DevQuery(
        "dev-014",
        "How should supplemental wages such as bonuses be withheld?",
        [22, 23],
        ["supplemental wages"],
        "procedural",
    ),
    DevQuery(
        "dev-015", "How do employees report tips to their employer?", [23], ["tips"], "procedural"
    ),
    DevQuery(
        "dev-016", "When must I file Form 8027 for tip income?", [12], ["form 8027"], "deadline"
    ),
    DevQuery(
        "dev-017",
        "What is Additional Medicare Tax withholding?",
        [29],
        ["additional medicare tax"],
        "definition",
    ),
    DevQuery(
        "dev-018",
        "What records must an employer keep and for how long?",
        [9],
        ["recordkeeping"],
        "lookup",
    ),
    DevQuery(
        "dev-019", "What is a CPEO and what are its filing obligations?", [5], ["cpeo"], "rare_term"
    ),
    DevQuery(
        "dev-020",
        "How do I correct a previously filed employment tax return?",
        [41, 42],
        ["form 941-x"],
        "procedural",
    ),
    DevQuery(
        "dev-021",
        "What is the lookback period for determining my deposit schedule?",
        [32],
        ["lookback period"],
        "definition",
    ),
    DevQuery("dev-022", "When are paper Forms 1099 due to the IRS?", [12], ["1099"], "deadline"),
    DevQuery(
        "dev-023",
        "How are fractions-of-cents adjustments reported?",
        [41],
        ["fractions"],
        "rare_term",
    ),
    DevQuery(
        "dev-024",
        "What is the accuracy of deposits rule?",
        [31, 35],
        ["accuracy of deposits"],
        "rare_term",
    ),
]


def page_texts(path: pathlib.Path) -> list[str]:
    """Normalised, lowercased text for every page, one-based by index+1."""
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        body = "\n".join(line for line in raw.splitlines() if not any(f in line for f in FURNITURE))
        pages.append(re.sub(r"\s+", " ", body).strip().lower())
    return pages


def validate(query: DevQuery, pages: list[str]) -> bool:
    """Check every labelled page really contains what the question is about."""
    ok = True
    for page in query.relevant_pages:
        if page < 1 or page > len(pages):
            query.warnings.append(f"page {page} out of range")
            ok = False
            continue
        text = pages[page - 1]
        missing = [k for k in query.required_keywords if k.lower() not in text]
        if missing:
            query.warnings.append(f"page {page} missing {missing}")
            ok = False
    return ok


def main() -> None:
    """Validate every item and write the ones that pass."""
    if not DOCUMENT.exists():
        raise SystemExit(
            f"Corpus document missing: {DOCUMENT}\nRun: .venv/bin/python scripts/fetch_corpus.py"
        )

    pages = page_texts(DOCUMENT)
    accepted: list[DevQuery] = []
    rejected: list[DevQuery] = []
    for query in QUERIES:
        (accepted if validate(query, pages) else rejected).append(query)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w") as handle:
        for query in accepted:
            handle.write(
                json.dumps(
                    {
                        "id": query.id,
                        "question": query.question,
                        "document": DOCUMENT.name,
                        "relevant_pages": query.relevant_pages,
                        "required_keywords": query.required_keywords,
                        "category": query.category,
                        "notes": query.notes,
                    }
                )
                + "\n"
            )

    sys.stdout.write(f"corpus pages: {len(pages)}\n")
    sys.stdout.write(f"accepted:     {len(accepted)}\n")
    sys.stdout.write(f"rejected:     {len(rejected)}\n")
    for query in rejected:
        sys.stdout.write(f"  REJECTED {query.id}: {query.question}\n")
        for warning in query.warnings:
            sys.stdout.write(f"      {warning}\n")
    sys.stdout.write(f"written:      {OUTPUT}\n")
    if rejected:
        sys.stdout.write(
            "\nRejected items are excluded from the dataset. Fix the page labels "
            "and re-run rather than shipping an unverified label.\n"
        )


if __name__ == "__main__":
    main()
