"""Deterministic document fixtures.

Generated rather than committed. A 35-page PDF is ~100KB of binary that would sit
in git history forever and be impossible to review in a diff; a generator is
readable, produces byte-identical output on every machine, and lets a test say
exactly what it expects to find on page 20.

The real benchmark corpus is a different thing entirely -- genuine public-domain
documents fetched by ``scripts/fetch_corpus.py``. These fixtures exist so the
test suite runs offline and fast.
"""

from __future__ import annotations

import io

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

# The sentence planted on page 20 of the generated PDF. Distinctive on purpose:
# the page-citation test has to be able to prove it retrieved *that* page and not
# a neighbouring one that happens to discuss the same topic.
PAGE_20_MARKER = (
    "Employees based in the Manchester office receive a commuting allowance of "
    "1450 pounds per calendar year, claimable in two instalments."
)
PAGE_20_HEADING = "5.3 Commuting Allowance"
PDF_PAGE_COUNT = 35

# Varied per-page subject matter. Pages that differ only by a number are exactly
# the pattern the parser's repeated-furniture detector targets, so a fixture
# built that way would be classified as boilerplate -- correctly, and uselessly.
TOPICS = [
    "probation period",
    "notice period",
    "flexible working",
    "parental leave",
    "study support",
    "relocation assistance",
    "professional membership",
    "equipment provision",
    "travel booking",
    "overtime recording",
    "performance review",
    "grievance handling",
    "data retention",
    "site access",
    "sickness absence",
    "pension contribution",
    "share scheme",
    "long service award",
]


def build_pdf(page_count: int = PDF_PAGE_COUNT) -> bytes:
    """Build a multi-page policy-style PDF with a known marker on page 20."""
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, title="Fixture Handbook")
    styles = getSampleStyleSheet()
    story = []

    for page in range(1, page_count + 1):
        if page == 20:
            story.append(Paragraph(PAGE_20_HEADING, styles["Heading2"]))
            story.append(Paragraph(PAGE_20_MARKER, styles["BodyText"]))
            story.append(
                Paragraph(
                    "Claims submitted after the end of the following quarter are "
                    "not reimbursed. Receipts must accompany every claim.",
                    styles["BodyText"],
                )
            )
        else:
            topic = TOPICS[page % len(TOPICS)]
            story.append(Paragraph(f"{page}. {topic.title()}", styles["Heading2"]))
            story.append(
                Paragraph(
                    f"The {topic} provisions apply to all permanent staff. "
                    f"Requests relating to {topic} are handled by the relevant "
                    f"business partner within ten working days of submission.",
                    styles["BodyText"],
                )
            )
            story.append(
                Paragraph(
                    f"Where {topic} arrangements conflict with local regulations, "
                    f"the local requirement takes precedence and the exception is "
                    f"recorded centrally.",
                    styles["BodyText"],
                )
            )
        if page < page_count:
            story.append(PageBreak())

    document.build(story)
    return buffer.getvalue()


def build_docx() -> bytes:
    """Build a DOCX with real heading styles, a list and a table."""
    buffer = io.BytesIO()
    document = DocxDocument()
    document.add_heading("Expense Policy", level=1)
    document.add_paragraph("This policy applies to all permanent employees.")
    document.add_heading("Approval Limits", level=2)
    document.add_paragraph("Managers may approve claims up to 500 pounds.")
    document.add_paragraph("Receipts are required.", style="List Bullet")
    document.add_paragraph("Claims lapse after 90 days.", style="List Bullet")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Category"
    table.cell(0, 1).text = "Limit"
    table.cell(1, 0).text = "Travel"
    table.cell(1, 1).text = "1200"
    document.save(buffer)
    return buffer.getvalue()


MARKDOWN = """# Leave Policy

Employees accrue annual leave monthly.

## Annual Leave

Full-time staff receive 25 days per calendar year.

- Carry-over is capped at 5 days.
- Requests need two weeks notice.

Setext Heading
==============

Text under a setext heading.

```python
def accrual(months: int) -> float:
    return months * 2.08
```
"""

HTML = """<!doctype html>
<html><head><title>Handbook</title><style>.x{color:red}</style></head>
<body>
  <nav>Home | Policies | Contact</nav>
  <main>
    <h1>Security Policy</h1>
    <p>All laptops must be encrypted.</p>
    <h2>Passwords</h2>
    <ul><li>Minimum twelve characters.</li><li>Rotate on compromise.</li></ul>
    <pre>ssh-keygen -t ed25519</pre>
  </main>
  <footer>Copyright 2026</footer>
  <script>console.log("tracking")</script>
</body></html>
"""

CSV = """employee_number,department,location,annual_leave_days
E00001,Engineering,London,25
E00002,Finance,New York,22
E00003,Support,Manchester,25
"""

PLAIN_TEXT = """Remote Working Policy

Employees may work remotely up to three days per week.

Managers approve remote working arrangements. Arrangements are reviewed annually.
"""
