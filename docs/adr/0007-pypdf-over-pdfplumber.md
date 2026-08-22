# ADR 0007: pypdf for PDF extraction, and heuristic structure

- **Status:** Accepted
- **Date:** 2026-08-22
- **Phase:** 3

## Context

PDF is the format that matters most here — policies, handbooks and reports
arrive as PDF — and it is the format with the least structure. The file
describes glyph positions, not paragraphs, so any notion of "heading" or
"paragraph" is reconstructed by the parser rather than read from the file.

Two libraries were considered.

**pdfplumber** exposes per-character coordinates and font sizes. Heading
detection becomes a font-size comparison rather than a guess, and multi-column
layouts can be reflowed by column rather than interleaved. It is built on
pdfminer.six and is roughly an order of magnitude slower.

**pypdf** is pure Python, actively maintained, and fast. It gives text and page
boundaries and nothing else.

Extraction speed matters more than it looks. Phase 8's retrieval sweep re-ingests
the entire corpus once per chunking configuration, so parser cost is multiplied
by the size of the sweep, not paid once.

## Decision

**pypdf**, with heuristic structure detection.

The corpus this system targets — HR policy, handbooks, product documentation —
is overwhelmingly single-column prose, which is precisely the case where
pdfplumber's extra fidelity buys least. Headings are detected by shape: numbered
sections (`3.4.5`, `Section 4`, `Appendix B`), short all-caps or title-case lines
with no terminal punctuation.

Two behaviours were added after seeing real output:

**Repeated headers and footers are detected and removed.** Running furniture
repeats on every page and becomes dozens of near-identical chunks. This is not
theoretical: on the benchmark corpus, a chunk consisting of `"Page 20 of 59 …
MUST be removed before printing"` was the **top** retrieval result for a question
about per diem rates, ahead of the page that answered it. Detection is positional
and frequency-based (a line near the top or bottom of more than half the pages,
with digits normalised so `Page 3 of 59` and `Page 20 of 59` compare equal)
rather than pattern-based, so it generalises past one publisher's boilerplate.

**Furniture removal can never empty a page.** A document whose pages are
genuinely near-identical would otherwise have every line classified as furniture
and the page dropped. Losing content silently is far worse than keeping some
boilerplate, so the page is kept intact and a warning recorded.

## Consequences

**Good.** Ingestion is fast enough that a 59-page document reaches `indexed` in
about ten seconds on a laptop CPU, most of which is embedding rather than
parsing. Page numbers are exact, which is what makes citations checkable. No
compiled dependencies.

**Bad, and worth naming precisely.**

- **Multi-column layouts interleave.** pypdf emits text in content-stream order,
  so a two-column page produces alternating fragments from both columns. The
  resulting chunks are close to useless. Any corpus with academic-paper or
  newsletter layouts needs pdfplumber or a layout model.
- **Tables flatten into prose.** Row and column structure is lost. A question
  whose answer is a table cell will retrieve the surrounding text and may not
  contain the number.
- **Heading detection is a guess.** A document using bold-but-not-numbered
  headings, or sentence-case headings ending in a full stop, gets no headings at
  all — which costs retrieval quality, because the heading is prepended to the
  chunk before embedding.
- **Scanned pages yield nothing.** They are recorded as a warning on the document
  rather than failing it. OCR is out of scope.

**Reversible.** The parser registry selects by MIME type, so replacing the PDF
backend is one module. The golden-file tests pin the current output exactly, so
a swap would show up as a reviewable diff rather than as a silent change in
retrieval quality.
