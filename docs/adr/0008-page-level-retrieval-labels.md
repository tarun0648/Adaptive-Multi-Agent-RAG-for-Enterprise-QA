# ADR 0008: Label retrieval relevance by page, not by chunk

- **Status:** Accepted
- **Date:** 2026-08-22
- **Phase:** 3

## Context

Retrieval is benchmarked on its own, before any agent exists, because agent
quality is bounded by retrieval quality: if the passage that answers a question
never enters the context, no amount of reasoning recovers it. Tuning both at once
makes it impossible to attribute a change to either.

That benchmark needs ground truth: for each query, which retrieved results count
as correct. The obvious choice is to label the relevant **chunk ids**.

It does not work here. The whole point of the benchmark is to compare
configurations, and one of the variables is `chunk_size`. Changing it changes how
many chunks a document produces and what ids they receive. A chunk-id label would
be valid for exactly one configuration and silently meaningless for every other —
the comparison would produce a clean-looking table of numbers that measured
nothing.

## Decision

**Relevance is labelled at the page level.** A retrieved chunk counts as relevant
if it comes from a page the query is labelled with. Pages are a property of the
source document, so the labels survive re-chunking, re-embedding and re-ranking,
and all configurations are scored against identical ground truth.

Consequences for the metrics themselves:

- **Recall@k and nDCG@10 deduplicate pages.** Several chunks from one relevant
  page are one relevant item, not several.
- **Precision@k stays chunk-level.** It answers "how much of the context handed
  to the model is on-topic", and for that question a second chunk from the same
  relevant page genuinely is a second useful slot. Note the ceiling this creates:
  most items have one or two relevant pages, so precision@5 cannot exceed roughly
  0.4 by construction, and comparing it across datasets is meaningless.

**Every label is verified against the corpus by code** before the dataset is
written — each labelled page must contain the keywords the question is about.
Four of the first twenty-four items had wrong page numbers and were rejected by
that check rather than shipped.

## Consequences

**Good.** Configurations are genuinely comparable. The dataset outlives every
chunking change. Labelling is cheap enough to do by hand and checkable enough to
trust.

**Bad.** Page-level relevance is coarser than the truth. A page containing both
the answer and three unrelated paragraphs is marked wholly relevant, so a
retriever that returns the right page but the wrong paragraph on it scores as
correct. That inflates every configuration equally, so comparisons remain valid
while absolute numbers are optimistic — and the absolute numbers should not be
quoted as though they were accuracy.

It also does not transfer to formats without pages. DOCX, HTML and Markdown have
no pagination, so a benchmark over those would need section-level labels.

**Not the evaluation dataset.** This is a 24-question development set for tuning
retrieval. The Phase 8 benchmark — with unanswerable questions, human-verified
ground truth and a calibrated judge — measures architectures, not retrievers, and
is built separately. Numbers from this set do not belong in the README's results
table and are not research results.
