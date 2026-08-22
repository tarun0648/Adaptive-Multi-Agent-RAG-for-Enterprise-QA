# ADR 0004: Shape the permission model around pre-filtered retrieval

- **Status:** Accepted
- **Date:** 2026-08-22
- **Phase:** 2

## Context

Phase 3 must guarantee that a user can never retrieve a document chunk they lack
permission for. There are two ways to build that, and they are not equivalent.

**Retrieve then filter.** Search the vector store, then drop results the user may
not see. Simple, and quietly broken: the filtering happens after `top_k` has
already been chosen, so a user whose best semantic match is a forbidden chunk
gets fewer results than they should — and, worse, the number of results they get
back leaks how many forbidden documents matched their query. Reranking and
score-based cutoffs make it worse still.

**Filter then retrieve.** Push the access rule into the vector store's own query
as a payload filter, so forbidden chunks are never candidates. Correct at any
`k`, for any query, with no leakage. Qdrant supports this directly.

The second approach constrains the permission model: whatever a permission grant
means, it must be expressible as a payload predicate that can be computed
*before* the search runs, without the candidate rows in hand. That rules out
rules like "the user may read documents whose author is in their department" —
evaluating those needs a join per candidate.

## Decision

A permission grant names a **subject** (a user, or a whole role) and a
**resource** that is expressible as a Qdrant payload predicate:

- a specific document (`document_id` matches)
- a tag (`tags` contains)
- the whole organisation (no extra predicate beyond `org_id`)

`resolve_document_access()` collapses a user's grants into an `AccessScope`: an
`org_id`, an `all_documents` flag, a set of document ids and a set of tags. That
maps mechanically onto a Qdrant `Filter` — one `must` clause for the tenant, one
`should` group for the grants, and the whole search skipped when the scope is
empty.

Tags live in a `document_tags` join table rather than a JSON column, because the
resolution query asks "which documents carry any of these tags" and that needs an
index.

Blanket access (an auditor reading everything) is expressed as an
`ORGANISATION`-scoped grant row rather than as a special case in code. That keeps
resolution total: every user's access, including an admin's, comes out of the same
function, so there is no privileged path that skips the filter.

Database CHECK constraints enforce that a grant's subject and resource columns
agree with its declared types. A half-populated grant is a security bug, and
application-level validation is bypassed by every migration, script and direct SQL
statement.

## Consequences

**Good.** Access control is enforced by the vector store rather than by the
application remembering to check, which is the difference between a guarantee and
a convention. The rule is computed once per request and reused for listing
documents and for retrieval, so the two cannot disagree. Grants are data, so
changing who sees what is a row, not a deploy.

**Bad.** The model genuinely cannot express relationship-based rules
("my department's documents", "documents I authored"). Those would need either a
denormalised payload field maintained at ingest time or a per-candidate join, and
the latter is the design this ADR rejects. If such a rule is needed later, the
honest options are to add the attribute to the chunk payload or to accept a
post-filter for that specific case and document the leakage.

Expiry is evaluated at resolution time rather than by a cleanup job, so a lapsed
grant stops working immediately — but it also means every resolution carries a
timestamp comparison, and grants are never actually deleted unless someone does
it.

**Not yet built.** The Qdrant `Filter` translation itself lands in Phase 3. This
phase builds and tests the resolution; the docstring on `AccessScope` records the
exact filter it is meant to become, so the two cannot drift apart silently.
