"""Translating a user's permissions into a Qdrant payload filter.

This is the module ADR 0004 was written for. The rule it enforces:

    A user must be physically unable to retrieve a chunk they lack permission
    for -- not able to retrieve it and then have it removed.

The distinction is not pedantic. Post-filtering runs the search first, so
``top_k`` is spent on chunks the caller may not see; they get fewer results than
they should, and the *number* they get back leaks how many forbidden chunks
matched. Pushing the predicate into the search makes the forbidden chunks
non-candidates: correct at any ``k``, for any query, with no leakage.
"""

from __future__ import annotations

from qdrant_client.models import Condition, FieldCondition, Filter, MatchAny, MatchValue

from argus.permissions.scope import AccessScope
from argus.retrieval.models import AppliedFilter

PAYLOAD_ORG_ID = "org_id"
PAYLOAD_DOCUMENT_ID = "document_id"
PAYLOAD_CHUNK_ID = "chunk_id"
PAYLOAD_TAGS = "tags"
PAYLOAD_PAGE = "page_number"
PAYLOAD_HEADING = "heading"


def to_qdrant_filter(scope: AccessScope) -> Filter | None:
    """Build the payload filter for a resolved access scope.

    Returns ``None`` only when the scope grants nothing, which callers must treat
    as "return no results" -- never as "no filter". Confusing an empty filter with
    an absent one is how this class of bug ships.
    """
    if scope.is_empty:
        return None

    tenant = FieldCondition(key=PAYLOAD_ORG_ID, match=MatchValue(value=scope.org_id))

    if scope.all_documents:
        # Org-wide grant: tenancy is the only constraint.
        return Filter(must=[tenant])

    # Otherwise the caller needs a matching document id *or* a matching tag.
    # `should` is Qdrant's OR; combined with `must` it reads as
    # (org matches) AND (document matches OR tag matches).
    should: list[Condition] = []
    if scope.document_ids:
        should.append(
            FieldCondition(
                key=PAYLOAD_DOCUMENT_ID,
                match=MatchAny(any=sorted(scope.document_ids)),
            )
        )
    if scope.tags:
        should.append(FieldCondition(key=PAYLOAD_TAGS, match=MatchAny(any=sorted(scope.tags))))
    return Filter(must=[tenant], should=should)


def describe(scope: AccessScope) -> AppliedFilter:
    """Render the scope for the trace and the dashboard."""
    return AppliedFilter(
        org_id=scope.org_id,
        all_documents=scope.all_documents,
        document_ids=sorted(scope.document_ids),
        tags=sorted(scope.tags),
        denies_everything=scope.is_empty,
    )
