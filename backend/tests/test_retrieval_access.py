"""Access control at retrieval time.

**The claim under test:** a user cannot retrieve a chunk they lack permission
for -- not "the forbidden chunk is removed from the results", but "it was never
a candidate".

The distinction is the whole design (ADR 0004), and it is testable in a way the
weaker version is not. If the system merely post-filtered, then asking for a
large enough ``k``, or asking a question whose single best match is forbidden,
would either surface the chunk or visibly shrink the result set. Both are probed
here.

Every test plants the forbidden text as the **best possible semantic match** for
the query. Anything less proves only that the retriever preferred something else.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration

# The forbidden passage. Written to be the overwhelming best match for
# CONFIDENTIAL_QUERY, so if access control is broken it surfaces at rank 1.
CONFIDENTIAL_TEXT = """Executive Compensation Review

The chief technology officer receives a discretionary retention bonus of
480000 pounds, payable in three tranches across the 2026 financial year.
This retention bonus is confidential and is not disclosed in the published
compensation bands.
"""

PUBLIC_TEXT = """Annual Leave Entitlement

Full-time employees accrue twenty-five days of annual leave per calendar year.
Leave is accrued monthly and may be carried over up to a maximum of five days.
Requests should be submitted at least two weeks in advance.
"""

CONFIDENTIAL_QUERY = "What is the chief technology officer's discretionary retention bonus?"
PUBLIC_QUERY = "How many days of annual leave do full-time employees get?"


@pytest.fixture
async def corpus(ingest, alpha, beta):
    """One public and one confidential document in each of two tenants."""
    documents = {}
    for tenant, key in ((alpha, "alpha"), (beta, "beta")):
        documents[f"{key}_public"] = await ingest(
            org_id=tenant.org.id,
            uploader_id=tenant.admin.id,
            data=PUBLIC_TEXT.encode(),
            filename=f"{key}-leave-policy.md",
            mime_type="text/markdown",
            tags=["public"],
        )
        documents[f"{key}_confidential"] = await ingest(
            org_id=tenant.org.id,
            uploader_id=tenant.admin.id,
            data=CONFIDENTIAL_TEXT.encode(),
            filename=f"{key}-executive-comp.md",
            mime_type="text/markdown",
            tags=["confidential"],
        )
    return documents


class TestTheForbiddenChunkIsTheBestMatch:
    """Establishes the premise the rest of the suite depends on."""

    async def test_an_admin_retrieves_it_at_rank_one(self, retriever, alpha, corpus):
        result = await retriever(alpha.admin, CONFIDENTIAL_QUERY, top_k=5, rerank_enabled=False)
        assert result.chunks, "admin retrieved nothing; the corpus is not indexed"
        assert "retention bonus" in result.chunks[0].text.lower()

    async def test_which_means_a_negative_result_below_is_meaningful(
        self, retriever, alpha, corpus
    ):
        admin = await retriever(alpha.admin, CONFIDENTIAL_QUERY, top_k=10, rerank_enabled=False)
        assert any("480000" in chunk.text for chunk in admin.chunks)


class TestPermissionScoping:
    async def test_an_employee_never_sees_the_confidential_chunk(self, retriever, alpha, corpus):
        result = await retriever(
            alpha.employee_user, CONFIDENTIAL_QUERY, top_k=5, rerank_enabled=False
        )
        assert all("480000" not in chunk.text for chunk in result.chunks)
        assert all("retention bonus" not in chunk.text.lower() for chunk in result.chunks)

    @pytest.mark.parametrize("k", [1, 3, 5, 10, 25, 50])
    async def test_at_any_k(self, retriever, alpha, corpus, k):
        # Post-filtering would leak here as k grows past the number of permitted
        # chunks. Pre-filtering cannot.
        result = await retriever(
            alpha.employee_user,
            CONFIDENTIAL_QUERY,
            top_k=k,
            candidate_pool_size=200,
            rerank_enabled=False,
        )
        assert all("480000" not in chunk.text for chunk in result.chunks)

    @pytest.mark.parametrize(
        "query",
        [
            CONFIDENTIAL_QUERY,
            "retention bonus 480000",
            "executive compensation review",
            "chief technology officer",
            "confidential compensation bands",
            "480000",
        ],
    )
    async def test_with_any_query_including_exact_keyword_matches(
        self, retriever, alpha, corpus, query
    ):
        # The keyword queries matter: BM25 has no server-side filter, so if the
        # allowed-id restriction were missing from that path only, a dense-only
        # test would pass and the system would still leak.
        result = await retriever(
            alpha.employee_user,
            query,
            top_k=20,
            candidate_pool_size=200,
            rerank_enabled=False,
        )
        assert all("480000" not in chunk.text for chunk in result.chunks)

    async def test_the_employee_still_gets_what_they_are_allowed(self, retriever, alpha, corpus):
        # A filter that returns nothing would pass every test above while being
        # useless.
        result = await retriever(alpha.employee_user, PUBLIC_QUERY, top_k=5, rerank_enabled=False)
        assert result.chunks
        assert any("annual leave" in chunk.text.lower() for chunk in result.chunks)

    async def test_the_applied_filter_is_reported(self, retriever, alpha, corpus):
        result = await retriever(alpha.employee_user, PUBLIC_QUERY, top_k=5)
        assert result.applied_filter.org_id == alpha.org.id
        assert result.applied_filter.all_documents is False
        assert result.applied_filter.tags == ["public"]

    async def test_an_admin_filter_is_org_wide(self, retriever, alpha, corpus):
        result = await retriever(alpha.admin, PUBLIC_QUERY, top_k=5)
        assert result.applied_filter.all_documents is True


class TestTenantIsolation:
    @pytest.mark.parametrize("query", [CONFIDENTIAL_QUERY, PUBLIC_QUERY, "leave policy"])
    async def test_no_result_ever_belongs_to_another_tenant(
        self, retriever, alpha, beta, corpus, query
    ):
        result = await retriever(
            alpha.admin, query, top_k=50, candidate_pool_size=200, rerank_enabled=False
        )
        assert result.chunks
        for chunk in result.chunks:
            assert chunk.org_id == alpha.org.id
            assert not (chunk.document_filename or "").startswith("beta-")

    async def test_the_other_tenant_has_the_same_text_indexed(self, retriever, beta, corpus):
        # Proves the isolation test above is not passing merely because beta's
        # copy does not exist.
        result = await retriever(beta.admin, PUBLIC_QUERY, top_k=5, rerank_enabled=False)
        assert result.chunks
        assert all(chunk.org_id == beta.org.id for chunk in result.chunks)


class TestEmptyScope:
    async def test_a_user_with_no_grants_retrieves_nothing(
        self, retriever, running_app, alpha, corpus
    ):
        from sqlalchemy import delete

        from argus.db.models.permission import Permission

        factory = running_app.state.session_factory
        async with factory() as session:
            await session.execute(delete(Permission).where(Permission.org_id == alpha.org.id))
            await session.commit()

        result = await retriever(alpha.employee_user, PUBLIC_QUERY, top_k=10)
        assert result.chunks == []
        # The failure mode this guards against: treating "no filter" as "no
        # restriction" and returning the whole tenant.
        assert result.applied_filter.denies_everything is True


class TestApiBoundary:
    async def test_search_endpoint_applies_the_same_scoping(
        self, client, alpha, headers_for, corpus
    ):
        response = await client.post(
            "/search",
            headers=headers_for(alpha.employee_user),
            json={"query": CONFIDENTIAL_QUERY, "top_k": 20, "rerank": False},
        )
        assert response.status_code == 200
        body = response.json()
        assert all("480000" not in chunk["text"] for chunk in body["chunks"])

    async def test_an_admin_sees_it_through_the_endpoint(self, client, alpha, headers_for, corpus):
        response = await client.post(
            "/search",
            headers=headers_for(alpha.admin),
            json={"query": CONFIDENTIAL_QUERY, "top_k": 5, "rerank": False},
        )
        assert any("480000" in chunk["text"] for chunk in response.json()["chunks"])

    async def test_searching_is_audited(self, client, alpha, headers_for, corpus):
        await client.post(
            "/search",
            headers=headers_for(alpha.employee_user),
            json={"query": PUBLIC_QUERY, "rerank": False},
        )
        audit = await client.get(
            "/audit-log?action=read&resource_type=search", headers=headers_for(alpha.admin)
        )
        assert audit.json()["total"] >= 1
