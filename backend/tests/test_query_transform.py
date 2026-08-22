"""HyDE, multi-query expansion, storage, and the worker job.

The two query transforms are off by default and cost an LLM call on the critical
path, which is exactly why they need tests: an untested optional feature is one
that breaks silently the first time someone enables it for an experiment.
"""

from __future__ import annotations

import pytest

from argus.errors import ArgusError, LLMError
from argus.ingestion import storage
from argus.llm import FakeLLMProvider
from argus.retrieval.transform import expand_queries, hypothetical_document


@pytest.fixture
def provider() -> FakeLLMProvider:
    return FakeLLMProvider()


class TestHyde:
    async def test_the_generated_passage_is_embedded_instead_of_the_question(self, provider):
        provider.queue_response(
            "Employees accrue twenty-five days of annual leave per calendar year."
        )
        result = await hypothetical_document(
            "How much holiday do I get?", provider=provider, model="fast"
        )
        # The point of HyDE: search with text written in the register of the
        # corpus rather than in the register of the question.
        assert "twenty-five days" in result

    async def test_the_question_is_passed_to_the_model(self, provider):
        provider.queue_response("anything")
        await hypothetical_document("How much holiday?", provider=provider, model="fast")
        call = provider.last_call
        assert call is not None
        assert "How much holiday?" in call.prompt_text
        system = call.message_with_role("system")
        assert system is not None
        assert "policy document" in system.content

    async def test_a_failure_falls_back_to_the_original_query(self, provider):
        provider.queue_error(LLMError("provider is down"))
        result = await hypothetical_document("original", provider=provider, model="fast")
        # HyDE is an optimisation. Losing it should degrade retrieval, not turn
        # the request into a 503.
        assert result == "original"

    async def test_an_empty_generation_falls_back(self, provider):
        provider.queue_response("   ")
        assert await hypothetical_document("original", provider=provider, model="fast") == (
            "original"
        )


class TestMultiQuery:
    async def test_the_original_query_is_always_first(self, provider, settings):
        provider.queue_response("How many holiday days?\nWhat is the leave entitlement?")
        queries = await expand_queries(
            "How much holiday do I get?",
            provider=provider,
            model="fast",
            settings=settings.retrieval,
        )
        # A rewrite that drifts off topic degrades results; keeping the original
        # guarantees the baseline search still happens.
        assert queries[0] == "How much holiday do I get?"
        assert len(queries) > 1

    async def test_numbering_and_bullets_are_stripped(self, provider, settings):
        provider.queue_response("1. First rewrite\n- Second rewrite\n* Third rewrite")
        queries = await expand_queries(
            "q", provider=provider, model="fast", settings=settings.retrieval
        )
        assert "First rewrite" in queries
        assert not any(q.startswith(("1.", "-", "*")) for q in queries)

    async def test_the_count_is_capped_by_configuration(self, provider, settings):
        provider.queue_response("\n".join(f"rewrite {i}" for i in range(20)))
        queries = await expand_queries(
            "q", provider=provider, model="fast", settings=settings.retrieval
        )
        assert len(queries) <= settings.retrieval.multi_query_count

    async def test_duplicates_of_the_original_are_dropped(self, provider, settings):
        provider.queue_response("q\nQ\ngenuinely different")
        queries = await expand_queries(
            "q", provider=provider, model="fast", settings=settings.retrieval
        )
        assert queries.count("q") == 1

    async def test_a_failure_falls_back_to_the_original_only(self, provider, settings):
        provider.queue_error(LLMError("down"))
        assert await expand_queries(
            "q", provider=provider, model="fast", settings=settings.retrieval
        ) == ["q"]


class TestTransformsInThePipeline:
    async def test_hyde_changes_what_is_searched(self, retriever, alpha, provider):
        provider.queue_response("Full-time employees accrue twenty-five days of leave.")
        result = await retriever(
            alpha.admin,
            "holiday?",
            top_k=3,
            rerank_enabled=False,
            hyde_enabled=True,
            llm=provider,
        )
        assert len(result.searched_queries) == 2
        assert any("twenty-five days" in q for q in result.searched_queries)

    async def test_transforms_are_off_by_default(self, retriever, alpha):
        result = await retriever(alpha.admin, "holiday?", top_k=3, rerank_enabled=False)
        # Both cost an LLM call on the critical path. Phase 8 measures whether
        # that buys enough accuracy to justify itself; until then, off.
        assert result.searched_queries == ["holiday?"]

    async def test_the_transform_stage_is_timed(self, retriever, alpha, provider):
        provider.queue_response("a hypothetical passage")
        result = await retriever(
            alpha.admin,
            "holiday?",
            top_k=3,
            rerank_enabled=False,
            hyde_enabled=True,
            llm=provider,
        )
        from argus.retrieval.models import RetrievalStage

        assert result.timing_for(RetrievalStage.QUERY_TRANSFORM) is not None


class TestStorage:
    def test_paths_are_content_addressed_and_sharded(self, settings):
        digest = "a" * 64
        path = storage.path_for(settings, 7, digest)
        # Sharded because tens of thousands of files in one directory makes every
        # listing slow on most filesystems.
        assert path.parts[-2:] == ("aa", digest)
        assert "7" in path.parts

    @pytest.mark.parametrize("bad", ["../../etc/passwd", "short", "z" * 64, "a" * 63, "", "A" * 64])
    def test_a_non_digest_is_refused(self, settings, bad):
        # The digest is computed by us, never supplied by a caller -- but it ends
        # up in a filesystem path, so it is validated anyway.
        with pytest.raises(ArgusError):
            storage.path_for(settings, 1, bad)

    def test_write_then_read_round_trips(self, settings, tmp_path):
        configured = settings.model_copy(
            update={"storage": settings.storage.model_copy(update={"documents_path": tmp_path})}
        )
        digest = "b" * 64
        storage.write(configured, 3, digest, b"hello")
        assert storage.read(configured, 3, digest) == b"hello"

    def test_writing_identical_content_twice_is_idempotent(self, settings, tmp_path):
        configured = settings.model_copy(
            update={"storage": settings.storage.model_copy(update={"documents_path": tmp_path})}
        )
        digest = "c" * 64
        first = storage.write(configured, 3, digest, b"payload")
        second = storage.write(configured, 3, digest, b"payload")
        assert first == second

    def test_a_missing_file_is_a_typed_error(self, settings, tmp_path):
        configured = settings.model_copy(
            update={"storage": settings.storage.model_copy(update={"documents_path": tmp_path})}
        )
        # Means the database and the filesystem have diverged, which is worth a
        # clear error rather than a bare OSError from three layers down.
        with pytest.raises(ArgusError):
            storage.read(configured, 3, "d" * 64)


@pytest.mark.integration
class TestWorkerJob:
    async def test_the_job_ingests_a_stored_document(
        self, running_app, settings, alpha, encoder, clean_vector_store, tmp_path
    ):
        from argus.db.enums import DocumentStatus
        from argus.db.models.document import Document
        from argus.ingestion.pipeline import content_hash
        from argus.ingestion.worker import ingest_document
        from tests.fixtures.documents import MARKDOWN

        configured = settings.model_copy(
            update={"storage": settings.storage.model_copy(update={"documents_path": tmp_path})}
        )
        data = MARKDOWN.encode()
        digest = content_hash(data)
        storage.write(configured, alpha.org.id, digest, data)

        factory = running_app.state.session_factory
        async with factory() as session:
            document = Document(
                org_id=alpha.org.id,
                uploaded_by_user_id=alpha.admin.id,
                filename="leave.md",
                mime_type="text/markdown",
                size_bytes=len(data),
                sha256=digest,
                status=DocumentStatus.QUEUED,
            )
            session.add(document)
            await session.commit()
            document_id = document.id

        context = {
            "settings": configured,
            "session_factory": factory,
            "qdrant": running_app.state.qdrant,
            "redis": running_app.state.redis,
            "encoder": encoder,
        }
        result = await ingest_document(context, document_id, alpha.org.id)
        assert result["status"] == "indexed"
        assert result["child_chunks"] > 0

    async def test_a_missing_document_is_reported_not_crashed(self, running_app, settings, alpha):
        from argus.ingestion.worker import ingest_document

        context = {
            "settings": settings,
            "session_factory": running_app.state.session_factory,
            "qdrant": running_app.state.qdrant,
            "redis": running_app.state.redis,
            "encoder": None,
        }
        # Deleted between enqueue and execution. A retry storm on a document that
        # no longer exists helps nobody.
        result = await ingest_document(context, 999_999, alpha.org.id)
        assert result["status"] == "missing"

    async def test_a_document_from_another_tenant_is_refused(
        self, running_app, settings, alpha, beta
    ):
        from argus.db.enums import DocumentStatus
        from argus.db.models.document import Document
        from argus.ingestion.worker import ingest_document

        factory = running_app.state.session_factory
        async with factory() as session:
            document = Document(
                org_id=beta.org.id,
                uploaded_by_user_id=beta.admin.id,
                filename="beta.md",
                mime_type="text/markdown",
                size_bytes=1,
                sha256="e" * 64,
                status=DocumentStatus.QUEUED,
            )
            session.add(document)
            await session.commit()
            document_id = document.id

        context = {
            "settings": settings,
            "session_factory": factory,
            "qdrant": running_app.state.qdrant,
            "redis": running_app.state.redis,
            "encoder": None,
        }
        # The job carries an org id and checks it. A forged or stale job must not
        # be able to make the worker ingest across tenants.
        result = await ingest_document(context, document_id, alpha.org.id)
        assert result["status"] == "missing"
