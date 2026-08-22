"""Ingestion end to end, and the citation guarantee it exists to support.

The headline test is the page-20 one: a real multi-page PDF goes in, and a
question about a passage on page 20 comes back citing page 20. That single
assertion covers the whole chain -- the parser attributing pages, the chunker
carrying them through splitting, the pipeline persisting them, and retrieval
returning them -- and it is the property a user actually checks when they decide
whether to trust an answer.
"""

from __future__ import annotations

import pytest

from argus.db.enums import DocumentStatus
from tests.fixtures.documents import (
    CSV,
    HTML,
    MARKDOWN,
    PAGE_20_HEADING,
    PDF_PAGE_COUNT,
    build_docx,
    build_pdf,
)

pytestmark = pytest.mark.integration

COMMUTING_QUERY = "What commuting allowance do Manchester employees receive?"


class TestPdfIngestionAndCitation:
    @pytest.fixture
    async def handbook(self, ingest, alpha):
        return await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=build_pdf(),
            filename="fixture-handbook.pdf",
            mime_type="application/pdf",
            tags=["public"],
        )

    async def test_the_document_reaches_indexed(self, handbook):
        assert handbook.status is DocumentStatus.INDEXED
        assert handbook.error is None

    async def test_every_page_was_parsed(self, handbook):
        assert handbook.page_count == PDF_PAGE_COUNT

    async def test_chunks_were_produced_and_indexed(self, handbook):
        assert handbook.child_chunks > 0
        assert handbook.parent_chunks > 0
        assert handbook.indexed_points == handbook.child_chunks

    async def test_retrieving_the_page_20_passage_cites_page_20(self, retriever, alpha, handbook):
        # The whole point of carrying page numbers from parser to citation.
        result = await retriever(alpha.admin, COMMUTING_QUERY, top_k=5, rerank_enabled=False)
        assert result.chunks
        best = result.chunks[0]
        assert "commuting allowance" in best.text.lower()
        assert best.page_number == 20

    async def test_the_citation_string_is_human_checkable(self, retriever, alpha, handbook):
        result = await retriever(alpha.admin, COMMUTING_QUERY, top_k=3, rerank_enabled=False)
        citation = result.chunks[0].citation
        assert "fixture-handbook.pdf" in citation
        assert "page 20" in citation
        assert PAGE_20_HEADING in citation

    async def test_reranking_does_not_lose_the_page_attribution(self, retriever, alpha, handbook):
        result = await retriever(alpha.admin, COMMUTING_QUERY, top_k=3, rerank_enabled=True)
        assert result.reranked is True
        assert result.chunks[0].page_number == 20
        assert result.chunks[0].scores.rerank is not None


class TestFormatsRoundTrip:
    @pytest.mark.parametrize(
        ("filename", "mime_type", "payload", "query", "expected"),
        [
            (
                "policy.md",
                "text/markdown",
                MARKDOWN.encode(),
                "How much annual leave do full-time staff get?",
                "25 days",
            ),
            (
                "security.html",
                "text/html",
                HTML.encode(),
                "What are the password requirements?",
                "twelve characters",
            ),
            ("staff.csv", "text/csv", CSV.encode(), "Which department is E00002 in?", "Finance"),
        ],
    )
    async def test_ingest_then_retrieve(
        self, ingest, retriever, alpha, filename, mime_type, payload, query, expected
    ):
        report = await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=payload,
            filename=filename,
            mime_type=mime_type,
            tags=["public"],
        )
        assert report.status is DocumentStatus.INDEXED

        result = await retriever(alpha.admin, query, top_k=5, rerank_enabled=False)
        assert any(expected.lower() in chunk.text.lower() for chunk in result.chunks)

    async def test_docx_ingests_without_page_numbers(self, ingest, retriever, alpha):
        report = await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=build_docx(),
            filename="expenses.docx",
            mime_type=("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            tags=["public"],
        )
        assert report.status is DocumentStatus.INDEXED
        assert report.page_count is None

        result = await retriever(
            alpha.admin, "What can managers approve?", top_k=5, rerank_enabled=False
        )
        assert any("500 pounds" in chunk.text for chunk in result.chunks)
        # Citations from DOCX name the section, because there is no page to name.
        assert all(chunk.page_number is None for chunk in result.chunks)


class TestReingestion:
    async def test_reingesting_replaces_rather_than_duplicates(
        self, ingest, retriever, alpha, running_app
    ):
        from sqlalchemy import func, select

        from argus.db.models.document import DocumentChunk

        first = await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=MARKDOWN.encode(),
            filename="leave.md",
            mime_type="text/markdown",
            tags=["public"],
        )

        factory = running_app.state.session_factory
        async with factory() as session:
            from argus.ingestion.pipeline import IngestionPipeline

            pipeline = IngestionPipeline(
                settings=running_app.state.settings,
                session=session,
                qdrant=running_app.state.qdrant,
                redis=running_app.state.redis,
                encoder=(await _encoder(running_app)),
            )
            second = await pipeline.ingest(first.document_id, MARKDOWN.encode())

        assert second.status is DocumentStatus.INDEXED

        async with factory() as session:
            total = (
                await session.execute(
                    select(func.count())
                    .select_from(DocumentChunk)
                    .where(
                        DocumentChunk.document_id == first.document_id,
                        DocumentChunk.is_parent.is_(False),
                    )
                )
            ).scalar_one()
        # Two generations of the same text would inflate every retrieval score
        # for this document and be very hard to notice.
        assert total == second.child_chunks


async def _encoder(running_app):
    from argus.embeddings.encoder import get_encoder

    return get_encoder(running_app.state.settings.embeddings, running_app.state.redis)


class TestFailureHandling:
    async def test_an_unparsable_file_marks_the_document_failed(self, ingest, alpha, running_app):
        from sqlalchemy import select

        from argus.db.models.document import Document
        from argus.errors import InvalidRequestError

        with pytest.raises(InvalidRequestError):
            await ingest(
                org_id=alpha.org.id,
                uploader_id=alpha.admin.id,
                data=b"this is definitely not a pdf",
                filename="broken.pdf",
                mime_type="application/pdf",
                tags=["public"],
            )

        factory = running_app.state.session_factory
        async with factory() as session:
            document = (
                await session.execute(select(Document).where(Document.filename == "broken.pdf"))
            ).scalar_one()
        # A document stuck in `parsing` with no explanation is the worst possible
        # outcome for whoever uploaded it.
        assert document.status is DocumentStatus.FAILED
        assert document.ingestion_error
        assert "PDF" in document.ingestion_error

    async def test_a_document_with_no_text_fails_with_a_reason(self, ingest, alpha, running_app):
        report = await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=b"   \n\n   ",
            filename="empty.txt",
            mime_type="text/plain",
            tags=["public"],
        )
        assert report.status is DocumentStatus.FAILED
        assert report.error == "document produced no indexable text"


class TestUploadEndpoint:
    async def test_upload_is_accepted_and_queued(self, client, alpha, headers_for):
        response = await client.post(
            "/documents",
            headers=headers_for(alpha.admin),
            files={"file": ("handbook.pdf", build_pdf(), "application/pdf")},
            data={"tags": "public,hr"},
        )
        # 202, not 201: the row exists but is not searchable yet.
        assert response.status_code == 202
        body = response.json()
        assert body["created"] is True
        assert body["status"] == "queued"

    async def test_uploading_identical_bytes_deduplicates(self, client, alpha, headers_for):
        payload = build_pdf()
        first = await client.post(
            "/documents",
            headers=headers_for(alpha.admin),
            files={"file": ("handbook.pdf", payload, "application/pdf")},
        )
        second = await client.post(
            "/documents",
            headers=headers_for(alpha.admin),
            files={"file": ("handbook-copy.pdf", payload, "application/pdf")},
        )
        assert second.status_code == 202
        assert second.json()["created"] is False
        assert second.json()["id"] == first.json()["id"]

    async def test_an_employee_cannot_upload(self, client, alpha, headers_for):
        response = await client.post(
            "/documents",
            headers=headers_for(alpha.employee_user),
            files={"file": ("x.pdf", build_pdf(), "application/pdf")},
        )
        assert response.status_code == 403

    async def test_an_empty_file_is_rejected(self, client, alpha, headers_for):
        response = await client.post(
            "/documents",
            headers=headers_for(alpha.admin),
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert response.status_code == 400

    async def test_an_unsupported_type_is_rejected(self, client, alpha, headers_for):
        response = await client.post(
            "/documents",
            headers=headers_for(alpha.admin),
            files={"file": ("payload.exe", b"MZ\x90\x00", "application/octet-stream")},
        )
        assert response.status_code == 400

    async def test_status_endpoint_reports_progress(self, client, alpha, headers_for, ingest):
        report = await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=MARKDOWN.encode(),
            filename="leave.md",
            mime_type="text/markdown",
            tags=["public"],
        )
        response = await client.get(
            f"/documents/{report.document_id}/status", headers=headers_for(alpha.admin)
        )
        body = response.json()
        assert body["status"] == "indexed"
        assert body["progress"] == 1.0
        assert body["indexed_chunks"] == report.child_chunks

    async def test_chunks_can_be_inspected(self, client, alpha, headers_for, ingest):
        report = await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=build_pdf(),
            filename="handbook.pdf",
            mime_type="application/pdf",
            tags=["public"],
        )
        response = await client.get(
            f"/documents/{report.document_id}/chunks", headers=headers_for(alpha.admin)
        )
        chunks = response.json()
        assert chunks
        assert all(chunk["is_parent"] is False for chunk in chunks)
        assert all(chunk["indexed"] for chunk in chunks)
        assert any(chunk["page_number"] == 20 for chunk in chunks)

    async def test_an_employee_cannot_inspect_a_confidential_document(
        self, client, alpha, headers_for, ingest
    ):
        report = await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=MARKDOWN.encode(),
            filename="secret.md",
            mime_type="text/markdown",
            tags=["confidential"],
        )
        response = await client.get(
            f"/documents/{report.document_id}/chunks",
            headers=headers_for(alpha.employee_user),
        )
        assert response.status_code == 404


class TestSmallToBig:
    async def test_expansion_returns_the_parent_text(self, ingest, retriever, alpha):
        await ingest(
            org_id=alpha.org.id,
            uploader_id=alpha.admin.id,
            data=build_pdf(),
            filename="handbook.pdf",
            mime_type="application/pdf",
            tags=["public"],
        )
        narrow = await retriever(
            alpha.admin,
            COMMUTING_QUERY,
            top_k=1,
            rerank_enabled=False,
            small_to_big_enabled=False,
        )
        wide = await retriever(
            alpha.admin,
            COMMUTING_QUERY,
            top_k=1,
            rerank_enabled=False,
            small_to_big_enabled=True,
        )
        assert wide.chunks[0].expanded_from_parent is True
        assert len(wide.chunks[0].text) >= len(narrow.chunks[0].text)
        # Ranking still comes from the small chunk; only the text widens.
        assert wide.chunks[0].chunk_id == narrow.chunks[0].chunk_id


class TestWorkerConfiguration:
    """The worker's connection settings actually reach arq.

    A regression test for a bug that reached a running container: ``arq``'s CLI
    reads ``settings_cls.__dict__``, so connection settings assigned in an
    ``__init__`` are silently dropped and the worker falls back to
    ``localhost``. Inside Docker it started, reported healthy, and could not
    reach Redis -- a failure that only shows up when a job is enqueued.
    """

    def test_redis_settings_come_from_configuration(self, settings):
        from argus.ingestion.worker import arq_redis_settings

        resolved = arq_redis_settings(settings)
        assert resolved.host == settings.redis.host
        assert resolved.port == settings.redis.port
        assert resolved.database == settings.redis.db

    def test_a_non_default_host_is_carried_through(self):
        from argus.config import build_settings
        from argus.ingestion.worker import arq_redis_settings

        configured = build_settings(
            _env_file=None,
            database={"password": "x"},
            llm={"api_key": "x"},
            auth={"jwt_secret": "x" * 40},
            redis={"host": "redis", "port": 6380, "db": 3},
        )
        resolved = arq_redis_settings(configured)
        # The exact failure: this must not be "localhost".
        assert resolved.host == "redis"
        assert resolved.port == 6380
        assert resolved.database == 3

    def test_the_settings_class_exposes_the_job(self):
        from argus.ingestion.worker import INGEST_JOB, WorkerSettings

        names = {function.__name__ for function in WorkerSettings.functions}
        assert INGEST_JOB in names

    def test_importing_the_worker_does_not_require_configuration(self, monkeypatch):
        # The API imports this module to enqueue jobs. Reading settings at
        # import time would make that import fail on any machine without a
        # populated environment.
        import importlib

        for key in list(__import__("os").environ):
            if key.startswith("ARGUS_"):
                monkeypatch.delenv(key, raising=False)
        importlib.reload(importlib.import_module("argus.ingestion.worker"))
