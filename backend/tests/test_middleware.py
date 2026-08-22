"""Request-id propagation and access logging."""

from __future__ import annotations

import pytest

from argus.api.middleware import sanitize_request_id
from argus.logging import request_id_var


class TestSanitizeRequestId:
    def test_accepts_a_plausible_id(self):
        assert sanitize_request_id("abc-123_XYZ.1") == "abc-123_XYZ.1"

    def test_generates_one_when_absent(self):
        generated = sanitize_request_id(None)
        assert len(generated) == 36  # uuid4 string form

    def test_generates_one_when_empty(self):
        assert sanitize_request_id("") != ""

    @pytest.mark.parametrize(
        "hostile",
        [
            "abc\ninjected-log-line",  # forge a second log entry
            "abc\r\nSet-Cookie: x=1",  # header splitting
            "a" * 65,  # unbounded log line
            "id with spaces",
            "<script>alert(1)</script>",
            "../../etc/passwd",
            "%0d%0aX-Injected: 1",
        ],
    )
    def test_rejects_hostile_values_and_substitutes_a_uuid(self, hostile):
        # The inbound header is attacker-controlled and lands in logs, so it is
        # validated rather than trusted.
        result = sanitize_request_id(hostile)
        assert result != hostile
        assert len(result) == 36


class TestRequestIdPropagation:
    async def test_response_carries_a_request_id(self, client):
        response = await client.get("/health")
        assert "x-request-id" in response.headers
        assert len(response.headers["x-request-id"]) == 36

    async def test_supplied_request_id_is_echoed(self, client):
        response = await client.get("/health", headers={"X-Request-ID": "trace-me-42"})
        assert response.headers["x-request-id"] == "trace-me-42"

    async def test_hostile_request_id_is_not_echoed(self, client):
        response = await client.get("/health", headers={"X-Request-ID": "a" * 200})
        assert response.headers["x-request-id"] != "a" * 200

    async def test_each_request_gets_a_distinct_id(self, client):
        first = await client.get("/health")
        second = await client.get("/health")
        assert first.headers["x-request-id"] != second.headers["x-request-id"]

    async def test_context_var_is_reset_after_the_request(self, client):
        await client.get("/health", headers={"X-Request-ID": "leak-check"})
        # A leaked ContextVar would attribute later log lines to the wrong request.
        assert request_id_var.get() is None
