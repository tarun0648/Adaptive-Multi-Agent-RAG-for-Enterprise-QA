"""Every failure leaves the API in the same envelope."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from argus.api.exception_handlers import GENERIC_MESSAGE
from argus.config import Settings
from argus.errors import DatabaseError, InvalidRequestError, NotFoundError, OperationTimeoutError
from argus.main import create_app


@pytest.fixture
def error_app(settings: Settings) -> FastAPI:
    """An app with routes that raise each interesting failure."""
    app = create_app(settings)

    @app.get("/raise/invalid")
    async def _invalid() -> None:
        raise InvalidRequestError("query must not be empty", details={"field": "query"})

    @app.get("/raise/not-found")
    async def _not_found() -> None:
        raise NotFoundError("document not found")

    @app.get("/raise/dependency")
    async def _dependency() -> None:
        raise DatabaseError("Access denied for user 'argus'@'10.0.0.4' (using password: hunter2)")

    @app.get("/raise/timeout")
    async def _timeout() -> None:
        raise OperationTimeoutError("agent exceeded its 180s budget")

    @app.get("/raise/unexpected")
    async def _unexpected() -> None:
        raise RuntimeError("secret internal detail: /var/secrets/nim.key")

    @app.get("/echo/{count}")
    async def _echo(count: int) -> dict[str, int]:
        return {"count": count}

    return app


@pytest.fixture
async def error_client(error_app: FastAPI):
    # raise_app_exceptions=False so an unhandled error produces a response to
    # assert on rather than propagating into the test.
    transport = ASGITransport(app=error_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        yield http_client


class TestEnvelope:
    @pytest.mark.parametrize(
        ("path", "status", "code"),
        [
            ("/raise/invalid", 400, "invalid_request"),
            ("/raise/not-found", 404, "not_found"),
            ("/raise/dependency", 503, "database_error"),
            ("/raise/timeout", 504, "timeout"),
            ("/raise/unexpected", 500, "internal_error"),
        ],
    )
    async def test_status_and_code(self, error_client, path, status, code):
        response = await error_client.get(path)
        assert response.status_code == status
        assert response.json()["error"]["code"] == code

    async def test_envelope_shape_is_identical_across_failures(self, error_client):
        for path in ("/raise/invalid", "/raise/dependency", "/raise/unexpected"):
            body = (await error_client.get(path)).json()
            assert set(body) == {"error"}
            assert set(body["error"]) == {"code", "message", "details", "request_id"}

    async def test_request_id_is_included_for_correlation(self, error_client):
        response = await error_client.get("/raise/invalid")
        body = response.json()
        assert body["error"]["request_id"] == response.headers["x-request-id"]

    async def test_details_are_forwarded_for_caller_facing_errors(self, error_client):
        body = (await error_client.get("/raise/invalid")).json()
        assert body["error"]["details"] == {"field": "query"}


class TestLeakPrevention:
    async def test_dependency_error_message_is_suppressed(self, error_client):
        body = (await error_client.get("/raise/dependency")).json()
        assert body["error"]["message"] == GENERIC_MESSAGE
        assert "hunter2" not in response_text(body)
        assert "10.0.0.4" not in response_text(body)

    async def test_dependency_error_details_are_suppressed(self, error_client):
        assert (await error_client.get("/raise/dependency")).json()["error"]["details"] == {}

    async def test_unexpected_error_reveals_nothing(self, error_client):
        body = (await error_client.get("/raise/unexpected")).json()
        assert body["error"]["message"] == GENERIC_MESSAGE
        assert "nim.key" not in response_text(body)
        assert "RuntimeError" not in response_text(body)


class TestValidationAndRouting:
    async def test_path_validation_failure_uses_the_same_envelope(self, error_client):
        response = await error_client.get("/echo/not-an-int")
        assert response.status_code == 422
        body = response.json()
        assert body["error"]["code"] == "invalid_request"
        assert body["error"]["details"]["errors"][0]["location"] == ["path", "count"]

    async def test_validation_details_are_json_serialisable(self, error_client):
        # pydantic puts exception objects in ctx; forwarding them raw would make
        # the error response itself fail to serialise.
        response = await error_client.get("/echo/not-an-int")
        assert response.json()["error"]["details"]["errors"][0]["type"]

    async def test_unknown_route_uses_the_same_envelope(self, error_client):
        response = await error_client.get("/no/such/route")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "http_404"


def response_text(body: dict) -> str:
    """Flatten an error body to a string for leak assertions."""
    return repr(body)
