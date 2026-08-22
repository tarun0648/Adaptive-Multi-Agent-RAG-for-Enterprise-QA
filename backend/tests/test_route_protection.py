"""Structural proof that no data route is reachable without authorization.

This is the test that makes "every route goes through require_permission" a
property of the build rather than a promise in a code review. It enumerates the
application's actual route table, so a route added next month is covered the
moment it exists -- and if someone adds one without protection, this fails.

The two allowlists are the entire escape hatch, and they are deliberately small
and explicit. Adding to them is a visible, reviewable act.
"""

from __future__ import annotations

import pytest

from tests.routes import (
    iter_api_routes,
    required_capabilities,
    requires_authentication,
    route_key,
)

# Reachable with no credential at all. Each entry is justified.
PUBLIC_ROUTES = {
    "GET /health",  # liveness: an orchestrator has no token
    "GET /health/ready",  # readiness: likewise
    "POST /auth/login",  # issues the credential
    "POST /auth/refresh",  # presents a refresh token, not an access token
}
# FastAPI's own /docs and /openapi.json are plain Starlette routes, not
# APIRoutes, so they never appear in this traversal at all. They are governed by
# the `docs_enabled` setting instead, which has its own test below.

# Authenticated, but not capability-gated. Both act on the caller themselves, so
# a capability check would be circular: every role may read and end its own session.
SELF_SERVICE_ROUTES = {
    "GET /auth/me",
    "POST /auth/logout",
}


@pytest.fixture(scope="module")
def routes(app):
    return iter_api_routes(app)


def test_route_traversal_finds_the_whole_application(routes):
    # Guards the test itself: if the traversal broke, every assertion below would
    # vacuously pass by iterating an empty list.
    keys = {route_key(r) for r in routes}
    assert len(keys) >= 20
    for expected in ("GET /health", "POST /auth/login", "GET /users", "GET /audit-log"):
        assert expected in keys


def test_every_route_is_public_self_service_or_capability_gated(routes):
    unprotected = [
        route_key(route)
        for route in routes
        if route_key(route) not in PUBLIC_ROUTES
        and route_key(route) not in SELF_SERVICE_ROUTES
        and required_capabilities(route) is None
    ]
    assert unprotected == [], (
        "These routes have no require_permission dependency. Add one, or add the "
        f"route to an allowlist in this file with a justification: {unprotected}"
    )


def test_self_service_routes_still_require_authentication(routes):
    for route in routes:
        if route_key(route) in SELF_SERVICE_ROUTES:
            assert requires_authentication(route), route_key(route)


def test_allowlists_do_not_reference_routes_that_no_longer_exist(routes):
    # Stops the allowlists rotting into a place where a deleted route's entry
    # silently covers a new route that reuses the path.
    keys = {route_key(r) for r in routes}
    assert keys >= (PUBLIC_ROUTES | SELF_SERVICE_ROUTES)


def test_no_data_route_is_public(routes):
    for route in routes:
        key = route_key(route)
        if key in PUBLIC_ROUTES:
            assert key.endswith(
                ("/health", "/health/ready", "/openapi.json", "/docs", "/docs/oauth2-redirect")
            ) or key.startswith("POST /auth/")


def test_documentation_routes_can_be_switched_off(settings):
    # /openapi.json enumerates every endpoint and schema. In production that is
    # reconnaissance, which is why it is a config switch rather than always-on.
    from argus.main import create_app

    closed = create_app(settings.model_copy(update={"docs_enabled": False}))
    paths = {getattr(r, "path", None) for r in closed.routes}
    assert "/docs" not in paths
    assert "/openapi.json" not in paths


@pytest.mark.parametrize(
    "path_fragment",
    [
        "/users",
        "/documents",
        "/conversations",
        "/audit-log",
        "/employees",
        "/expenses",
        "/tickets",
        "/departments",
        "/leave-balances",
        "/permissions",
        "/organizations",
    ],
)
def test_every_resource_family_has_at_least_one_protected_route(routes, path_fragment):
    matching = [r for r in routes if r.path.startswith(path_fragment)]
    assert matching, f"no routes under {path_fragment}"
    assert all(required_capabilities(r) is not None for r in matching)
