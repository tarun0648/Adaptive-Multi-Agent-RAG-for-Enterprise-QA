"""Helpers for introspecting the application's route table.

FastAPI 0.141 does not flatten included routers into ``app.routes`` -- an
included router appears as an opaque wrapper holding the original router -- so
walking the tree takes a little care. Getting this right matters: a traversal
that silently misses a router would make the route protection test pass by
finding nothing to check.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.routing import APIRoute

from argus.permissions.dependencies import RequirePermission, get_current_user


def iter_api_routes(app: FastAPI) -> list[APIRoute]:
    """Every APIRoute in the application, including inside included routers."""
    found: list[APIRoute] = []

    def walk(routes: list[Any]) -> None:
        for route in routes:
            if isinstance(route, APIRoute):
                found.append(route)
                continue
            nested = getattr(route, "original_router", None)
            if nested is not None:
                walk(list(nested.routes))
                continue
            inner = getattr(route, "routes", None)
            if inner:
                walk(list(inner))

    walk(list(app.routes))
    return found


def _walk_dependants(dependant: Any) -> list[Any]:
    """Flatten a route's dependency tree."""
    collected: list[Any] = []
    stack = list(dependant.dependencies)
    while stack:
        current = stack.pop()
        collected.append(current)
        stack.extend(current.dependencies)
    return collected


def required_capabilities(route: APIRoute) -> frozenset[str] | None:
    """Capabilities this route enforces, or ``None`` if it enforces none."""
    capabilities: set[str] = set()
    for dependant in _walk_dependants(route.dependant):
        call = dependant.call
        if isinstance(call, RequirePermission):
            capabilities |= call.capabilities
    return frozenset(capabilities) if capabilities else None


def requires_authentication(route: APIRoute) -> bool:
    """Whether the route resolves the current user at all."""
    for dependant in _walk_dependants(route.dependant):
        if dependant.call is get_current_user:
            return True
        if isinstance(dependant.call, RequirePermission):
            return True
    return False


def route_key(route: APIRoute) -> str:
    """Stable ``METHOD /path`` identifier for parametrised test ids."""
    method = sorted(route.methods - {"HEAD"})[0]
    return f"{method} {route.path}"
