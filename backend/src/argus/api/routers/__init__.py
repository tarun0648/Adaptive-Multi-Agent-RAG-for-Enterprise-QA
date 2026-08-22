"""HTTP routers.

Every router in this package except ``auth`` puts ``require_permission(...)`` on
every operation. ``tests/test_route_protection.py`` enforces that structurally --
it walks the application's route table and fails if a route is reachable without
an authorization dependency, so adding an unprotected endpoint breaks the build
rather than shipping quietly.
"""
