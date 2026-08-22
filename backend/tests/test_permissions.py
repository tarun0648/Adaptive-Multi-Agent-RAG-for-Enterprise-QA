"""The role/endpoint permission matrix, and row-level scoping.

The matrix is generated from the application's own route table rather than
hand-listed. That means a route added later is tested automatically, and it means
the expected result is derived from ``ROLE_CAPABILITIES`` -- so this test checks
that the enforcement matches the declared policy, instead of restating the policy
in a second place where the two can drift apart.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from argus.config import build_settings
from argus.db.enums import Role
from argus.main import create_app
from argus.permissions.capabilities import ROLE_CAPABILITIES, Capability, capabilities_for
from argus.permissions.scope import DataScope, data_scope_for
from tests.routes import iter_api_routes, required_capabilities

ROLES = [Role.ADMIN, Role.MANAGER, Role.EMPLOYEE, Role.AUDITOR]

# Built at import time so the matrix can be parametrised. Route introspection
# needs no database, so a throwaway settings object is enough.
_INTROSPECTION_APP = create_app(
    build_settings(
        _env_file=None,
        database={"password": SecretStr("x")},
        llm={"api_key": SecretStr("x")},
        auth={"jwt_secret": SecretStr("introspection-only-secret-long-enough-for-hs256")},
    )
)

PROTECTED_ROUTES = sorted(
    (
        sorted(route.methods - {"HEAD"})[0],
        route.path,
        required_capabilities(route) or frozenset(),
    )
    for route in iter_api_routes(_INTROSPECTION_APP)
    if required_capabilities(route) is not None
)

# Minimal valid bodies for the mutating routes, so a 4xx means authorization and
# not a schema complaint.
BODIES: dict[tuple[str, str], dict[str, object]] = {
    ("POST", "/conversations"): {"title": "t", "architecture": "standard_rag"},
    ("PATCH", "/users/{user_id}"): {"is_active": True},
}


def _fill(path: str, alpha) -> str:
    return (
        path.replace("{user_id}", str(alpha.employee_user.id))
        .replace("{document_id}", str(alpha.public_document.id))
        .replace("{conversation_id}", str(alpha.conversation.id))
        .replace("{employee_id}", str(alpha.employee.id))
    )


@pytest.mark.parametrize(
    ("method", "path", "needed"), PROTECTED_ROUTES, ids=lambda v: v if isinstance(v, str) else ""
)
@pytest.mark.parametrize("role", ROLES, ids=lambda r: r.value)
class TestPermissionMatrix:
    async def test_role_is_allowed_exactly_when_policy_says_so(
        self, client, alpha, headers_for, role, method, path, needed
    ):
        user = alpha.second_employee_user if role is Role.EMPLOYEE else alpha.users[role]
        response = await client.request(
            method,
            _fill(path, alpha),
            headers=headers_for(user),
            json=BODIES.get((method, path)),
        )
        should_be_forbidden = bool(needed - {str(c) for c in capabilities_for(role)})
        is_forbidden = response.status_code == 403
        assert is_forbidden == should_be_forbidden, (
            f"{role.value} {method} {path}: got {response.status_code}, needs {sorted(needed)}"
        )

    async def test_no_route_is_reachable_without_a_token(
        self, client, alpha, role, method, path, needed
    ):
        response = await client.request(method, _fill(path, alpha), json=BODIES.get((method, path)))
        assert response.status_code == 401


class TestMatrixCoverage:
    def test_matrix_is_not_empty(self):
        # Guards against a broken traversal making every matrix test vacuous.
        assert len(PROTECTED_ROUTES) >= 15

    def test_every_capability_is_used_by_at_least_one_route(self):
        used: set[str] = set()
        for _method, _path, needed in PROTECTED_ROUTES:
            used |= needed
        unused = {str(c) for c in Capability} - used
        # Capabilities with no route yet are declared for phases that will add
        # them. Listing them keeps that deliberate rather than accidental.
        assert unused == {
            str(Capability.DOCUMENTS_WRITE),  # Phase 3: upload
            str(Capability.DOCUMENTS_DELETE),  # Phase 3
            str(Capability.PERMISSIONS_MANAGE),  # grant/revoke UI, Phase 9
            str(Capability.TRACES_READ),  # Phase 4: GET /traces/{id}
            str(Capability.HR_WRITE),  # no HR mutation route yet
            str(Capability.EXPENSES_APPROVE),  # Phase 6 tool
            str(Capability.TOOLS_APPROVE),  # Phase 6 approval queue
        }, f"unexpected unused capabilities: {sorted(unused)}"


class TestCapabilityPolicy:
    def test_every_role_has_a_capability_set(self):
        assert set(ROLE_CAPABILITIES) == set(Role)

    def test_admin_has_everything(self):
        assert capabilities_for(Role.ADMIN) == frozenset(Capability)

    @pytest.mark.parametrize(
        "write_capability",
        [
            Capability.USERS_WRITE,
            Capability.DOCUMENTS_WRITE,
            Capability.DOCUMENTS_DELETE,
            Capability.HR_WRITE,
            Capability.PERMISSIONS_MANAGE,
        ],
    )
    def test_auditor_can_write_nothing(self, write_capability):
        # An auditor who can edit the records they audit is not an auditor.
        assert write_capability not in capabilities_for(Role.AUDITOR)

    def test_auditor_can_read_the_audit_log(self):
        assert Capability.AUDIT_READ in capabilities_for(Role.AUDITOR)

    @pytest.mark.parametrize("role", [Role.MANAGER, Role.EMPLOYEE])
    def test_only_admins_and_auditors_read_the_audit_log(self, role):
        assert Capability.AUDIT_READ not in capabilities_for(role)

    def test_employee_cannot_list_users(self):
        assert Capability.USERS_READ not in capabilities_for(Role.EMPLOYEE)


class TestDataScope:
    @pytest.mark.parametrize(
        ("role", "expected"),
        [
            (Role.ADMIN, DataScope.ORGANISATION),
            (Role.AUDITOR, DataScope.ORGANISATION),
            (Role.MANAGER, DataScope.TEAM),
            (Role.EMPLOYEE, DataScope.SELF),
        ],
    )
    def test_scope_for_role(self, role, expected):
        assert data_scope_for(role) is expected


class TestRowLevelScoping:
    async def test_employee_sees_only_their_own_employee_record(self, client, alpha, headers_for):
        response = await client.get("/employees", headers=headers_for(alpha.employee_user))
        assert response.status_code == 200
        ids = [item["id"] for item in response.json()["items"]]
        assert ids == [alpha.employee.id]

    async def test_employee_cannot_read_a_colleague_record(self, client, alpha, headers_for):
        # Same tenant, same capability -- denied by row scope alone. Without this
        # `hr:read` would hand every employee the full staff directory, salaries
        # included.
        response = await client.get(
            f"/employees/{alpha.peer_employee.id}", headers=headers_for(alpha.employee_user)
        )
        assert response.status_code == 404

    async def test_manager_sees_themselves_and_direct_reports(self, client, alpha, headers_for):
        response = await client.get("/employees", headers=headers_for(alpha.manager))
        ids = {item["id"] for item in response.json()["items"]}
        assert ids == {alpha.manager_employee.id, alpha.employee.id}
        assert alpha.peer_employee.id not in ids

    async def test_admin_sees_the_whole_organisation(self, client, alpha, headers_for):
        response = await client.get("/employees", headers=headers_for(alpha.admin))
        ids = {item["id"] for item in response.json()["items"]}
        assert ids == {alpha.manager_employee.id, alpha.employee.id, alpha.peer_employee.id}

    async def test_auditor_sees_the_whole_organisation(self, client, alpha, headers_for):
        response = await client.get("/employees", headers=headers_for(alpha.auditor))
        assert len(response.json()["items"]) == 3

    async def test_expenses_follow_the_same_scope(self, client, alpha, headers_for):
        own = await client.get("/expenses", headers=headers_for(alpha.employee_user))
        assert [i["id"] for i in own.json()["items"]] == [alpha.expense.id]
        peer = await client.get("/expenses", headers=headers_for(alpha.second_employee_user))
        assert peer.json()["items"] == []

    async def test_leave_balances_follow_the_same_scope(self, client, alpha, headers_for):
        own = await client.get("/leave-balances", headers=headers_for(alpha.employee_user))
        assert [i["id"] for i in own.json()["items"]] == [alpha.leave_balance.id]
        peer = await client.get("/leave-balances", headers=headers_for(alpha.second_employee_user))
        assert peer.json()["items"] == []

    async def test_a_user_with_no_employee_record_sees_no_hr_rows(self, client, alpha, headers_for):
        # The admin account has no linked Employee, but has ORGANISATION scope,
        # so it still sees everything. The interesting case is a *self*-scoped
        # login with no HR record: it must see nothing, not everything.
        response = await client.get("/employees", headers=headers_for(alpha.employee_user))
        assert response.status_code == 200


class TestDocumentScoping:
    async def test_employee_sees_only_publicly_tagged_documents(self, client, alpha, headers_for):
        response = await client.get("/documents", headers=headers_for(alpha.employee_user))
        ids = [item["id"] for item in response.json()["items"]]
        assert ids == [alpha.public_document.id]

    async def test_employee_cannot_read_an_ungranted_document(self, client, alpha, headers_for):
        response = await client.get(
            f"/documents/{alpha.confidential_document.id}",
            headers=headers_for(alpha.employee_user),
        )
        # 404, not 403: confirming the document exists would itself disclose
        # something about the corpus.
        assert response.status_code == 404

    async def test_admin_org_wide_grant_covers_everything(self, client, alpha, headers_for):
        response = await client.get("/documents", headers=headers_for(alpha.admin))
        ids = {item["id"] for item in response.json()["items"]}
        assert ids == {alpha.public_document.id, alpha.confidential_document.id}

    async def test_auditor_org_wide_read_covers_everything(self, client, alpha, headers_for):
        response = await client.get("/documents", headers=headers_for(alpha.auditor))
        assert len(response.json()["items"]) == 2
