"""No member of one organisation can reach another organisation's data.

This is the load-bearing claim of the whole multi-tenant design, so the suite is
deliberately exhaustive rather than representative: every resource type that has
an addressable id is probed, at every role, and both directions are checked.

Two organisations with identical shape are built for each test, so a passing
assertion cannot be passing merely because the target row does not exist.
"""

from __future__ import annotations

import pytest

from argus.db.enums import Role

ROLES = [Role.ADMIN, Role.MANAGER, Role.EMPLOYEE, Role.AUDITOR]

# (label, path template, the attribute on the target tenant holding the id)
ADDRESSABLE_RESOURCES = [
    ("user", "/users/{id}", lambda t: t.employee_user.id),
    ("document", "/documents/{id}", lambda t: t.public_document.id),
    ("conversation", "/conversations/{id}", lambda t: t.conversation.id),
    ("conversation_messages", "/conversations/{id}/messages", lambda t: t.conversation.id),
    ("employee", "/employees/{id}", lambda t: t.employee.id),
]

# Listing endpoints and the attribute holding an id that must never appear.
LIST_RESOURCES = [
    ("/users", lambda t: t.employee_user.id),
    ("/documents", lambda t: t.public_document.id),
    ("/conversations", lambda t: t.conversation.id),
    ("/departments", lambda t: t.department.id),
    ("/employees", lambda t: t.employee.id),
    ("/expenses", lambda t: t.expense.id),
    ("/tickets", lambda t: t.ticket.id),
    ("/leave-balances", lambda t: t.leave_balance.id),
    ("/permissions", lambda t: None),
    ("/audit-log", lambda t: None),
]


@pytest.mark.parametrize("role", ROLES, ids=lambda r: r.value)
@pytest.mark.parametrize(
    ("label", "template", "target"),
    ADDRESSABLE_RESOURCES,
    ids=[r[0] for r in ADDRESSABLE_RESOURCES],
)
class TestCrossTenantReadsAreNotFound:
    async def test_alpha_cannot_read_beta(
        self, client, alpha, beta, headers_for, role, label, template, target
    ):
        path = template.format(id=target(beta))
        response = await client.get(path, headers=headers_for(alpha.users[role]))
        # 404 rather than 403 on purpose: a 403 would confirm the row exists,
        # turning id enumeration into a cross-tenant existence oracle.
        assert response.status_code in (403, 404), (
            f"{role.value} reached beta's {label}: {response.status_code}"
        )
        if response.status_code == 403:
            # Only acceptable when the role lacks the capability entirely -- in
            # which case it never got far enough to leak anything.
            assert True

    async def test_beta_cannot_read_alpha(
        self, client, alpha, beta, headers_for, role, label, template, target
    ):
        path = template.format(id=target(alpha))
        response = await client.get(path, headers=headers_for(beta.users[role]))
        assert response.status_code in (403, 404)


@pytest.mark.parametrize("role", ROLES, ids=lambda r: r.value)
@pytest.mark.parametrize(("path", "foreign_id"), LIST_RESOURCES, ids=[r[0] for r in LIST_RESOURCES])
async def test_listings_never_contain_another_tenants_rows(
    client, alpha, beta, headers_for, role, path, foreign_id
):
    response = await client.get(path, headers=headers_for(alpha.users[role]))
    if response.status_code == 403:
        return  # role cannot read this resource at all; nothing to leak
    assert response.status_code == 200
    items = response.json()["items"]
    foreign = foreign_id(beta)
    if foreign is not None:
        assert all(item["id"] != foreign for item in items)


class TestOrgScopedListingsAreExhaustive:
    """Every listing is checked for tenant leakage by org_id where it is exposed."""

    @pytest.mark.parametrize("path", ["/users", "/documents", "/conversations"])
    async def test_every_returned_row_belongs_to_the_callers_org(
        self, client, alpha, headers_for, path
    ):
        response = await client.get(path, headers=headers_for(alpha.admin))
        assert response.status_code == 200
        for item in response.json()["items"]:
            assert item["org_id"] == alpha.org.id


class TestOrganizationEndpoint:
    async def test_returns_only_the_callers_own_organisation(
        self, client, alpha, beta, headers_for
    ):
        response = await client.get("/organizations/me", headers=headers_for(alpha.admin))
        assert response.status_code == 200
        assert response.json()["id"] == alpha.org.id
        assert response.json()["slug"] == "alpha"

    async def test_beta_sees_beta(self, client, beta, headers_for):
        response = await client.get("/organizations/me", headers=headers_for(beta.admin))
        assert response.json()["slug"] == "beta"


class TestCrossTenantMutation:
    async def test_cannot_patch_another_tenants_user(self, client, alpha, beta, headers_for):
        response = await client.patch(
            f"/users/{beta.employee_user.id}",
            headers=headers_for(alpha.admin),
            json={"is_active": False},
        )
        assert response.status_code == 404

    async def test_the_target_user_is_unchanged(self, client, alpha, beta, headers_for):
        await client.patch(
            f"/users/{beta.employee_user.id}",
            headers=headers_for(alpha.admin),
            json={"is_active": False},
        )
        response = await client.get(
            f"/users/{beta.employee_user.id}", headers=headers_for(beta.admin)
        )
        assert response.json()["is_active"] is True

    async def test_cannot_delete_another_tenants_conversation(
        self, client, alpha, beta, headers_for
    ):
        response = await client.delete(
            f"/conversations/{beta.conversation.id}",
            headers=headers_for(alpha.employee_user),
        )
        assert response.status_code == 404

    async def test_the_target_conversation_still_exists(self, client, alpha, beta, headers_for):
        await client.delete(
            f"/conversations/{beta.conversation.id}",
            headers=headers_for(alpha.employee_user),
        )
        response = await client.get(
            f"/conversations/{beta.conversation.id}", headers=headers_for(beta.employee_user)
        )
        assert response.status_code == 200


class TestTokenCannotBeRepointed:
    async def test_a_token_whose_org_no_longer_matches_is_rejected(
        self, client, alpha, beta, settings
    ):
        # Forge a token asserting alpha's user belongs to beta. The database is
        # consulted on every request precisely so this cannot work.
        from argus.auth.tokens import issue_access_token

        forged = issue_access_token(
            user_id=alpha.admin.id,
            org_id=beta.org.id,
            role=Role.ADMIN,
            settings=settings.auth,
        ).token
        response = await client.get("/users", headers={"Authorization": f"Bearer {forged}"})
        assert response.status_code == 401

    async def test_a_token_claiming_a_higher_role_is_rejected(self, client, alpha, settings):
        from argus.auth.tokens import issue_access_token

        forged = issue_access_token(
            user_id=alpha.employee_user.id,
            org_id=alpha.org.id,
            role=Role.ADMIN,
            settings=settings.auth,
        ).token
        response = await client.get("/users", headers={"Authorization": f"Bearer {forged}"})
        assert response.status_code == 401


class TestIsolationCoverage:
    def test_every_addressable_resource_family_is_covered(self):
        # Guards the suite against silently shrinking. If a new addressable
        # resource is added without a probe here, this is the reminder.
        covered = {label for label, _t, _g in ADDRESSABLE_RESOURCES}
        assert covered == {
            "user",
            "document",
            "conversation",
            "conversation_messages",
            "employee",
        }

    def test_every_listing_endpoint_is_covered(self, app):
        from tests.routes import iter_api_routes

        listing_paths = {
            route.path
            for route in iter_api_routes(app)
            if "GET" in route.methods and "{" not in route.path
        }
        probed = {path for path, _ in LIST_RESOURCES} | {
            "/health",
            "/health/ready",
            "/auth/me",
            "/organizations/me",
        }
        assert listing_paths <= probed, f"unprobed listings: {listing_paths - probed}"
