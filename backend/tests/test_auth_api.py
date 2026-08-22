"""The login, refresh and logout endpoints end to end."""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy import select

from argus.db.models.user import RefreshToken


async def login(client, tenant, user, password, **overrides):
    payload = {
        "organization_slug": tenant.org.slug,
        "email": user.email,
        "password": password,
    }
    payload.update(overrides)
    return await client.post("/auth/login", json=payload)


@pytest.fixture(autouse=True)
async def clear_rate_limits(running_app, tenants):
    """Login rate limits are counted in Redis and would leak between tests."""
    await running_app.state.redis.flushdb()
    yield


class TestLogin:
    async def test_valid_credentials_return_a_token_pair(self, client, alpha, demo_password):
        response = await login(client, alpha, alpha.admin, demo_password)
        assert response.status_code == 200
        body = response.json()
        assert body["access_token"] and body["refresh_token"]
        assert body["token_type"] == "bearer"  # noqa: S105 - OAuth field name

    async def test_the_access_token_works(self, client, alpha, demo_password):
        token = (await login(client, alpha, alpha.admin, demo_password)).json()["access_token"]
        me = await client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["email"] == alpha.admin.email

    async def test_me_reports_effective_capabilities(self, client, alpha, demo_password):
        token = (await login(client, alpha, alpha.admin, demo_password)).json()["access_token"]
        me = await client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert "audit:read" in me.json()["capabilities"]

    async def test_wrong_password_is_rejected(self, client, alpha):
        response = await login(client, alpha, alpha.admin, "not-the-password")
        assert response.status_code == 401

    async def test_unknown_email_is_rejected(self, client, alpha, demo_password):
        response = await login(
            client, alpha, alpha.admin, demo_password, email="nobody@alpha.example"
        )
        assert response.status_code == 401

    async def test_wrong_organisation_is_rejected(self, client, alpha, demo_password):
        # alpha's admin email does not exist in beta.
        response = await login(client, alpha, alpha.admin, demo_password, organization_slug="beta")
        assert response.status_code == 401

    async def test_every_failure_returns_the_same_message(self, client, alpha, demo_password):
        # Distinguishing them would turn this endpoint into an account oracle.
        messages = {
            (await login(client, alpha, alpha.admin, "wrong")).json()["error"]["message"],
            (
                await login(client, alpha, alpha.admin, demo_password, email="no@alpha.example")
            ).json()["error"]["message"],
            (
                await login(
                    client, alpha, alpha.admin, demo_password, organization_slug="nosuchorg"
                )
            ).json()["error"]["message"],
        }
        assert len(messages) == 1

    async def test_inactive_user_cannot_log_in(self, client, alpha, demo_password, headers_for):
        await client.patch(
            f"/users/{alpha.employee_user.id}",
            headers=headers_for(alpha.admin),
            json={"is_active": False},
        )
        response = await login(client, alpha, alpha.employee_user, demo_password)
        assert response.status_code == 401

    async def test_login_is_audited(self, client, alpha, demo_password, headers_for):
        await login(client, alpha, alpha.admin, demo_password)
        listing = await client.get(
            "/audit-log?action=login_succeeded", headers=headers_for(alpha.admin)
        )
        assert listing.json()["total"] == 1

    async def test_failed_login_is_audited(self, client, alpha, headers_for):
        await login(client, alpha, alpha.admin, "wrong")
        listing = await client.get(
            "/audit-log?action=login_failed", headers=headers_for(alpha.admin)
        )
        assert listing.json()["total"] == 1


class TestRateLimiting:
    async def test_repeated_failures_are_eventually_throttled(self, client, alpha, settings):
        limit = settings.auth.login_max_attempts_per_identity
        statuses = [
            (await login(client, alpha, alpha.admin, "wrong")).status_code for _ in range(limit + 2)
        ]
        assert statuses[0] == 401
        assert statuses[-1] == 429

    async def test_a_successful_login_clears_the_counter(
        self, client, alpha, demo_password, settings
    ):
        for _ in range(settings.auth.login_max_attempts_per_identity - 1):
            await login(client, alpha, alpha.admin, "wrong")
        assert (await login(client, alpha, alpha.admin, demo_password)).status_code == 200
        # Having eventually typed it correctly, the user is not still throttled.
        assert (await login(client, alpha, alpha.admin, demo_password)).status_code == 200

    async def test_throttling_one_identity_does_not_block_another(
        self, client, alpha, demo_password, settings
    ):
        for _ in range(settings.auth.login_max_attempts_per_identity + 2):
            await login(client, alpha, alpha.admin, "wrong")
        assert (await login(client, alpha, alpha.manager, demo_password)).status_code == 200


class TestRefreshRotation:
    async def test_refresh_returns_a_new_pair(self, client, alpha, demo_password):
        first = (await login(client, alpha, alpha.admin, demo_password)).json()
        second = await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})
        assert second.status_code == 200
        assert second.json()["refresh_token"] != first["refresh_token"]

    async def test_the_new_access_token_works(self, client, alpha, demo_password):
        first = (await login(client, alpha, alpha.admin, demo_password)).json()
        second = (
            await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})
        ).json()
        me = await client.get(
            "/auth/me", headers={"Authorization": f"Bearer {second['access_token']}"}
        )
        assert me.status_code == 200

    async def test_the_old_refresh_token_stops_working(self, client, alpha, demo_password):
        first = (await login(client, alpha, alpha.admin, demo_password)).json()
        await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})
        replayed = await client.post(
            "/auth/refresh", json={"refresh_token": first["refresh_token"]}
        )
        assert replayed.status_code == 401

    async def test_reuse_revokes_the_entire_family(self, client, alpha, demo_password, running_app):
        first = (await login(client, alpha, alpha.admin, demo_password)).json()
        second = (
            await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})
        ).json()

        # Replay the already-rotated token: either a stolen token or a broken
        # client, and we cannot tell which, so the whole chain goes.
        replayed = await client.post(
            "/auth/refresh", json={"refresh_token": first["refresh_token"]}
        )
        assert replayed.status_code == 401

        # The token the legitimate client currently holds is now dead too.
        after = await client.post("/auth/refresh", json={"refresh_token": second["refresh_token"]})
        assert after.status_code == 401

    async def test_reuse_is_audited(self, client, alpha, demo_password, headers_for):
        first = (await login(client, alpha, alpha.admin, demo_password)).json()
        await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})
        await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})

        listing = await client.get(
            "/audit-log?action=token_reuse_detected", headers=headers_for(alpha.admin)
        )
        assert listing.json()["total"] == 1

    async def test_rotation_chain_is_reconstructable(
        self, client, alpha, demo_password, running_app
    ):
        first = (await login(client, alpha, alpha.admin, demo_password)).json()
        await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})

        factory = running_app.state.session_factory
        async with factory() as session:
            rows = (
                (await session.execute(select(RefreshToken).order_by(RefreshToken.id)))
                .scalars()
                .all()
            )
        assert len(rows) == 2
        assert rows[0].revoked_at is not None
        assert rows[0].replaced_by_id == rows[1].id
        assert rows[0].family_id == rows[1].family_id

    async def test_unknown_refresh_token_is_rejected(self, client, alpha):
        response = await client.post("/auth/refresh", json={"refresh_token": "not-a-real-token"})
        assert response.status_code == 401

    async def test_concurrent_refresh_does_not_produce_two_live_families(
        self, client, alpha, demo_password
    ):
        first = (await login(client, alpha, alpha.admin, demo_password)).json()
        results = await asyncio.gather(
            client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]}),
            client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]}),
            return_exceptions=True,
        )
        statuses = [r.status_code for r in results if hasattr(r, "status_code")]
        # At most one may succeed; a double-success would mean two live chains
        # from one stolen token.
        assert statuses.count(200) <= 1


class TestLogout:
    async def test_logout_returns_no_content(self, client, alpha, demo_password):
        tokens = (await login(client, alpha, alpha.admin, demo_password)).json()
        response = await client.post(
            "/auth/logout",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
            json={"refresh_token": tokens["refresh_token"]},
        )
        assert response.status_code == 204

    async def test_the_access_token_is_denied_afterwards(self, client, alpha, demo_password):
        tokens = (await login(client, alpha, alpha.admin, demo_password)).json()
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}
        await client.post(
            "/auth/logout", headers=headers, json={"refresh_token": tokens["refresh_token"]}
        )
        # Without the denylist this would keep working for the full access TTL,
        # which is not what pressing "log out" means to a user.
        assert (await client.get("/auth/me", headers=headers)).status_code == 401

    async def test_the_refresh_token_is_revoked_afterwards(self, client, alpha, demo_password):
        tokens = (await login(client, alpha, alpha.admin, demo_password)).json()
        await client.post(
            "/auth/logout",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
            json={"refresh_token": tokens["refresh_token"]},
        )
        response = await client.post(
            "/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        )
        assert response.status_code == 401

    async def test_logout_is_audited(self, client, alpha, demo_password, headers_for):
        tokens = (await login(client, alpha, alpha.admin, demo_password)).json()
        await client.post(
            "/auth/logout",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
            json={"refresh_token": tokens["refresh_token"]},
        )
        listing = await client.get("/auth/logout", headers=headers_for(alpha.admin))
        assert listing.status_code == 405
        audit = await client.get("/audit-log?action=logout", headers=headers_for(alpha.admin))
        assert audit.json()["total"] == 1

    async def test_logout_requires_authentication(self, client):
        assert (await client.post("/auth/logout", json={})).status_code == 401


class TestBearerHandling:
    async def test_missing_header_is_401(self, client):
        assert (await client.get("/auth/me")).status_code == 401

    @pytest.mark.parametrize(
        "header",
        ["", "Bearer", "Bearer ", "Basic abc", "Bearer not.a.jwt"],
    )
    async def test_malformed_authorization_headers_are_401(self, client, header):
        response = await client.get("/auth/me", headers={"Authorization": header})
        assert response.status_code == 401

    async def test_error_envelope_is_the_standard_shape(self, client):
        body = (await client.get("/auth/me")).json()
        assert set(body["error"]) == {"code", "message", "details", "request_id"}
        assert body["error"]["code"] == "authentication_failed"
