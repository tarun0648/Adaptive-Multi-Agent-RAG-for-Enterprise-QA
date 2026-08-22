"""How authentication behaves when Redis is unavailable.

The two Redis-backed pieces of the auth path fail in deliberately opposite
directions, and which way each one fails is a security decision rather than an
implementation detail:

* **Login rate limiting fails open.** If Redis is down, the choice is between
  refusing every login and accepting unthrottled ones. Locking the entire company
  out of the product because a cache blipped is the worse outage, and password
  guessing still has to get past argon2.
* **The token denylist fails closed.** If Redis is down we cannot prove a token
  has *not* been revoked, and the safe reading of "I don't know" for a revocation
  check is to reject.

Getting these backwards in either direction is a real bug, so both are asserted.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from argus.auth import denylist, rate_limit
from argus.auth.tokens import decode_access_token
from argus.db.enums import Role
from argus.errors import AuthenticationError, CacheError
from argus.permissions.capabilities import Capability, role_has
from argus.permissions.dependencies import client_ip


class BrokenPipeline:
    """A pipeline whose queueing methods succeed and whose execute fails.

    Mirrors redis-py's real shape: queueing a command on a pipeline is
    synchronous and only ``execute`` is awaited. Making the queue methods async
    here would leave un-awaited coroutines behind and produce a confusing
    RuntimeWarning instead of the failure under test.
    """

    def __init__(self, error: Exception) -> None:
        self.error = error

    def set(self, *_args: object, **_kwargs: object) -> BrokenPipeline:
        return self

    def incr(self, *_args: object, **_kwargs: object) -> BrokenPipeline:
        return self

    def expire(self, *_args: object, **_kwargs: object) -> BrokenPipeline:
        return self

    def hset(self, *_args: object, **_kwargs: object) -> BrokenPipeline:
        return self

    def hdel(self, *_args: object, **_kwargs: object) -> BrokenPipeline:
        return self

    async def execute(self) -> None:
        raise self.error


class BrokenRedis:
    """A Redis client where every operation fails at the socket level."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error or RedisConnectionError("connection refused")

    def pipeline(self) -> BrokenPipeline:
        return BrokenPipeline(self.error)

    async def set(self, *_args: object, **_kwargs: object) -> None:
        raise self.error

    async def get(self, *_args: object, **_kwargs: object) -> None:
        raise self.error

    async def exists(self, *_args: object, **_kwargs: object) -> None:
        raise self.error

    async def delete(self, *_args: object, **_kwargs: object) -> None:
        raise self.error

    async def mget(self, *_args: object, **_kwargs: object) -> None:
        raise self.error

    async def hgetall(self, *_args: object, **_kwargs: object) -> None:
        raise self.error


class TestRateLimitFailsOpen:
    async def test_redis_failure_allows_the_attempt(self, settings):
        decision = await rate_limit.check_login_rate_limit(
            BrokenRedis(),  # type: ignore[arg-type]
            identity="alpha:someone@example.com",
            ip_address="203.0.113.1",
            settings=settings.auth,
        )
        assert decision.allowed is True
        assert decision.remaining == -1  # "unknown", not "zero left"

    async def test_clearing_a_limit_survives_redis_failure(self, settings):
        # Called on the success path; an exception here would turn a cache
        # outage into a failed login for a user who typed the right password.
        await rate_limit.clear_login_rate_limit(
            BrokenRedis(),  # type: ignore[arg-type]
            identity="alpha:someone@example.com",
            ip_address="203.0.113.1",
        )

    async def test_login_still_works_when_redis_is_down(
        self, client, alpha, demo_password, running_app, monkeypatch
    ):
        monkeypatch.setattr(running_app.state, "redis", BrokenRedis())
        response = await client.post(
            "/auth/login",
            json={
                "organization_slug": alpha.org.slug,
                "email": alpha.admin.email,
                "password": demo_password,
            },
        )
        assert response.status_code == 200


class TestDenylistFailsClosed:
    async def test_checking_revocation_raises_when_redis_is_down(self):
        with pytest.raises(CacheError):
            await denylist.is_revoked(BrokenRedis(), "some-jti")  # type: ignore[arg-type]

    async def test_revoking_raises_when_redis_is_down(self):
        with pytest.raises(CacheError):
            await denylist.revoke(
                BrokenRedis(),  # type: ignore[arg-type]
                jti="some-jti",
                expires_at=datetime.now(UTC) + timedelta(minutes=5),
            )

    async def test_an_already_expired_token_needs_no_denylist_entry(self):
        # The signature check rejects it anyway, so writing a zero-TTL key would
        # be pointless work -- and Redis rejects a non-positive EX outright.
        await denylist.revoke(
            BrokenRedis(),  # type: ignore[arg-type]
            jti="expired",
            expires_at=datetime.now(UTC) - timedelta(seconds=1),
        )

    async def test_requests_are_rejected_when_the_denylist_is_unreachable(
        self, client, alpha, headers_for, running_app, monkeypatch
    ):
        monkeypatch.setattr(running_app.state, "redis", BrokenRedis())
        response = await client.get("/users", headers=headers_for(alpha.admin))
        # 503, not 200: we cannot prove the token was not revoked.
        assert response.status_code == 503

    async def test_a_revoked_token_is_rejected_while_redis_works(
        self, client, alpha, headers_for, running_app
    ):
        from argus.auth.tokens import decode_access_token as decode

        headers = headers_for(alpha.admin)
        claims = decode(headers["Authorization"].split(" ")[1], running_app.state.settings.auth)
        await denylist.revoke(
            running_app.state.redis,
            jti=claims.jti,
            expires_at=datetime.fromtimestamp(claims.expires_at, tz=UTC),
        )
        assert (await client.get("/users", headers=headers)).status_code == 401


class TestMalformedClaims:
    def test_a_token_with_unusable_claims_is_rejected(self, settings):
        import jwt

        # Valid signature, correct issuer and audience, but `sub` is not an
        # integer -- a shape the schema accepts and the application cannot use.
        forged = jwt.encode(
            {
                "sub": "not-a-number",
                "org_id": "also-not-a-number",
                "role": "admin",
                "jti": "x",
                "typ": "access",
                "iat": int(datetime.now(UTC).timestamp()),
                "exp": int((datetime.now(UTC) + timedelta(hours=1)).timestamp()),
                "iss": settings.auth.jwt_issuer,
                "aud": settings.auth.jwt_audience,
            },
            settings.auth.jwt_secret.get_secret_value(),
            algorithm=settings.auth.jwt_algorithm,
        )
        with pytest.raises(AuthenticationError):
            decode_access_token(forged, settings.auth)

    def test_a_token_with_an_unknown_role_is_rejected(self, settings):
        import jwt

        forged = jwt.encode(
            {
                "sub": "1",
                "org_id": 1,
                "role": "superuser",
                "jti": "x",
                "typ": "access",
                "iat": int(datetime.now(UTC).timestamp()),
                "exp": int((datetime.now(UTC) + timedelta(hours=1)).timestamp()),
                "iss": settings.auth.jwt_issuer,
                "aud": settings.auth.jwt_audience,
            },
            settings.auth.jwt_secret.get_secret_value(),
            algorithm=settings.auth.jwt_algorithm,
        )
        with pytest.raises(AuthenticationError):
            decode_access_token(forged, settings.auth)


class TestClientAddress:
    def test_forwarded_header_is_used_when_present(self):
        class Request:
            headers = {"x-forwarded-for": "198.51.100.7, 10.0.0.1"}
            client = None

        # nginx overwrites this header in Phase 11; behind an untrusted proxy it
        # would be caller-supplied and usable to evade IP rate limiting.
        assert client_ip(Request()) == "198.51.100.7"  # type: ignore[arg-type]

    def test_falls_back_to_the_socket_address(self):
        class Client:
            host = "203.0.113.4"

        class Request:
            headers: dict[str, str] = {}
            client = Client()

        assert client_ip(Request()) == "203.0.113.4"  # type: ignore[arg-type]

    def test_unknown_when_there_is_no_client(self):
        class Request:
            headers: dict[str, str] = {}
            client = None

        assert client_ip(Request()) == "unknown"  # type: ignore[arg-type]


class TestCapabilityHelper:
    def test_role_has_reports_membership(self):
        assert role_has(Role.ADMIN, Capability.AUDIT_READ) is True
        assert role_has(Role.EMPLOYEE, Capability.AUDIT_READ) is False


class TestAccessScopeMatching:
    def test_explicit_document_grant_is_honoured(
        self,
    ):
        from argus.permissions.scope import AccessScope

        scope = AccessScope(org_id=1, document_ids=frozenset({7}))
        assert scope.allows(document_id=7, tags=set()) is True
        assert scope.allows(document_id=8, tags=set()) is False

    def test_tag_grant_is_honoured(self):
        from argus.permissions.scope import AccessScope

        scope = AccessScope(org_id=1, tags=frozenset({"public"}))
        assert scope.allows(document_id=99, tags={"public"}) is True
        assert scope.allows(document_id=99, tags={"secret"}) is False

    def test_org_wide_grant_beats_everything(self):
        from argus.permissions.scope import AccessScope

        scope = AccessScope(org_id=1, all_documents=True)
        assert scope.allows(document_id=12345, tags=set()) is True

    def test_empty_scope_allows_nothing(self):
        from argus.permissions.scope import AccessScope

        scope = AccessScope(org_id=1)
        assert scope.is_empty is True
        assert scope.allows(document_id=1, tags={"public"}) is False


class TestPerDocumentGrants:
    async def test_a_user_level_document_grant_is_resolved(self, running_app, alpha):
        """A grant on one specific document, attached to one specific user."""
        from sqlalchemy import select

        from argus.db.enums import PermissionAction, ResourceType, SubjectType
        from argus.db.models.permission import Permission
        from argus.db.models.user import User
        from argus.permissions.scope import resolve_document_access

        factory = running_app.state.session_factory
        async with factory() as session:
            session.add(
                Permission(
                    org_id=alpha.org.id,
                    subject_type=SubjectType.USER,
                    subject_user_id=alpha.second_employee_user.id,
                    resource_type=ResourceType.DOCUMENT,
                    resource_document_id=alpha.confidential_document.id,
                    action=PermissionAction.READ,
                )
            )
            await session.commit()

            user = (
                await session.execute(select(User).where(User.id == alpha.second_employee_user.id))
            ).scalar_one()
            scope = await resolve_document_access(session, user)

        assert alpha.confidential_document.id in scope.document_ids
        assert scope.allows(document_id=alpha.confidential_document.id, tags=set())

    async def test_an_expired_grant_stops_working(self, running_app, alpha):
        from sqlalchemy import select

        from argus.db.enums import PermissionAction, ResourceType, SubjectType
        from argus.db.models.permission import Permission
        from argus.db.models.user import User
        from argus.permissions.scope import resolve_document_access

        factory = running_app.state.session_factory
        async with factory() as session:
            session.add(
                Permission(
                    org_id=alpha.org.id,
                    subject_type=SubjectType.USER,
                    subject_user_id=alpha.second_employee_user.id,
                    resource_type=ResourceType.DOCUMENT,
                    resource_document_id=alpha.confidential_document.id,
                    action=PermissionAction.READ,
                    expires_at=datetime.now(UTC) - timedelta(minutes=1),
                )
            )
            await session.commit()
            user = (
                await session.execute(select(User).where(User.id == alpha.second_employee_user.id))
            ).scalar_one()
            scope = await resolve_document_access(session, user)

        # Expiry is applied at resolution time, so a lapsed grant stops working
        # without anyone having to run a cleanup job.
        assert alpha.confidential_document.id not in scope.document_ids


class TestUnlinkedUserScope:
    async def test_a_self_scoped_login_with_no_hr_record_sees_nothing(self, running_app, alpha):
        from sqlalchemy import select

        from argus.db.models.user import User
        from argus.permissions.scope import visible_employee_ids

        factory = running_app.state.session_factory
        async with factory() as session:
            session.add(
                User(
                    org_id=alpha.org.id,
                    email="unlinked@alpha.example",
                    full_name="Unlinked Person",
                    password_hash="x",  # noqa: S106
                    role=Role.EMPLOYEE,
                    is_active=True,
                )
            )
            await session.commit()
            user = (
                await session.execute(select(User).where(User.email == "unlinked@alpha.example"))
            ).scalar_one()
            visible = await visible_employee_ids(session, user)

        # Empty, not unrestricted. A missing link must never widen access.
        assert visible == frozenset()
