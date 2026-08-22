"""Access token issue and verification, and refresh token generation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import SecretStr

from argus.auth.tokens import (
    decode_access_token,
    hash_refresh_token,
    issue_access_token,
    issue_refresh_token,
)
from argus.config import AuthSettings
from argus.db.enums import Role
from argus.errors import AuthenticationError


@pytest.fixture
def auth() -> AuthSettings:
    return AuthSettings(jwt_secret=SecretStr("a-signing-secret-for-tests-32-bytes-minimum"))


def mint(auth: AuthSettings, **kwargs):
    defaults = {"user_id": 42, "org_id": 7, "role": Role.MANAGER, "settings": auth}
    return issue_access_token(**{**defaults, **kwargs})


class TestIssueAndVerify:
    def test_round_trip(self, auth):
        claims = decode_access_token(mint(auth).token, auth)
        assert claims.user_id == 42
        assert claims.org_id == 7
        assert claims.role is Role.MANAGER

    def test_jti_is_unique_per_token(self, auth):
        assert mint(auth).jti != mint(auth).jti

    def test_expiry_matches_configuration(self, auth):
        issued = mint(auth)
        delta = issued.expires_at - datetime.now(UTC)
        assert timedelta(seconds=auth.access_token_ttl_seconds - 5) < delta
        assert delta <= timedelta(seconds=auth.access_token_ttl_seconds)

    def test_claims_carry_issuer_and_audience(self, auth):
        payload = jwt.decode(
            mint(auth).token,
            auth.jwt_secret.get_secret_value(),
            algorithms=[auth.jwt_algorithm],
            audience=auth.jwt_audience,
        )
        assert payload["iss"] == auth.jwt_issuer
        assert payload["aud"] == auth.jwt_audience


class TestRejection:
    def test_expired_token_is_rejected(self, auth):
        past = datetime.now(UTC) - timedelta(seconds=auth.access_token_ttl_seconds + 60)
        token = mint(auth, now=past).token
        with pytest.raises(AuthenticationError, match="expired"):
            decode_access_token(token, auth)

    def test_token_signed_with_another_key_is_rejected(self, auth):
        other = AuthSettings(jwt_secret=SecretStr("a-different-secret-entirely-also-long-enough"))
        with pytest.raises(AuthenticationError):
            decode_access_token(mint(other).token, auth)

    def test_alg_none_token_is_rejected(self, auth):
        # The classic JWT attack: strip the signature and claim the algorithm is
        # "none". Accepting it requires passing a permissive algorithms list.
        forged = jwt.encode(
            {
                "sub": "1",
                "org_id": 1,
                "role": "admin",
                "jti": "x",
                "typ": "access",
                "iat": int(datetime.now(UTC).timestamp()),
                "exp": int((datetime.now(UTC) + timedelta(hours=1)).timestamp()),
                "iss": auth.jwt_issuer,
                "aud": auth.jwt_audience,
            },
            key="",
            algorithm="none",
        )
        with pytest.raises(AuthenticationError):
            decode_access_token(forged, auth)

    def test_wrong_audience_is_rejected(self, auth):
        other = AuthSettings(
            jwt_secret=auth.jwt_secret,
            jwt_audience="some-other-service",
        )
        with pytest.raises(AuthenticationError):
            decode_access_token(mint(other).token, auth)

    def test_wrong_issuer_is_rejected(self, auth):
        other = AuthSettings(jwt_secret=auth.jwt_secret, jwt_issuer="somebody-else")
        with pytest.raises(AuthenticationError):
            decode_access_token(mint(other).token, auth)

    @pytest.mark.parametrize("garbage", ["", "not.a.token", "a.b", "....", "Bearer x"])
    def test_malformed_tokens_are_rejected(self, auth, garbage):
        with pytest.raises(AuthenticationError):
            decode_access_token(garbage, auth)

    def test_tampered_payload_is_rejected(self, auth):
        header, payload, signature = mint(auth).token.split(".")
        with pytest.raises(AuthenticationError):
            decode_access_token(f"{header}.{payload}x.{signature}", auth)

    def test_a_non_access_token_type_is_rejected(self, auth):
        forged = jwt.encode(
            {
                "sub": "1",
                "org_id": 1,
                "role": "admin",
                "jti": "x",
                "typ": "refresh",
                "iat": int(datetime.now(UTC).timestamp()),
                "exp": int((datetime.now(UTC) + timedelta(hours=1)).timestamp()),
                "iss": auth.jwt_issuer,
                "aud": auth.jwt_audience,
            },
            auth.jwt_secret.get_secret_value(),
            algorithm=auth.jwt_algorithm,
        )
        with pytest.raises(AuthenticationError):
            decode_access_token(forged, auth)


class TestRefreshTokens:
    def test_tokens_are_unique_and_high_entropy(self, auth):
        issued = [issue_refresh_token(settings=auth) for _ in range(20)]
        assert len({t.token for t in issued}) == 20
        assert all(len(t.token) >= 60 for t in issued)

    def test_hash_matches_the_stored_form(self, auth):
        issued = issue_refresh_token(settings=auth)
        assert issued.token_hash == hash_refresh_token(issued.token)
        assert len(issued.token_hash) == 64

    def test_plaintext_is_not_recoverable_from_the_hash(self, auth):
        issued = issue_refresh_token(settings=auth)
        assert issued.token not in issued.token_hash

    def test_family_id_is_carried_when_supplied(self, auth):
        first = issue_refresh_token(settings=auth)
        second = issue_refresh_token(settings=auth, family_id=first.family_id)
        assert second.family_id == first.family_id
        assert second.token != first.token

    def test_new_login_starts_a_new_family(self, auth):
        assert issue_refresh_token(settings=auth).family_id != (
            issue_refresh_token(settings=auth).family_id
        )

    def test_expiry_matches_configuration(self, auth):
        issued = issue_refresh_token(settings=auth)
        delta = issued.expires_at - datetime.now(UTC)
        assert delta > timedelta(seconds=auth.refresh_token_ttl_seconds - 5)
