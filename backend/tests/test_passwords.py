"""Password hashing."""

from __future__ import annotations

import time

import pytest
from pydantic import SecretStr

from argus.auth.passwords import (
    dummy_hash,
    hash_password,
    needs_rehash,
    validate_password_strength,
    verify_dummy,
    verify_password,
)
from argus.config import AuthSettings
from argus.errors import InvalidRequestError

PASSWORD = "correct-horse-battery-staple"  # noqa: S105 - test fixture, not a credential


@pytest.fixture(scope="module")
def auth() -> AuthSettings:
    """Realistic argon2 cost, since these tests are about the hashing itself."""
    return AuthSettings(jwt_secret=SecretStr("unused-but-long-enough-for-hs256-validation"))


class TestHashing:
    def test_hash_is_argon2id(self, auth):
        assert hash_password(PASSWORD, auth).startswith("$argon2id$")

    def test_hash_embeds_the_configured_cost(self, auth):
        digest = hash_password(PASSWORD, auth)
        assert f"m={auth.argon2_memory_cost_kib}" in digest
        assert f"t={auth.argon2_time_cost}" in digest

    def test_hash_does_not_contain_the_password(self, auth):
        assert PASSWORD not in hash_password(PASSWORD, auth)

    def test_same_password_hashes_differently_every_time(self, auth):
        # Random salting. If these ever match, the salt is broken and identical
        # passwords become visible across the user table.
        assert hash_password(PASSWORD, auth) != hash_password(PASSWORD, auth)


class TestVerification:
    def test_correct_password_verifies(self, auth):
        assert verify_password(hash_password(PASSWORD, auth), PASSWORD, auth) is True

    def test_wrong_password_does_not(self, auth):
        assert verify_password(hash_password(PASSWORD, auth), "wrong", auth) is False

    @pytest.mark.parametrize(
        "corrupt",
        ["", "not-a-hash", "$argon2id$broken", "$2b$12$bcrypthashinsteadofargon"],
    )
    def test_corrupt_stored_hash_fails_closed(self, auth, corrupt):
        # A malformed stored hash must never be treated as a match.
        assert verify_password(corrupt, PASSWORD, auth) is False

    def test_empty_password_does_not_verify(self, auth):
        assert verify_password(hash_password(PASSWORD, auth), "", auth) is False

    def test_case_matters(self, auth):
        assert verify_password(hash_password(PASSWORD, auth), PASSWORD.upper(), auth) is False


class TestTimingEqualisation:
    def test_dummy_hash_is_a_real_parsable_hash(self, auth):
        # If this were a hand-written literal, argon2 would reject it in
        # microseconds and the timing channel would be wide open while looking shut.
        assert dummy_hash(auth).startswith("$argon2id$")
        assert verify_password(dummy_hash(auth), "not-the-password", auth) is False

    def test_unknown_account_costs_about_the_same_as_a_wrong_password(self, auth):
        stored = hash_password(PASSWORD, auth)
        verify_dummy(auth)  # warm the cached dummy so we time verification only

        def timed(fn) -> float:
            start = time.perf_counter()
            fn()
            return time.perf_counter() - start

        wrong = min(timed(lambda: verify_password(stored, "wrong", auth)) for _ in range(5))
        unknown = min(timed(lambda: verify_dummy(auth)) for _ in range(5))
        # Generous bound: this asserts the same order of magnitude, which is what
        # closes the oracle. A tight bound would be flaky on a shared CI runner.
        assert 0.4 < (unknown / wrong) < 2.5


class TestRehashing:
    def test_matching_parameters_do_not_need_rehash(self, auth):
        assert needs_rehash(hash_password(PASSWORD, auth), auth) is False

    def test_weaker_stored_hash_needs_rehash(self, auth):
        weak = AuthSettings(
            jwt_secret=SecretStr("unused-but-long-enough-for-hs256-validation"),
            argon2_time_cost=1,
            argon2_memory_cost_kib=8,
        )
        assert needs_rehash(hash_password(PASSWORD, weak), auth) is True

    def test_unparsable_hash_needs_rehash(self, auth):
        assert needs_rehash("garbage", auth) is True


class TestStrength:
    def test_short_password_is_rejected(self, auth):
        with pytest.raises(InvalidRequestError) as excinfo:
            validate_password_strength("short", auth)
        assert str(auth.password_min_length) in str(excinfo.value)

    def test_password_at_the_boundary_is_accepted(self, auth):
        validate_password_strength("x" * auth.password_min_length, auth)

    def test_hashing_enforces_strength(self, auth):
        with pytest.raises(InvalidRequestError):
            hash_password("tiny", auth)

    def test_long_passphrase_is_not_truncated(self, auth):
        # bcrypt silently truncates at 72 bytes, making these two identical.
        # argon2 must not.
        long_a = "a" * 100
        long_b = "a" * 100 + "different-suffix"
        assert verify_password(hash_password(long_a, auth), long_b, auth) is False
