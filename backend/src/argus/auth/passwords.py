"""Password hashing with argon2id.

argon2id rather than bcrypt: bcrypt silently truncates at 72 bytes, has no
memory-hardness parameter, and its cost factor only tunes CPU time. argon2id is
the current OWASP first recommendation and is what a security reviewer expects
to see.
"""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from argus.config import AuthSettings
from argus.errors import InvalidRequestError

# Cache of dummy hashes, one per distinct cost configuration.
#
# The dummy has to be a *genuine* argon2id hash produced with the same
# parameters as the real ones. A hand-written literal would fail to parse, argon2
# would raise InvalidHashError in microseconds, and the timing side channel this
# is meant to close would still be wide open -- while looking closed.
_DUMMY_HASHES: dict[tuple[int, int, int, int, int], str] = {}
_DUMMY_PASSWORD = "argus-timing-equalisation-placeholder"  # noqa: S105 - not a credential


def build_hasher(settings: AuthSettings) -> PasswordHasher:
    """Construct an argon2 hasher from configuration."""
    return PasswordHasher(
        time_cost=settings.argon2_time_cost,
        memory_cost=settings.argon2_memory_cost_kib,
        parallelism=settings.argon2_parallelism,
        hash_len=settings.argon2_hash_length,
        salt_len=settings.argon2_salt_length,
    )


def hash_password(password: str, settings: AuthSettings) -> str:
    """Hash a password. The result embeds the salt and the cost parameters."""
    validate_password_strength(password, settings)
    return build_hasher(settings).hash(password)


def verify_password(password_hash: str, password: str, settings: AuthSettings) -> bool:
    """Check a password against a stored hash.

    Returns ``False`` rather than raising for every failure mode, including a
    corrupt or truncated stored hash: from the caller's point of view "this did
    not authenticate" is one outcome, and branching on why invites a code path
    that treats a malformed hash as success.
    """
    try:
        return build_hasher(settings).verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def _cost_key(settings: AuthSettings) -> tuple[int, int, int, int, int]:
    return (
        settings.argon2_time_cost,
        settings.argon2_memory_cost_kib,
        settings.argon2_parallelism,
        settings.argon2_hash_length,
        settings.argon2_salt_length,
    )


def dummy_hash(settings: AuthSettings) -> str:
    """Return (creating once) a real argon2id hash at the configured cost."""
    key = _cost_key(settings)
    cached = _DUMMY_HASHES.get(key)
    if cached is None:
        cached = build_hasher(settings).hash(_DUMMY_PASSWORD)
        _DUMMY_HASHES[key] = cached
    return cached


def verify_dummy(settings: AuthSettings) -> None:
    """Burn a verification's worth of CPU when no user matched.

    Called on the "unknown account" path so the response time of a login attempt
    does not reveal whether the account exists. Without it, an unknown email
    returns in microseconds while a wrong password takes tens of milliseconds,
    and that gap is a usable account-enumeration oracle over the network.
    """
    try:
        build_hasher(settings).verify(dummy_hash(settings), "not-the-password")
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return


def needs_rehash(password_hash: str, settings: AuthSettings) -> bool:
    """Whether a stored hash was made with weaker parameters than we now use.

    Lets cost parameters be raised over time: the next successful login
    transparently upgrades the stored hash.
    """
    try:
        return build_hasher(settings).check_needs_rehash(password_hash)
    except InvalidHashError:
        return True


def validate_password_strength(password: str, settings: AuthSettings) -> None:
    """Reject passwords below the configured minimum length.

    Length only. Composition rules ("one uppercase, one symbol") measurably push
    users toward predictable substitutions and are explicitly discouraged by
    NIST SP 800-63B; length is the parameter that actually buys entropy.

    Raises:
        InvalidRequestError: if the password is too short.
    """
    if len(password) < settings.password_min_length:
        raise InvalidRequestError(
            f"Password must be at least {settings.password_min_length} characters.",
            details={"min_length": settings.password_min_length},
        )
