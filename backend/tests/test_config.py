"""Configuration loading, validation and fail-fast behaviour."""

from __future__ import annotations

import os

import pytest
from pydantic import SecretStr

from argus.config import (
    DatabaseSettings,
    RedisSettings,
    Settings,
    build_settings,
    find_env_file,
    get_settings,
)
from argus.errors import ConfigurationError


def _minimal(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "_env_file": None,
        "database": {"password": "pw"},
        "llm": {"api_key": "key"},
        "auth": {"jwt_secret": "a-test-signing-secret-of-sufficient-length"},
    }
    base.update(overrides)
    return build_settings(**base)


class TestFailFast:
    def test_missing_required_secrets_raises_configuration_error(self, monkeypatch):
        for key in list(os.environ):
            if key.startswith("ARGUS_"):
                monkeypatch.delenv(key, raising=False)
        with pytest.raises(ConfigurationError) as excinfo:
            build_settings(_env_file=None)
        assert "cannot start" in str(excinfo.value)

    def test_error_names_the_environment_variables_not_the_fields(self, monkeypatch):
        for key in list(os.environ):
            if key.startswith("ARGUS_"):
                monkeypatch.delenv(key, raising=False)
        with pytest.raises(ConfigurationError) as excinfo:
            build_settings(_env_file=None)
        message = str(excinfo.value)
        # The operator needs the variable to export, not the pydantic field path.
        assert "ARGUS_DATABASE__PASSWORD" in message
        assert "ARGUS_LLM__API_KEY" in message
        assert "ARGUS_AUTH__JWT_SECRET" in message

    def test_missing_only_one_secret_still_fails(self):
        with pytest.raises(ConfigurationError) as excinfo:
            build_settings(
                _env_file=None,
                database={"password": "pw"},
                auth={"jwt_secret": "a-test-signing-secret-of-sufficient-length"},
            )
        assert "ARGUS_LLM__API_KEY" in str(excinfo.value)

    def test_invalid_enum_value_is_reported_with_its_variable(self):
        with pytest.raises(ConfigurationError) as excinfo:
            _minimal(environment="staging")
        assert "ARGUS_ENVIRONMENT" in str(excinfo.value)


class TestJwtSecretStrength:
    """RFC 7518 requires an HMAC key at least as long as its hash output.

    PyJWT only warns; a weak signing key is a complete authentication bypass once
    guessed, so ARGUS refuses to start instead.
    """

    def test_short_secret_is_rejected(self):
        with pytest.raises(ConfigurationError) as excinfo:
            _minimal(auth={"jwt_secret": "too-short"})
        assert "ARGUS_AUTH__JWT_SECRET" in str(excinfo.value)
        assert "32 bytes" in str(excinfo.value)

    def test_secret_at_the_boundary_is_accepted(self):
        assert _minimal(auth={"jwt_secret": "x" * 32}) is not None

    @pytest.mark.parametrize(
        ("algorithm", "minimum"), [("HS256", 32), ("HS384", 48), ("HS512", 64)]
    )
    def test_stronger_algorithms_demand_longer_keys(self, algorithm, minimum):
        with pytest.raises(ConfigurationError):
            _minimal(auth={"jwt_secret": "x" * (minimum - 1), "jwt_algorithm": algorithm})
        assert _minimal(auth={"jwt_secret": "x" * minimum, "jwt_algorithm": algorithm})


class TestNestedEnvironmentOverrides:
    def test_double_underscore_populates_nested_group(self, monkeypatch):
        monkeypatch.setenv("ARGUS_DATABASE__PASSWORD", "pw")
        monkeypatch.setenv("ARGUS_LLM__API_KEY", "key")
        monkeypatch.setenv("ARGUS_AUTH__JWT_SECRET", "a-secret-long-enough-for-hs256-validation")
        monkeypatch.setenv("ARGUS_RETRIEVAL__TOP_K", "11")
        monkeypatch.setenv("ARGUS_AGENTS__MAX_STEPS", "3")
        settings = build_settings(_env_file=None)
        assert settings.retrieval.top_k == 11
        assert settings.agents.max_steps == 3

    def test_defaults_apply_when_group_absent(self):
        settings = _minimal()
        assert settings.retrieval.fusion_method == "rrf"
        assert settings.retrieval.rrf_k == 60
        assert settings.agents.verifier_enabled is True
        assert settings.embeddings.model_name == "BAAI/bge-small-en-v1.5"

    def test_llm_response_cache_is_off_by_default(self):
        # The single most damaging default to get wrong: a warm cache silently
        # invalidates every latency and cost number in a benchmark run.
        assert _minimal().llm.response_cache_enabled is False

    def test_evaluation_judge_differs_from_strong_model_by_default(self):
        settings = _minimal()
        assert settings.evaluation.judge_model != settings.llm.strong_model


class TestSecretHandling:
    def test_password_is_a_secret_str(self):
        assert isinstance(_minimal().database.password, SecretStr)

    def test_repr_does_not_leak_the_password(self):
        settings = _minimal(database={"password": "hunter2"})
        assert "hunter2" not in repr(settings)
        assert "hunter2" not in str(settings.database)

    def test_safe_url_masks_password(self):
        db = DatabaseSettings(password=SecretStr("hunter2"))
        assert "hunter2" not in db.safe_url
        assert "***" in db.safe_url

    def test_url_contains_the_password_for_the_driver(self):
        db = DatabaseSettings(password=SecretStr("hunter2"))
        assert "hunter2" in db.url
        assert db.url.startswith("mysql+asyncmy://")

    def test_password_special_characters_are_url_encoded(self):
        # An unencoded '@' or '/' in a password silently corrupts the DSN and
        # produces a connection error that points at the wrong host.
        db = DatabaseSettings(password=SecretStr("p@ss/w:rd"))
        assert "p%40ss%2Fw%3Ard" in db.url

    def test_redis_url_masks_password_when_present(self):
        redis = RedisSettings(password=SecretStr("s3cret"))
        assert "s3cret" in redis.url
        assert "s3cret" not in redis.safe_url

    def test_redis_url_has_no_auth_section_without_password(self):
        assert RedisSettings().url == "redis://localhost:6379/0"


class TestSettingsSingleton:
    def test_get_settings_is_cached(self, monkeypatch):
        monkeypatch.setenv("ARGUS_DATABASE__PASSWORD", "pw")
        monkeypatch.setenv("ARGUS_LLM__API_KEY", "key")
        monkeypatch.setenv("ARGUS_AUTH__JWT_SECRET", "a-secret-long-enough-for-hs256-validation")
        get_settings.cache_clear()
        first = get_settings()
        second = get_settings()
        assert first is second
        get_settings.cache_clear()


class TestEnvFileDiscovery:
    def test_walk_stops_at_repository_root(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        (repo / "backend").mkdir()
        # A .env above the repository root must never be picked up.
        (tmp_path / ".env").write_text("ARGUS_LLM__API_KEY=leaked\n")
        monkeypatch.chdir(repo / "backend")
        assert find_env_file() is None

    def test_repository_root_env_is_found_from_a_subdirectory(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        (repo / "backend").mkdir()
        env = repo / ".env"
        env.write_text("ARGUS_LLM__API_KEY=local\n")
        monkeypatch.chdir(repo / "backend")
        assert find_env_file() == env
