"""The ArgusError hierarchy and its HTTP mapping."""

from __future__ import annotations

import pytest

from argus.errors import (
    ArgusError,
    CacheError,
    ConfigurationError,
    DatabaseError,
    DependencyError,
    InvalidRequestError,
    LLMError,
    NotFoundError,
    OperationTimeoutError,
    VectorStoreError,
)


class TestHierarchy:
    @pytest.mark.parametrize(
        ("error_type", "expected_status"),
        [
            (ConfigurationError, 500),
            (InvalidRequestError, 400),
            (NotFoundError, 404),
            (DependencyError, 503),
            (OperationTimeoutError, 504),
        ],
    )
    def test_http_status_is_declared_on_the_class(self, error_type, expected_status):
        assert error_type.http_status == expected_status

    @pytest.mark.parametrize(
        "error_type",
        [DatabaseError, CacheError, VectorStoreError, LLMError],
    )
    def test_dependency_errors_share_a_base_and_status(self, error_type):
        assert issubclass(error_type, DependencyError)
        assert error_type.http_status == 503

    @pytest.mark.parametrize(
        ("error_type", "dependency"),
        [
            (DatabaseError, "mysql"),
            (CacheError, "redis"),
            (VectorStoreError, "qdrant"),
            (LLMError, "llm"),
        ],
    )
    def test_dependency_name_is_set_automatically(self, error_type, dependency):
        assert error_type("boom").dependency == dependency

    def test_every_error_descends_from_argus_error(self):
        for error_type in (
            ConfigurationError,
            InvalidRequestError,
            NotFoundError,
            DependencyError,
            DatabaseError,
            CacheError,
            VectorStoreError,
            LLMError,
            OperationTimeoutError,
        ):
            assert issubclass(error_type, ArgusError)

    def test_codes_are_unique(self):
        codes = [
            error_type.code
            for error_type in (
                ArgusError,
                ConfigurationError,
                InvalidRequestError,
                NotFoundError,
                DependencyError,
                DatabaseError,
                CacheError,
                VectorStoreError,
                LLMError,
                OperationTimeoutError,
            )
        ]
        assert len(codes) == len(set(codes))


class TestMessageExposure:
    def test_dependency_messages_are_not_exposed(self):
        # Driver exceptions carry hostnames, SQL fragments and sometimes
        # credentials; none of that may reach an HTTP response body.
        assert DependencyError.expose_message is False
        assert DatabaseError.expose_message is False

    def test_caller_facing_errors_are_exposed(self):
        assert InvalidRequestError.expose_message is True
        assert NotFoundError.expose_message is True
        assert OperationTimeoutError.expose_message is True


class TestPayload:
    def test_details_default_to_empty_dict(self):
        assert InvalidRequestError("nope").details == {}

    def test_details_are_preserved(self):
        error = InvalidRequestError("nope", details={"field": "query"})
        assert error.details == {"field": "query"}

    def test_str_includes_details_when_present(self):
        assert "field" in str(InvalidRequestError("nope", details={"field": "query"}))

    def test_str_is_bare_message_without_details(self):
        assert str(InvalidRequestError("nope")) == "nope"
