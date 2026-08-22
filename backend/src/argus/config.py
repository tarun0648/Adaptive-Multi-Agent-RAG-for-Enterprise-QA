"""Application configuration -- the only module allowed to contain literals.

Project rule: no secret, model id, chunk size, top-k or threshold appears
anywhere except here. Two reasons, and the second is the important one:

1. Twelve-factor hygiene -- the same image runs in every environment.
2. **Reproducibility.** Phase 8 records the exact settings object that produced
   an experiment run. If a top-k lived inline in a retrieval call site, the
   experiment record would be a lie and the research would not be reproducible.

Settings are read from the environment with the prefix ``ARGUS_`` and ``__`` as
the nesting delimiter, e.g. ``ARGUS_RETRIEVAL__TOP_K=8`` populates
``settings.retrieval.top_k``. Groups whose every field has a default are
optional; groups holding a required secret are not.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote_plus

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from pydantic_core import ErrorDetails
from pydantic_settings import BaseSettings, SettingsConfigDict

from argus.errors import ConfigurationError

ENV_PREFIX = "ARGUS_"
ENV_NESTED_DELIMITER = "__"


def find_env_file() -> Path | None:
    """Locate the repository-root ``.env``, walking up from the working directory.

    Why walk instead of hardcoding a relative path: commands are legitimately run
    from the repo root (``make test``), from ``backend/`` (an IDE test runner) and
    from ``/app`` inside the container (no ``.env`` at all, pure environment
    variables). A fixed relative path is wrong in at least one of those.

    The walk stops at the repository root so a stray ``~/.env`` can never be
    picked up and silently configure a developer's machine.
    """
    for directory in (Path.cwd(), *Path.cwd().parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
        if (directory / ".git").is_dir():
            break
    return None


class DatabaseSettings(BaseModel):
    """MySQL connection and pool configuration."""

    host: str = "localhost"
    port: int = 3306
    user: str = "argus"
    password: SecretStr  # required: no default, so a missing value fails startup
    name: str = "argus"

    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout_seconds: int = 30
    # MySQL closes idle connections after wait_timeout (default 8h). Recycling at
    # 30 minutes keeps the pool well clear of that so we never hand out a socket
    # the server has already dropped.
    pool_recycle_seconds: int = 1800
    pool_pre_ping: bool = True
    connect_timeout_seconds: int = 10
    echo: bool = False

    @property
    def url(self) -> str:
        """SQLAlchemy async URL. Contains the password -- never log this."""
        password = quote_plus(self.password.get_secret_value())
        user = quote_plus(self.user)
        return f"mysql+asyncmy://{user}:{password}@{self.host}:{self.port}/{self.name}"

    @property
    def safe_url(self) -> str:
        """Same URL with the password masked, for logs and health output."""
        return f"mysql+asyncmy://{self.user}:***@{self.host}:{self.port}/{self.name}"


class RedisSettings(BaseModel):
    """Redis connection settings (cache, rate limiting, and the arq queue)."""

    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: SecretStr | None = None
    max_connections: int = 50
    socket_timeout_seconds: float = 5.0
    socket_connect_timeout_seconds: float = 5.0

    @property
    def url(self) -> str:
        """Redis URL including credentials if configured."""
        auth = f":{quote_plus(self.password.get_secret_value())}@" if self.password else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"

    @property
    def safe_url(self) -> str:
        """Redis URL with any password masked."""
        auth = ":***@" if self.password else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"


class QdrantSettings(BaseModel):
    """Qdrant connection settings and collection naming."""

    host: str = "localhost"
    port: int = 6333
    grpc_port: int = 6334
    prefer_grpc: bool = False
    api_key: SecretStr | None = None
    timeout_seconds: int = 30
    # On by default: the client refuses to talk to a server more than one minor
    # version away, and this check caught exactly that mismatch during Phase 1.
    # It runs on a background thread, so it is disabled where a deliberately
    # unreachable endpoint would make that thread warn about the wrong thing.
    check_compatibility: bool = True
    # Collections are named "{prefix}_{org_id}" so tenants are separated at the
    # collection level as well as by payload filter -- defence in depth for the
    # access-control story in Phase 3.
    collection_prefix: str = "argus"

    @property
    def url(self) -> str:
        """HTTP base URL for the Qdrant instance."""
        return f"http://{self.host}:{self.port}"


class LLMSettings(BaseModel):
    """NVIDIA NIM provider settings.

    Model ids live here and nowhere else; a call site asks for ``fast_model`` or
    ``strong_model`` by role, never by name, so swapping models for an experiment
    is a config change rather than a code change.
    """

    # `model_` is a protected namespace in pydantic v2; these are model *ids*,
    # not pydantic models, so the protection is disabled for this class only.
    model_config = ConfigDict(protected_namespaces=())

    base_url: str = "https://integrate.api.nvidia.com/v1"
    api_key: SecretStr  # required
    fast_model: str = "meta/llama-3.1-8b-instruct"
    strong_model: str = "meta/llama-3.3-70b-instruct"

    request_timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_base_delay_seconds: float = 0.5
    retry_max_delay_seconds: float = 20.0
    default_temperature: float = 0.0
    max_output_tokens: int = 1024

    # Off by default and never enabled implicitly: a warm response cache during a
    # benchmark would silently contaminate latency and cost measurements.
    response_cache_enabled: bool = False
    response_cache_ttl_seconds: int = 3600


class EmbeddingSettings(BaseModel):
    """Local sentence-transformers bi-encoder settings (CPU)."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str = "BAAI/bge-small-en-v1.5"
    dimension: int = 384
    batch_size: int = 32
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    normalize: bool = True
    max_seq_length: int = 512
    cache_ttl_seconds: int = 604800  # 7 days; embeddings are deterministic per model
    # Blocking work is pushed to a small thread pool. Bigger is not better: the
    # forward pass already uses every core through torch's own threading, so
    # extra Python threads just add contention.
    encode_threads: int = 2


class StorageSettings(BaseModel):
    """Where uploaded document bytes live.

    Local disk for now. The ingestion worker and the API are separate processes
    sharing a volume, which is why this is a path both must agree on rather than
    an in-memory handoff. Phase 11 can point it at object storage without any
    call site changing.
    """

    documents_path: Path = Path("var/documents")
    max_upload_bytes: int = 52_428_800  # 50 MiB
    allowed_mime_types: tuple[str, ...] = (
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
        "text/markdown",
        "text/html",
        "text/csv",
    )


class WorkerSettings(BaseModel):
    """Background job execution (arq).

    Ingestion never runs in the request path: parsing a 40-page PDF and embedding
    its chunks takes tens of seconds on CPU, and an HTTP request that does that
    holds a connection open and blocks the event loop the moment anything in the
    chain is synchronous.
    """

    queue_name: str = "argus:jobs"
    max_jobs: int = 4
    job_timeout_seconds: int = 900
    max_tries: int = 3
    keep_result_seconds: int = 3600
    health_check_interval_seconds: int = 60


class RetrievalSettings(BaseModel):
    """Chunking, hybrid search and reranking parameters.

    Every field here is an experiment variable in Phase 8's retrieval sweep.
    """

    model_config = ConfigDict(protected_namespaces=())

    # Chunk sizes are measured in TOKENS, not characters, because the context
    # budget the model enforces is in tokens.
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    min_chunk_tokens: int = 32
    # Parent chunks exist so retrieval can find a precise passage and then widen
    # to the surrounding context ("small-to-big"). They are stored but not
    # embedded; only children are searchable.
    parent_chunk_size_tokens: int = 2048
    small_to_big_enabled: bool = False

    top_k: int = 5
    candidate_pool_size: int = 50  # fused candidates handed to the reranker

    fusion_method: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = 60  # rank constant from the original RRF paper
    hybrid_alpha: float = 0.5  # weighted fusion only: 1.0 = pure dense, 0.0 = pure BM25

    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_top_n: int = 5

    hyde_enabled: bool = False
    multi_query_enabled: bool = False
    multi_query_count: int = 3
    min_score: float = 0.0
    # BM25 tokenised corpora are cached per org so an ingest only tokenises the
    # new chunks rather than the whole collection.
    bm25_cache_ttl_seconds: int = 86400
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


class AgentSettings(BaseModel):
    """Agent loop limits and adaptive-architecture switches.

    The limits are enforced in code, never by prompting. The switches exist so
    Phase 8 can ablate each component independently.
    """

    max_steps: int = 8
    max_tool_calls: int = 10
    max_total_tokens: int = 32000
    step_timeout_seconds: float = 60.0
    total_timeout_seconds: float = 180.0
    repeated_call_limit: int = 2  # identical (tool, args) calls before the loop breaks

    router_type: Literal["llm", "embedding"] = "llm"
    router_confidence_threshold: float = 0.6

    clarification_enabled: bool = True
    iterative_retrieval_enabled: bool = True
    max_retrieval_iterations: int = 3

    verifier_enabled: bool = True
    verification_max_retries: int = 1
    unsupported_claim_policy: Literal["retry", "strip", "abstain"] = "retry"


class AuthSettings(BaseModel):
    """Authentication and password hashing.

    argon2id parameters follow the OWASP Password Storage Cheat Sheet's
    "second choice" profile (19 MiB, t=2, p=1), which is the minimum they
    consider acceptable and is comfortably affordable on a laptop. They are
    configurable because the right cost depends on the hardware you deploy on,
    and because tests need to turn the cost *down* -- hashing at production cost
    in every auth test would add minutes to the suite.
    """

    # Declared before jwt_secret on purpose: pydantic validates fields in
    # declaration order, and the secret's length requirement depends on which
    # algorithm is in use.
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    # Required: signing key for access and refresh tokens. No default, so a
    # deployment cannot accidentally run on a well-known secret.
    jwt_secret: SecretStr
    jwt_issuer: str = "argus"
    jwt_audience: str = "argus-api"

    # Short-lived access tokens: they are stateless, so the only bound on a
    # stolen one is its lifetime. Revocation before expiry goes through the
    # Redis denylist written at logout.
    access_token_ttl_seconds: int = 900  # 15 minutes
    refresh_token_ttl_seconds: int = 1209600  # 14 days

    argon2_time_cost: int = 2
    argon2_memory_cost_kib: int = 19456
    argon2_parallelism: int = 1
    argon2_hash_length: int = 32
    argon2_salt_length: int = 16

    # Login rate limiting (Redis). Counted per (ip, username) so one attacker
    # cannot lock out a user by hammering their account from elsewhere, and
    # separately per ip so a spray across many usernames is still caught.
    login_max_attempts_per_identity: int = 5
    login_max_attempts_per_ip: int = 20
    login_rate_limit_window_seconds: int = 300

    password_min_length: int = 12

    @field_validator("jwt_secret")
    @classmethod
    def _check_secret_length(cls, value: SecretStr, info: ValidationInfo) -> SecretStr:
        """Reject a signing key shorter than the algorithm's hash output.

        RFC 7518 section 3.2 requires an HMAC key at least as long as the hash it
        feeds. PyJWT warns and signs anyway; a weak signing key is a complete
        authentication bypass once guessed, so ARGUS refuses to start rather than
        warn into a log nobody reads.

        A field validator rather than a model validator so the failure is
        attributed to ``jwt_secret`` and the startup error names
        ``ARGUS_AUTH__JWT_SECRET`` -- the variable an operator can actually set --
        rather than the settings group as a whole.
        """
        algorithm = info.data.get("jwt_algorithm", "HS256")
        minimum = {"HS256": 32, "HS384": 48, "HS512": 64}[algorithm]
        actual = len(value.get_secret_value().encode("utf-8"))
        if actual < minimum:
            raise ValueError(
                f"must be at least {minimum} bytes for {algorithm} (got {actual}). "
                'Generate one with: python -c "import secrets; '
                'print(secrets.token_urlsafe(64))"'
            )
        return value


class EvaluationSettings(BaseModel):
    """Evaluation harness settings.

    ``judge_model`` is deliberately separate from ``llm.strong_model``: an LLM
    judge scoring answers produced by itself is not an independent measurement.
    Phase 8 asserts the two differ before a run starts.
    """

    model_config = ConfigDict(protected_namespaces=())

    dataset_path: Path = Path("datasets/argus_eval_v1.jsonl")
    judge_model: str = "mistralai/mixtral-8x22b-instruct-v0.1"
    repetitions: int = 3
    concurrency: int = 4
    bootstrap_samples: int = 10000
    confidence_level: float = 0.95
    significance_alpha: float = 0.05
    smoke_dataset_size: int = 25
    regression_threshold: float = 0.05


class ObservabilitySettings(BaseModel):
    """Logging and tracing behaviour."""

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    # Phase 10 requirement wired early: raw document text can be excluded from
    # persisted trace spans, since spans otherwise hold verbatim customer content.
    redact_document_text_in_traces: bool = False
    trace_flush_interval_seconds: float = 1.0
    trace_max_payload_chars: int = 8000
    # Budget for a single dependency probe in GET /health/ready. Deliberately
    # short: a readiness probe that hangs is worse than one that reports failure,
    # because an orchestrator waiting on it cannot restart the container.
    health_check_timeout_seconds: float = 5.0


class Settings(BaseSettings):
    """Root settings object. Construct via :func:`get_settings`."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter=ENV_NESTED_DELIMITER,
        env_file=find_env_file(),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    environment: Literal["local", "test", "ci", "production"] = "local"
    debug: bool = False
    app_name: str = "argus"
    app_version: str = "0.1.0"

    api_host: str = "0.0.0.0"  # noqa: S104 - binding all interfaces is intended in-container
    api_port: int = 8000
    docs_enabled: bool = True
    request_id_header: str = "X-Request-ID"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    # Groups containing a required secret have no default and must come from env.
    database: DatabaseSettings
    llm: LLMSettings
    auth: AuthSettings

    redis: RedisSettings = Field(default_factory=RedisSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    worker: WorkerSettings = Field(default_factory=WorkerSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    agents: AgentSettings = Field(default_factory=AgentSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    @property
    def is_production(self) -> bool:
        """True when running in the production environment."""
        return self.environment == "production"


def _env_var_name(location: tuple[int | str, ...]) -> str:
    """Render a pydantic error location as the environment variable that feeds it."""
    parts = [str(part) for part in location if not isinstance(part, int)]
    return ENV_PREFIX + ENV_NESTED_DELIMITER.join(part.upper() for part in parts)


def _describe_error(error: ErrorDetails) -> list[tuple[str, str]]:
    """Turn one pydantic error into (variable, message) pairs an operator can act on.

    The interesting case is a settings group that is missing entirely. pydantic
    reports the location as ``("llm",)``, which renders as ``ARGUS_LLM`` -- a
    variable that does not exist and cannot be set. When that happens the group is
    expanded into the required leaves the operator actually has to provide, so the
    message names ``ARGUS_LLM__API_KEY`` instead.
    """
    location = error["loc"]
    if len(location) == 1 and error["type"] == "missing":
        field = Settings.model_fields.get(str(location[0]))
        annotation = field.annotation if field is not None else None
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            required = [name for name, sub in annotation.model_fields.items() if sub.is_required()]
            if required:
                return [(_env_var_name((*location, name)), "Field required") for name in required]
    return [(_env_var_name(location), error["msg"])]


def build_settings(**overrides: Any) -> Settings:
    """Construct :class:`Settings`, converting validation failure into a loud error.

    pydantic's default ``ValidationError`` names fields (``llm.api_key``) but not
    the environment variables an operator must actually set. Since the most common
    real-world failure here is "container started without a secret", the message is
    rewritten to name the variables directly.
    """
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        described = [pair for error in exc.errors() for pair in _describe_error(error)]
        detail = "\n".join(sorted(f"  {var}: {msg}" for var, msg in described))
        raise ConfigurationError(
            "ARGUS cannot start: configuration is invalid or incomplete.\n"
            f"{detail}\n"
            "Set these in the environment or in a repository-root .env file "
            "(copy backend/.env.example to .env to get started).",
            details={"invalid": [var for var, _ in described]},
        ) from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton.

    Cached because reading and validating the environment on every request would
    be wasted work, and because a single object identity makes it possible for the
    experiment recorder in Phase 8 to snapshot exactly what the process is using.
    Tests call ``get_settings.cache_clear()`` after mutating the environment.
    """
    return build_settings()
