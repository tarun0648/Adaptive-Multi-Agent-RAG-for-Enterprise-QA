# Architecture Decision Records

Short records of decisions that were not obvious, had a real alternative, and
would be expensive to reverse. Format and rules: [ADR 0001](0001-record-architecture-decisions.md).

| # | Decision | Status | Phase |
|---|----------|--------|-------|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted | 1 |
| [0002](0002-all-python-backend.md) | All-Python backend, no Node service | Accepted | 1 |
| [0003](0003-docker-compose-test-stack-over-testcontainers.md) | docker-compose test profile instead of testcontainers | Accepted | 1 |
| [0004](0004-permission-model-for-pre-filtered-retrieval.md) | Shape the permission model around pre-filtered retrieval | Accepted | 2 |
| [0005](0005-bigint-primary-keys.md) | BIGINT primary keys, with authorization as the tenant boundary | Accepted | 2 |
| [0006](0006-auditing-at-the-unit-of-work.md) | Audit at the unit of work, not at the route | Accepted | 2 |
| [0007](0007-pypdf-over-pdfplumber.md) | pypdf for PDF extraction, and heuristic structure | Accepted | 3 |
| [0008](0008-page-level-retrieval-labels.md) | Label retrieval relevance by page, not by chunk | Accepted | 3 |
