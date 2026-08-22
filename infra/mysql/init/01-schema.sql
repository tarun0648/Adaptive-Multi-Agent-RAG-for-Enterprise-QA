-- Runs once, on first initialisation of an empty MySQL data directory.
--
-- Schema objects are NOT created here. Every table in ARGUS is created by an
-- Alembic migration (Phase 2) so that the schema has exactly one source of
-- truth and can be rolled backward as well as forward. Putting DDL in this file
-- would create a second, unversioned source of truth.
--
-- This file exists only for things Alembic cannot own: server-level settings
-- and additional databases/roles.

-- utf8mb4 end to end. Document text contains emoji, curly quotes and CJK, and
-- utf8mb3 silently mangles all three.
ALTER DATABASE argus CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;

-- Phase 6 adds a dedicated read-only user here, used exclusively by the
-- text-to-SQL agent so that a prompt injection cannot write, regardless of what
-- the SQL validator lets through. Deliberately not created yet: no code uses it.
