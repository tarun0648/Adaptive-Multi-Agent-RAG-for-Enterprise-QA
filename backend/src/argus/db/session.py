"""Request-scoped database sessions.

Sessions are **not** committed automatically when a request succeeds. That is a
deliberate choice with a real cost -- a route that forgets to commit loses its
work silently -- but the alternative is worse here: an implicit commit at the end
of the request would also commit whatever a half-finished handler happened to
leave in the session, and the audit listeners write into this same transaction,
so "the mutation and its audit row commit together, or neither does" has to be
an explicit, visible decision rather than a side effect of returning a response.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield a session bound to this request, rolling back on any exception."""
    factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


SessionDep = Annotated[AsyncSession, Depends(get_session)]
