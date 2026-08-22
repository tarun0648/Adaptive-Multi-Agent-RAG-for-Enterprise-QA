"""FastAPI dependencies exposing process-wide resources to route handlers.

Resources are built once in the lifespan and stashed on ``app.state``. These
accessors exist so route handlers never touch ``app.state`` directly -- that
keeps the attribute names in one place and gives handlers a typed object.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine

from argus.config import Settings


def get_settings_from_state(request: Request) -> Settings:
    """Return the settings object this app was built with."""
    settings: Settings = request.app.state.settings
    return settings


def get_engine(request: Request) -> AsyncEngine:
    """Return the process-wide SQLAlchemy engine."""
    engine: AsyncEngine = request.app.state.engine
    return engine


def get_redis(request: Request) -> Redis:
    """Return the process-wide Redis client."""
    client: Redis = request.app.state.redis
    return client


def get_qdrant(request: Request) -> AsyncQdrantClient:
    """Return the process-wide Qdrant client."""
    client: AsyncQdrantClient = request.app.state.qdrant
    return client


SettingsDep = Annotated[Settings, Depends(get_settings_from_state)]
EngineDep = Annotated[AsyncEngine, Depends(get_engine)]
RedisDep = Annotated[Redis, Depends(get_redis)]
QdrantDep = Annotated[AsyncQdrantClient, Depends(get_qdrant)]
