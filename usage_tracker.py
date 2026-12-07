"""Botdan foydalanish statistikasini yig'ish va saqlash moduli (MongoDB va xotira)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Protocol

from config import BotConfig

STATS_DOC_ID = "global"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UsageTracker(Protocol):
    """Foydalanish statistikasini yozish interfeysi."""

    async def increment(
        self,
        key: str,
        user_id: int | None = None,
        amount: int = 1,
    ) -> None:
        """Hisoblagichni oshiradi."""

    async def snapshot(self) -> dict[str, Any]:
        """Joriy statistika nusxasini qaytaradi."""

    async def close(self) -> None:
        """Ulanishni yopadi."""


class InMemoryUsageTracker:
    """MONGODB_URI berilmaganda ishlatiladigan RAM statistikasi."""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._users: dict[int, int] = {}
        self._started_at = _utcnow()

    async def increment(
        self,
        key: str,
        user_id: int | None = None,
        amount: int = 1,
    ) -> None:
        self._counters[key] = self._counters.get(key, 0) + amount
        if user_id is not None:
            self._users[user_id] = self._users.get(user_id, 0) + amount

    async def snapshot(self) -> dict[str, Any]:
        return {
            "counters": dict(self._counters),
            "users": dict(self._users),
            "started_at": self._started_at,
            "storage": "Xotira (RAM)",
        }

    async def close(self) -> None:
        return None


class MongoUsageTracker:
    """MongoDB orqali doimiy foydalanish statistikasi."""

    def __init__(
        self,
        mongodb_uri: str,
        db_name: str = "telegram_ai_bot",
        collection_name: str = "usage_stats",
        client: Any | None = None,
    ) -> None:
        if client is None:
            from pymongo import MongoClient

            client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=5000)
        self._client = client
        self._collection = self._client[db_name][collection_name]

    def _increment_sync(self, key: str, user_id: int | None, amount: int) -> None:
        update: dict[str, Any] = {
            "$inc": {f"counters.{key}": amount},
            "$setOnInsert": {"started_at": _utcnow()},
        }
        if user_id is not None:
            update["$inc"][f"users.{user_id}"] = amount
        self._collection.update_one({"_id": STATS_DOC_ID}, update, upsert=True)

    async def increment(
        self,
        key: str,
        user_id: int | None = None,
        amount: int = 1,
    ) -> None:
        await asyncio.to_thread(self._increment_sync, key, user_id, amount)

    def _snapshot_sync(self) -> dict[str, Any]:
        doc = self._collection.find_one({"_id": STATS_DOC_ID}) or {}
        raw_users = doc.get("users") or {}
        users: dict[int, int] = {}
        for raw_id, count in raw_users.items():
            try:
                users[int(raw_id)] = int(count)
            except (TypeError, ValueError):
                continue
        return {
            "counters": dict(doc.get("counters") or {}),
            "users": users,
            "started_at": doc.get("started_at") or _utcnow(),
            "storage": "MongoDB",
        }

    async def snapshot(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._snapshot_sync)

    async def close(self) -> None:
        await asyncio.to_thread(self._client.close)


def create_usage_tracker_from_config(config: BotConfig) -> UsageTracker:
    """Konfiguratsiyaga qarab MongoDB yoki RAM statistika backendini yaratadi."""
    if config.mongodb_uri:
        return MongoUsageTracker(
            mongodb_uri=config.mongodb_uri,
            db_name=config.mongodb_db_name,
        )
    return InMemoryUsageTracker()
