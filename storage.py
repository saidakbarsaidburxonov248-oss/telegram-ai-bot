"""Chat sessiyalari va suhbat tarixi uchun saqlash qatlami (MongoDB va xotira)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol


@dataclass
class StoredChatSession:
    """Saqlanadigan chat holati."""

    chat_id: int
    model: str
    system_instruction: str
    history: list[dict[str, Any]] = field(default_factory=list)
    voice_reply: bool = False


def sanitize_content_for_storage(content: dict[str, Any]) -> dict[str, Any]:
    """Katta binar media qismlarini MongoDB uchun yengil matn belgisiga almashtiradi."""
    sanitized_parts: list[dict[str, Any]] = []
    for part in content.get("parts") or []:
        if not isinstance(part, dict):
            continue
        if "inlineData" in part:
            mime_type = (part["inlineData"] or {}).get("mimeType", "media")
            sanitized_parts.append({"text": f"[Yuborilgan media: {mime_type}]"})
        elif "text" in part:
            sanitized_parts.append({"text": part["text"]})
    return {
        "role": content.get("role", "user"),
        "parts": sanitized_parts,
    }


class ChatStorage(Protocol):
    """Chat sessiyalarini saqlash interfeysi."""

    async def get_session(
        self,
        chat_id: int,
        default_model: str,
        default_system: str,
    ) -> StoredChatSession:
        """Chat sessiyasini oladi yoki yangisini qaytaradi."""

    async def save_session(self, session: StoredChatSession) -> None:
        """Chat sessiyasini saqlaydi."""

    async def reset_history(
        self,
        chat_id: int,
        default_model: str,
        default_system: str,
    ) -> int:
        """Suhbat tarixini tozalaydi va o'chirilgan xabarlar sonini qaytaradi."""

    async def list_chat_ids(self) -> list[int]:
        """Saqlangan barcha chat ID larini qaytaradi."""

    async def close(self) -> None:
        """Saqlash ulanishini yopadi."""


class InMemoryChatStorage:
    """MONGODB_URI berilmaganda ishlatiladigan tezkor RAM saqlash."""

    def __init__(self) -> None:
        self._sessions: dict[int, StoredChatSession] = {}

    async def get_session(
        self,
        chat_id: int,
        default_model: str,
        default_system: str,
    ) -> StoredChatSession:
        session = self._sessions.get(chat_id)
        if session is None:
            session = StoredChatSession(
                chat_id=chat_id,
                model=default_model,
                system_instruction=default_system,
            )
            self._sessions[chat_id] = session
        return session

    async def save_session(self, session: StoredChatSession) -> None:
        self._sessions[session.chat_id] = session

    async def reset_history(
        self,
        chat_id: int,
        default_model: str,
        default_system: str,
    ) -> int:
        session = await self.get_session(chat_id, default_model, default_system)
        cleared = len(session.history)
        session.history.clear()
        return cleared

    async def list_chat_ids(self) -> list[int]:
        return list(self._sessions)

    async def close(self) -> None:
        return None


class MongoChatStorage:
    """MongoDB orqali doimiy chat tarixi va sozlamalar saqlash."""

    def __init__(
        self,
        mongodb_uri: str,
        db_name: str = "telegram_ai_bot",
        collection_name: str = "chat_sessions",
        client: Any | None = None,
    ) -> None:
        if client is None:
            from pymongo import MongoClient

            client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=5000)
        self._client = client
        self._collection = self._client[db_name][collection_name]

    def _get_or_create_sync(
        self,
        chat_id: int,
        default_model: str,
        default_system: str,
    ) -> StoredChatSession:
        doc = self._collection.find_one({"_id": chat_id})
        if not doc:
            session = StoredChatSession(
                chat_id=chat_id,
                model=default_model,
                system_instruction=default_system,
            )
            self._save_sync(session)
            return session

        return StoredChatSession(
            chat_id=chat_id,
            model=doc.get("model") or default_model,
            system_instruction=doc.get("system_instruction") or default_system,
            history=list(doc.get("history") or []),
            voice_reply=bool(doc.get("voice_reply", False)),
        )

    def _save_sync(self, session: StoredChatSession) -> None:
        sanitized_history = [sanitize_content_for_storage(item) for item in session.history]
        self._collection.update_one(
            {"_id": session.chat_id},
            {
                "$set": {
                    "model": session.model,
                    "system_instruction": session.system_instruction,
                    "history": sanitized_history,
                    "voice_reply": session.voice_reply,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
            upsert=True,
        )

    def _reset_sync(
        self,
        chat_id: int,
        default_model: str,
        default_system: str,
    ) -> int:
        doc = self._collection.find_one({"_id": chat_id})
        cleared = len(doc.get("history") or []) if doc else 0
        self._collection.update_one(
            {"_id": chat_id},
            {
                "$set": {
                    "history": [],
                    "updated_at": datetime.now(timezone.utc),
                },
                "$setOnInsert": {
                    "model": default_model,
                    "system_instruction": default_system,
                },
            },
            upsert=True,
        )
        return cleared

    async def ping(self) -> None:
        """MongoDB ulanishini tekshiradi."""
        await asyncio.to_thread(self._client.admin.command, "ping")

    async def get_session(
        self,
        chat_id: int,
        default_model: str,
        default_system: str,
    ) -> StoredChatSession:
        return await asyncio.to_thread(
            self._get_or_create_sync,
            chat_id,
            default_model,
            default_system,
        )

    async def save_session(self, session: StoredChatSession) -> None:
        await asyncio.to_thread(self._save_sync, session)

    async def reset_history(
        self,
        chat_id: int,
        default_model: str,
        default_system: str,
    ) -> int:
        return await asyncio.to_thread(
            self._reset_sync,
            chat_id,
            default_model,
            default_system,
        )

    def _list_chat_ids_sync(self) -> list[int]:
        ids: list[int] = []
        for value in self._collection.distinct("_id"):
            try:
                ids.append(int(value))
            except (TypeError, ValueError):
                continue
        return ids

    async def list_chat_ids(self) -> list[int]:
        return await asyncio.to_thread(self._list_chat_ids_sync)

    async def close(self) -> None:
        await asyncio.to_thread(self._client.close)
