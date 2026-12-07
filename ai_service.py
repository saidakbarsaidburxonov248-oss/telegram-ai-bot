"""Ko'p AI provayderli va doimiy chat kontekstli AI xizmati."""

from __future__ import annotations

import asyncio
import base64
from typing import Any, Sequence

import httpx

from ai_providers import (
    AIResult,
    AllAIProvidersFailedError,
    MultiProviderRouter,
)
from config import BotConfig
from storage import (
    ChatStorage,
    InMemoryChatStorage,
    MongoChatStorage,
    StoredChatSession,
)

# Eski importlar bilan moslik uchun alias
GeminiAPIError = AllAIProvidersFailedError


def create_storage_from_config(config: BotConfig) -> ChatStorage:
    """Konfiguratsiyaga qarab MongoDB yoki RAM saqlash backendini yaratadi."""
    if config.mongodb_uri:
        return MongoChatStorage(
            mongodb_uri=config.mongodb_uri,
            db_name=config.mongodb_db_name,
        )
    return InMemoryChatStorage()


class GeminiAIService:
    """Har bir chat uchun alohida kontekstli va ko'p AI zaxirali xizmat."""

    def __init__(
        self,
        config: BotConfig,
        http_client: httpx.AsyncClient | None = None,
        storage: ChatStorage | None = None,
    ) -> None:
        self._config = config
        self._router = MultiProviderRouter(
            providers=config.effective_providers(),
            http_client=http_client,
        )
        self._storage: ChatStorage = storage or create_storage_from_config(config)
        self._locks: dict[int, asyncio.Lock] = {}
        self._last_used: dict[int, str] = {}

    @property
    def storage(self) -> ChatStorage:
        return self._storage

    @property
    def router(self) -> MultiProviderRouter:
        return self._router

    def _get_lock(self, chat_id: int) -> asyncio.Lock:
        lock = self._locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[chat_id] = lock
        return lock

    async def close(self) -> None:
        """HTTP klient va saqlash ulanishini yopadi."""
        await self._router.close()
        await self._storage.close()

    async def get_session(self, chat_id: int) -> StoredChatSession:
        """Chat sessiyasini saqlash backendidan oladi."""
        return await self._storage.get_session(
            chat_id=chat_id,
            default_model=self._config.gemini_model,
            default_system=self._config.system_instruction,
        )

    async def reset_history(self, chat_id: int) -> int:
        """Chat suhbat tarixini tozalaydi va o'chirilgan xabarlar sonini qaytaradi."""
        async with self._get_lock(chat_id):
            return await self._storage.reset_history(
                chat_id=chat_id,
                default_model=self._config.gemini_model,
                default_system=self._config.system_instruction,
            )

    async def set_model(self, chat_id: int, model: str) -> None:
        """Chat uchun faol model/rejimni o'zgartiradi va saqlaydi."""
        async with self._get_lock(chat_id):
            session = await self.get_session(chat_id)
            session.model = model
            await self._storage.save_session(session)

    async def set_voice_reply(self, chat_id: int, enabled: bool) -> bool:
        """Chat uchun har doim ovozli javob berish rejimini yoqadi/o'chiradi."""
        async with self._get_lock(chat_id):
            session = await self.get_session(chat_id)
            session.voice_reply = enabled
            await self._storage.save_session(session)
            return session.voice_reply

    async def set_system_instruction(self, chat_id: int, instruction: str | None) -> str:
        """Chat uchun tizim ko'rsatmasini yangilaydi yoki asl holatga qaytaradi."""
        async with self._get_lock(chat_id):
            session = await self.get_session(chat_id)
            if (
                instruction is None
                or not instruction.strip()
                or instruction.strip().lower() == "default"
            ):
                session.system_instruction = self._config.system_instruction
            else:
                session.system_instruction = instruction.strip()
            await self._storage.save_session(session)
            return session.system_instruction

    def get_provider_statuses(self) -> list[dict[str, Any]]:
        """Barcha sozlangan AI provayderlar holatini qaytaradi."""
        return self._router.get_provider_statuses()

    async def get_stats(self, chat_id: int) -> dict[str, Any]:
        """Joriy chat statistikasini qaytaradi."""
        session = await self.get_session(chat_id)
        storage_type = "MongoDB" if isinstance(self._storage, MongoChatStorage) else "Xotira (RAM)"
        return {
            "model": session.model,
            "last_ai": self._last_used.get(chat_id, "hali so'rov yuborilmagan"),
            "history_count": len(session.history),
            "max_history": self._config.max_history_messages,
            "is_custom_system": session.system_instruction != self._config.system_instruction,
            "system_instruction": session.system_instruction,
            "voice_reply": session.voice_reply,
            "storage_type": storage_type,
            "providers_count": len(self._config.effective_providers()),
        }

    async def generate_reply_result(
        self,
        chat_id: int,
        text: str | None = None,
        media_parts: Sequence[tuple[bytes, str]] = (),
    ) -> AIResult:
        """Matn va/yoki media asosida avtomatik AI zaxirasi bilan javob yaratadi."""
        parts: list[dict[str, Any]] = []
        for data, mime_type in media_parts:
            encoded = base64.b64encode(data).decode("ascii")
            parts.append(
                {
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": encoded,
                    }
                }
            )

        if text and text.strip():
            parts.append({"text": text.strip()})

        if not parts:
            raise ValueError("Kamida matn yoki media qism bo'lishi kerak.")

        user_content = {"role": "user", "parts": parts}

        async with self._get_lock(chat_id):
            session = await self.get_session(chat_id)
            result = await self._router.generate(
                system_instruction=session.system_instruction,
                contents=[*session.history, user_content],
                preferred_model=session.model,
                has_media=bool(media_parts),
            )
            self._last_used[chat_id] = f"{result.provider}/{result.model}"

            session.history.append(user_content)
            session.history.append({"role": "model", "parts": [{"text": result.text}]})

            max_items = self._config.max_history_messages
            if len(session.history) > max_items:
                session.history = session.history[-max_items:]

            await self._storage.save_session(session)

        return result

    async def generate_reply(
        self,
        chat_id: int,
        text: str | None = None,
        media_parts: Sequence[tuple[bytes, str]] = (),
    ) -> str:
        """Matn va/yoki media fayllar asosida AI javob matnini qaytaradi."""
        result = await self.generate_reply_result(
            chat_id=chat_id,
            text=text,
            media_parts=media_parts,
        )
        return result.text
