"""Yordamchi funksiyalar: xabarlarni bo'lish va ruxsatlarni tekshirish."""

from __future__ import annotations

TELEGRAM_MAX_MESSAGE_LENGTH = 4096


def split_message(text: str, max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    """Uzun matnni Telegram limiti bo'yicha mantiqiy bo'laklarga ajratadi."""
    if not text:
        return [""]
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text

    while len(remaining) > max_length:
        window = remaining[:max_length]
        split_at = -1

        for separator in ("\n\n", "\n", " "):
            pos = window.rfind(separator)
            if pos > max_length // 3:
                split_at = pos + len(separator)
                break

        if split_at <= 0:
            split_at = max_length

        chunk = remaining[:split_at].rstrip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)

    return chunks


def is_user_allowed(user_id: int | None, allowed_user_ids: frozenset[int]) -> bool:
    """Foydalanuvchi botdan foydalanish huquqiga ega ekanligini tekshiradi."""
    if not allowed_user_ids:
        return True
    if user_id is None:
        return False
    return user_id in allowed_user_ids


def is_admin(user_id: int | None, admin_user_ids: frozenset[int]) -> bool:
    """Foydalanuvchi admin panelga kira olishini tekshiradi."""
    return user_id is not None and user_id in admin_user_ids
