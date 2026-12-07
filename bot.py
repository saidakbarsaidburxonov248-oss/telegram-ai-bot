"""Ko'p AI provayderli, MongoDB xotirali, ovozli qo'ng'iroqli Telegram AI boti."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
import signal
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
    WebAppInfo,
)
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ai_providers import AllAIProvidersFailedError
from ai_service import GeminiAIService
from config import MAX_FILE_BYTES, BotConfig, load_config
from image_service import (
    GeneratedImage,
    ImageGenerationError,
    ImageService,
    parse_prompt_and_size,
)
from pdf_service import text_to_pdf
from storage import MongoChatStorage
from usage_tracker import UsageTracker, create_usage_tracker_from_config
from utils import is_admin, is_user_allowed, split_message
from voice_service import VoiceService, VoiceServiceError
from web_server import start_http_server

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TEXT_FILE_EXTENSIONS = frozenset(
    {
        ".txt",
        ".md",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".csv",
        ".html",
        ".css",
        ".sql",
        ".sh",
        ".xml",
        ".log",
    }
)
MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._:/\-]{1,100}$")
SUPPORTED_BINARY_MIME_PREFIXES = ("image/", "audio/", "video/")
SUPPORTED_BINARY_MIMES = frozenset({"application/pdf"})


def _get_service(context: ContextTypes.DEFAULT_TYPE) -> GeminiAIService:
    return context.application.bot_data["ai_service"]


def _get_voice_service(context: ContextTypes.DEFAULT_TYPE) -> VoiceService:
    return context.application.bot_data["voice_service"]


def _get_image_service(context: ContextTypes.DEFAULT_TYPE) -> ImageService:
    return context.application.bot_data["image_service"]


def _get_usage(context: ContextTypes.DEFAULT_TYPE) -> UsageTracker:
    return context.application.bot_data["usage_tracker"]


async def _track(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    key: str,
    amount: int = 1,
) -> None:
    """Statistikani xavfsiz (xatoga chidamli) tarzda yozadi."""
    try:
        user = update.effective_user
        await _get_usage(context).increment(
            key,
            user_id=user.id if user else None,
            amount=amount,
        )
    except Exception:
        logger.exception("Statistikani yozishda xato")


def _get_config(context: ContextTypes.DEFAULT_TYPE) -> BotConfig:
    return context.application.bot_data["config"]


def _build_main_keyboard(config: BotConfig) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    if config.public_url:
        rows.append(
            [
                InlineKeyboardButton(
                    "📞 AI ga qo'ng'iroq qilish",
                    web_app=WebAppInfo(url=f"{config.public_url}/call"),
                )
            ]
        )
    rows.extend(
        [
            [
                InlineKeyboardButton("🔄 Suhbatni tozalash", callback_data="action:reset"),
                InlineKeyboardButton("🤖 Modelni tanlash", callback_data="action:models"),
            ],
            [
                InlineKeyboardButton("🌐 AI provayderlar", callback_data="action:providers"),
                InlineKeyboardButton("🔊 Ovozli javob", callback_data="action:voice"),
            ],
            [
                InlineKeyboardButton("🎨 Rasm yaratish", callback_data="action:image"),
            ],
            [
                InlineKeyboardButton("📊 Statistika", callback_data="action:stats"),
                InlineKeyboardButton("❓ Yordam", callback_data="action:help"),
            ],
        ]
    )
    return InlineKeyboardMarkup(rows)


def _get_selectable_models(config: BotConfig) -> list[str]:
    models: list[str] = ["auto"]
    for prov in config.effective_providers():
        for model in prov.models:
            option = model if prov.name == "gemini" else f"{prov.name}:{model}"
            if option not in models:
                models.append(option)
    return models


def _build_model_keyboard(active_model: str, config: BotConfig) -> InlineKeyboardMarkup:
    buttons = []
    for option in _get_selectable_models(config):
        label = "⚡ auto (avto-almashish)" if option == "auto" else option
        prefix = "✅ " if option == active_model else ""
        buttons.append(
            [InlineKeyboardButton(f"{prefix}{label}", callback_data=f"model:{option}")]
        )
    return InlineKeyboardMarkup(buttons)


def _help_text() -> str:
    return (
        "🤖 *Telegram AI Bot imkoniyatlari*\n\n"
        "Bot bir nechta bepul AI xizmatlariga (Gemini, Groq, OpenRouter, Cerebras, Mistral va boshqalar) "
        "ulanadi. Birining limiti tugasa, avtomatik ravishda keyingisiga o'tadi.\n\n"
        "*Ovozli suhbat va qo'ng'iroq:*\n"
        "• Menga ovozli xabar yuborsangiz, ham matn, ham ovozli javob qaytaraman.\n"
        "• /call — Jonli AI qo'ng'iroq oynasini ochish (xuddi telefonda gaplashgandek).\n"
        "• /voice — Matnli xabarlarga ham ovozli javob berishni yoqish/o'chirish.\n\n"
        "*Rasm yaratish va tahrirlash:*\n"
        "• /img `<tavsif>` — matn tavsifidan rasm yaratish "
        "(masalan: `/img quyosh botayotgan tog'lar, akvarel uslubida`).\n"
        "• O'lcham: tavsif boshiga `16:9`, `9:16`, `1:1`, `4:3`, `3:4` yoki `1024x768` yozing "
        "(masalan: `/img 16:9 kosmosdagi mushuk`).\n"
        "• Tahrirlash: rasm yuborib izohiga `/img <o'zgarish>` yozing "
        "yoki rasmga javoban `/img <o'zgarish>` yuboring.\n\n"
        "*PDF yaratish:*\n"
        "• /pdf `<matn yoki kod>` — matnni PDF hujjatga aylantirish.\n"
        "• Matn/kod faylini yuborib izohiga `/pdf` yozing yoki faylga javoban `/pdf` yuboring.\n\n"
        "*Boshqa buyruqlar:*\n"
        "• /start — Bosh menyu\n"
        "• /help — Yordam va qo'llanma\n"
        "• /reset yoki /clear — Suhbat tarixini tozalash\n"
        "• /model — AI rejim/modelini tanlash (`auto` tavsiya etiladi)\n"
        "• /providers — Ulangan AI provayderlar va limit holati\n"
        "• /system `<matn>` — Bot rolini o'zgartirish (`/system default` — asl holatga qaytarish)\n"
        "• /stats — Joriy chat statistikasi\n"
        "• /admin — Admin panel va umumiy statistika (faqat adminlar uchun)\n"
        "• /broadcast `<matn>` — Barcha chatlarga xabar yuborish (faqat adminlar uchun)"
    )


def _format_stats(stats: dict[str, object]) -> str:
    mode_label = "Maxsus (/system)" if stats["is_custom_system"] else "Standart"
    voice_label = "Yoqilgan 🔊" if stats.get("voice_reply") else "Faqat ovozli xabarlarda"
    return (
        "📊 *Joriy chat statistikasi*\n\n"
        f"• Tanlangan rejim: `{stats['model']}`\n"
        f"• Oxirgi javob bergan AI: `{stats['last_ai']}`\n"
        f"• Ulangan AI provayderlar: {stats['providers_count']} ta\n"
        f"• Ovozli javob rejimi: {voice_label}\n"
        f"• Xotira turi: {stats['storage_type']}\n"
        f"• Xotiradagi xabarlar: {stats['history_count']} / {stats['max_history']}\n"
        f"• Tizim ko'rsatmasi: {mode_label}"
    )


def _format_providers(statuses: list[dict[str, object]]) -> str:
    if not statuses:
        return "⚠️ Hech qanday AI provayder sozlanmagan."
    lines = ["🌐 *Ulangan AI provayderlar (zaxira zanjiri tartibida):*\n"]
    for idx, item in enumerate(statuses, start=1):
        ready = int(item["ready_keys"])
        total = int(item["total_keys"])
        wait = int(item["cooldown_seconds"])
        status_text = (
            f"🟢 Tayyor ({ready}/{total} kalit)"
            if ready > 0
            else f"⏳ Limit/kutishda ({wait}s)"
        )
        models_preview = ", ".join(item["models"])
        lines.append(
            f"{idx}. *{item['name'].upper()}* — {status_text}\n"
            f"   Modellar: `{models_preview}`"
        )
    return "\n".join(lines)


def _format_uptime(started_at: datetime, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    total = max(0, int((now - started_at).total_seconds()))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    parts: list[str] = []
    if days:
        parts.append(f"{days} kun")
    if hours:
        parts.append(f"{hours} soat")
    parts.append(f"{minutes} daqiqa")
    return " ".join(parts)


def _format_admin_panel(snapshot: dict[str, Any], config: BotConfig) -> str:
    counters = snapshot.get("counters") or {}
    users = snapshot.get("users") or {}
    started_at = snapshot.get("started_at")
    uptime = _format_uptime(started_at) if isinstance(started_at, datetime) else "noma'lum"

    def count(key: str) -> int:
        return int(counters.get(key, 0))

    provider_lines = [
        f"   • {key.split(':', 1)[1]}: {counters[key]}"
        for key in sorted(counters)
        if key.startswith("provider:") and counters[key]
    ]
    top_users = sorted(users.items(), key=lambda pair: pair[1], reverse=True)[:5]
    top_lines = [
        f"{idx}. `{user_id}` — {total} amal"
        for idx, (user_id, total) in enumerate(top_users, start=1)
    ]

    lines = [
        "🛠 *Admin panel*",
        "",
        f"⏱ Ishlash vaqti: {uptime}",
        f"👥 Faol foydalanuvchilar: {len(users)}",
        "",
        f"💬 Matnli xabarlar: {count('messages')}",
        f"🖼 Rasmlar: {count('photos')} "
        f"(yaratilgan: {count('images')}, tahrirlangan: {count('image_edits')})",
        f"🎤 Ovozli xabarlar: {count('voice')}",
        f"📄 Hujjatlar: {count('documents')}",
        "",
        f"🤖 AI so'rovlari: {count('ai_requests')}",
        f"   • Xatolar: {count('ai_errors')}",
        f"   • Zaxiraga o'tishlar: {count('ai_failovers')}",
    ]
    if provider_lines:
        lines.append("   • Provayderlar bo'yicha:")
        lines.extend(provider_lines)
    storage_label = snapshot.get("storage") or "noma'lum"
    lines += [
        "",
        f"💾 Statistika manbasi: {storage_label}",
        f"🌐 Ulangan AI provayderlar: {len(config.effective_providers())} ta",
    ]
    if top_lines:
        lines += ["", "🏆 *Eng faol foydalanuvchilar:*", *top_lines]
    return "\n".join(lines)


def _build_admin_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📊 Statistika", callback_data="admin:stats"),
                InlineKeyboardButton("👥 Foydalanuvchilar", callback_data="admin:users"),
            ],
            [
                InlineKeyboardButton("🌐 Provayderlar", callback_data="admin:providers"),
                InlineKeyboardButton("📢 Xabar yuborish", callback_data="admin:broadcast"),
            ],
            [
                InlineKeyboardButton("🔄 Yangilash", callback_data="admin:refresh"),
            ],
        ]
    )


def _format_admin_users(snapshot: dict[str, Any], chat_count: int) -> str:
    users = snapshot.get("users") or {}
    lines = [
        "👥 *Foydalanuvchilar*",
        "",
        f"Saqlangan chatlar: {chat_count} ta",
        f"Faol foydalanuvchilar: {len(users)} ta",
        "",
    ]
    top_users = sorted(users.items(), key=lambda pair: pair[1], reverse=True)[:15]
    if top_users:
        lines.append("*Eng faol 15 ta:*")
        lines.extend(
            f"{idx}. `{user_id}` — {total} amal"
            for idx, (user_id, total) in enumerate(top_users, start=1)
        )
    else:
        lines.append("Hali ma'lumot yig'ilmagan.")
    return "\n".join(lines)


def _can_use_admin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    user = update.effective_user
    admin_ids = _get_config(context).effective_admin_ids()
    return is_admin(user.id if user else None, admin_ids)


async def _ensure_authorized(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    config = _get_config(context)
    user = update.effective_user
    if is_user_allowed(user.id if user else None, config.allowed_user_ids):
        return True

    if update.effective_message:
        await update.effective_message.reply_text(
            "⛔ Sizda ushbu botdan foydalanish uchun ruxsat yo'q."
        )
    return False


async def _send_long_reply(update: Update, text: str) -> None:
    if not update.effective_message:
        return
    for chunk in split_message(text):
        await update.effective_message.reply_text(chunk)


async def _download_media(message: Any, media_obj: Any) -> bytes | None:
    """Telegram faylini xavfsiz yuklaydi va hajmini tekshiradi."""
    try:
        tg_file = await media_obj.get_file()
        raw_bytes = bytes(await tg_file.download_as_bytearray())
    except Exception:
        logger.exception("Faylni Telegram'dan yuklab olishda xato")
        await message.reply_text(
            "⚠️ Faylni yuklab olib bo'lmadi. Birozdan so'ng qayta urinib ko'ring."
        )
        return None
    if len(raw_bytes) > MAX_FILE_BYTES:
        await message.reply_text("⚠️ Fayl hajmi juda katta (maksimum 15 MB).")
        return None
    return raw_bytes


async def _send_voice_reply(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> None:
    if not update.effective_message or not update.effective_chat:
        return
    voice_service = _get_voice_service(context)
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.RECORD_VOICE)
    audio = await voice_service.synthesize_speech(text)
    if audio is None:
        return
    if audio.mime_type == "audio/ogg":
        await update.effective_message.reply_voice(voice=audio.data, filename=audio.filename)
    else:
        await update.effective_message.reply_audio(
            audio=audio.data,
            filename=audio.filename,
            title="AI javobi",
        )


async def _process_ai_request(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text: str | None = None,
    media_parts: Sequence[tuple[bytes, str]] = (),
    force_voice_reply: bool = False,
) -> None:
    if not await _ensure_authorized(update, context):
        return
    if not update.effective_chat:
        return

    chat_id = update.effective_chat.id
    service = _get_service(context)
    config = _get_config(context)

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    try:
        result = await service.generate_reply_result(
            chat_id=chat_id,
            text=text,
            media_parts=media_parts,
        )
    except AllAIProvidersFailedError as exc:
        logger.warning("Barcha AI provayderlar xatosi (chat_id=%s): %s", chat_id, exc)
        await _track(update, context, "ai_errors")
        await _send_long_reply(update, f"⚠️ AI xizmatlarida limit yoki xatolik yuz berdi:\n{exc}")
        return
    except Exception:
        logger.exception("Kutilmagan xatolik (chat_id=%s)", chat_id)
        await _track(update, context, "ai_errors")
        await _send_long_reply(
            update,
            "⚠️ Kutilmagan xatolik yuz berdi. Birozdan so'ng qayta urinib ko'ring.",
        )
        return

    await _track(update, context, "ai_requests")
    await _track(update, context, f"provider:{result.provider}")
    if result.switched_from:
        await _track(update, context, "ai_failovers")

    final_text = result.text
    if config.show_ai_source:
        if result.switched_from:
            final_text += f"\n\n⚡ {result.switched_from} limiti tugadi → {result.provider}/{result.model}"
        else:
            final_text += f"\n\n🤖 {result.provider} / {result.model}"

    await _send_long_reply(update, final_text)

    session = await service.get_session(chat_id)
    if force_voice_reply or session.voice_reply:
        try:
            await _send_voice_reply(update, context, result.text)
        except Exception:
            logger.exception("Ovozli javob yuborishda xato (chat_id=%s)", chat_id)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context) or not update.effective_message:
        return
    config = _get_config(context)
    user_name = update.effective_user.first_name if update.effective_user else "do'stim"
    providers_count = len(config.effective_providers())
    await update.effective_message.reply_text(
        f"Assalomu alaykum, {user_name}! 👋\n\n"
        f"Men ko'p AI provayderli yordamchiman (hozir {providers_count} ta AI xizmati ulangan). "
        "Birining bepul limiti tugasa, avtomatik ravishda keyingisiga o'taman.\n\n"
        "Matn yozing, ovozli xabar yuboring yoki pastdagi *AI ga qo'ng'iroq qilish* tugmasini bosing!",
        parse_mode="Markdown",
        reply_markup=_build_main_keyboard(config),
    )


async def call_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context) or not update.effective_message:
        return
    config = _get_config(context)
    if not config.public_url:
        await update.effective_message.reply_text(
            "📞 Jonli qo'ng'iroq Mini App'i server URL (`WEBHOOK_URL` / `RENDER_EXTERNAL_URL`) "
            "orqali ishlaydi. Ungacha menga oddiy ovozli xabar yuborib bemalol gaplasha olasiz — "
            "men ham ovoz bilan javob qaytaraman!"
        )
        return

    keyboard = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "📞 AI ga qo'ng'iroq qilish",
                    web_app=WebAppInfo(url=f"{config.public_url}/call"),
                )
            ]
        ]
    )
    await update.effective_message.reply_text(
        "📞 Jonli ovozli suhbatni boshlash uchun tugmani bosing:",
        reply_markup=keyboard,
    )


async def voice_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    if not update.effective_chat or not update.effective_message:
        return
    service = _get_service(context)
    chat_id = update.effective_chat.id
    session = await service.get_session(chat_id)
    new_state = await service.set_voice_reply(chat_id, not session.voice_reply)
    msg = (
        "🔊 Ovozli javob rejimi *YOQILDI* — endi har bir javobni ham matn, ham ovozda yuboraman."
        if new_state
        else "🔇 Ovozli javob rejimi *O'CHIRILDI* — ovozli javob faqat siz ovozli xabar yuborganingizda keladi."
    )
    await update.effective_message.reply_text(msg, parse_mode="Markdown")


IMAGE_CAPTION_COMMANDS = ("/img", "/image", "/rasm")


def _extract_image_caption(caption: str) -> str | None:
    """Rasm izohidagi /img buyrug'ini ajratadi (buyruq bo'lmasa None)."""
    for command in IMAGE_CAPTION_COMMANDS:
        if caption == command:
            return ""
        if caption.startswith(command + " "):
            return caption[len(command):].strip()
    return None


async def _send_generated_image(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    prompt: str,
    image: GeneratedImage,
) -> None:
    if not update.effective_message:
        return
    config = _get_config(context)
    caption = f"🎨 {prompt[:900]}"
    if config.show_ai_source:
        source = f"🖼 {image.provider}"
        if image.model:
            source += f" / {image.model}"
        caption += f"\n\n{source}"
    try:
        await update.effective_message.reply_photo(photo=image.data, caption=caption[:1024])
    except Exception:
        logger.exception("Rasmni yuborishda xato")
        await update.effective_message.reply_text(
            "⚠️ Rasm yaratildi, lekin uni yuborib bo'lmadi. Qayta urinib ko'ring."
        )


async def _process_image_generation(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    prompt: str,
    size: tuple[int, int],
) -> None:
    if not update.effective_message or not update.effective_chat:
        return
    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO)
    try:
        image = await _get_image_service(context).generate(prompt, size=size)
    except ImageGenerationError as exc:
        logger.warning("Rasm yaratib bo'lmadi (chat_id=%s): %s", chat_id, exc)
        await update.effective_message.reply_text(
            "⚠️ Rasm yaratib bo'lmadi. Birozdan so'ng qayta urinib ko'ring.\n"
            f"Sabab: {exc}"
        )
        return
    except Exception:
        logger.exception("Rasm yaratishda kutilmagan xato (chat_id=%s)", chat_id)
        await update.effective_message.reply_text(
            "⚠️ Kutilmagan xatolik yuz berdi. Birozdan so'ng qayta urinib ko'ring."
        )
        return
    await _track(update, context, "images")
    await _send_generated_image(update, context, prompt, image)


async def _process_image_edit(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    prompt: str,
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
) -> None:
    if not update.effective_message or not update.effective_chat:
        return
    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO)
    try:
        image = await _get_image_service(context).edit(prompt, image_bytes, mime_type)
    except ImageGenerationError as exc:
        logger.warning("Rasmni tahrirlab bo'lmadi (chat_id=%s): %s", chat_id, exc)
        await update.effective_message.reply_text(
            "⚠️ Rasmni tahrirlab bo'lmadi. Birozdan so'ng qayta urinib ko'ring.\n"
            f"Sabab: {exc}"
        )
        return
    except Exception:
        logger.exception("Rasmni tahrirlashda kutilmagan xato (chat_id=%s)", chat_id)
        await update.effective_message.reply_text(
            "⚠️ Kutilmagan xatolik yuz berdi. Birozdan so'ng qayta urinib ko'ring."
        )
        return
    await _track(update, context, "image_edits")
    await _send_generated_image(update, context, prompt, image)


async def image_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    message = update.effective_message
    if not message or not update.effective_chat:
        return

    raw = " ".join(context.args).strip() if context.args else ""
    prompt, size = parse_prompt_and_size(raw)
    if not prompt:
        await message.reply_text(
            "🎨 Rasm yaratish yoki tahrirlash uchun tavsif yozing:\n\n"
            "• `/img quyosh botayotgan tog'lar, akvarel uslubida`\n"
            "• O'lcham: `/img 16:9 kosmosdagi mushuk` yoki `/img 1024x768 mushuk`\n"
            "• Tahrirlash: rasmga javoban `/img akvarel uslubida` yuboring",
            parse_mode="Markdown",
        )
        return

    replied = message.reply_to_message
    if replied and replied.photo:
        raw_bytes = await _download_media(message, replied.photo[-1])
        if raw_bytes is None:
            return
        await _process_image_edit(update, context, prompt, raw_bytes)
        return

    await _process_image_generation(update, context, prompt, size)


def _extract_pdf_caption(caption: str) -> str | None:
    """Izohdagi /pdf buyrug'ini aniqlaydi (bo'lmasa None)."""
    for command in ("/pdf", "/topdf"):
        if caption == command:
            return ""
        if caption.startswith(command + " "):
            return caption[len(command):].strip()
    return None


def _decode_text_document(raw_bytes: bytes) -> str:
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("utf-8", errors="replace")


async def _send_text_as_pdf(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text: str,
    filename: str = "hujjat.pdf",
) -> None:
    message = update.effective_message
    if not message:
        return
    if not text.strip():
        await message.reply_text("⚠️ PDF qilish uchun matn topilmadi.")
        return
    if update.effective_chat:
        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id,
            action=ChatAction.UPLOAD_DOCUMENT,
        )
    try:
        pdf_bytes = await asyncio.to_thread(text_to_pdf, text, filename)
    except Exception:
        logger.exception("PDF yaratishda xato")
        await message.reply_text(
            "⚠️ PDF yaratib bo'lmadi. Birozdan so'ng qayta urinib ko'ring."
        )
        return
    try:
        await message.reply_document(
            document=pdf_bytes,
            filename=filename,
            caption=f"📄 {filename}",
        )
    except Exception:
        logger.exception("PDF faylni yuborishda xato")
        await message.reply_text("⚠️ PDF yaratildi, lekin uni yuborib bo'lmadi.")
        return
    await _track(update, context, "pdfs")


async def pdf_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    message = update.effective_message
    if not message:
        return

    text = " ".join(context.args).strip() if context.args else ""
    if text:
        await _send_text_as_pdf(update, context, text, "matn.pdf")
        return

    replied = message.reply_to_message
    if replied:
        if replied.text:
            await _send_text_as_pdf(update, context, replied.text, "matn.pdf")
            return
        if replied.document:
            doc = replied.document
            if doc.file_size and doc.file_size > MAX_FILE_BYTES:
                await message.reply_text("⚠️ Fayl hajmi juda katta (maksimum 15 MB).")
                return
            file_name = doc.file_name or "fayl.txt"
            ext = Path(file_name).suffix.lower()
            mime_type = (doc.mime_type or "").lower()
            if ext not in TEXT_FILE_EXTENSIONS and not mime_type.startswith("text/"):
                if mime_type == "application/pdf":
                    await message.reply_text("📄 Bu fayl allaqachon PDF.")
                else:
                    await message.reply_text(
                        "⚠️ /pdf faqat matn/kod fayllari uchun ishlaydi."
                    )
                return
            raw_bytes = await _download_media(message, doc)
            if raw_bytes is None:
                return
            await _send_text_as_pdf(
                update,
                context,
                _decode_text_document(raw_bytes),
                f"{Path(file_name).stem}.pdf",
            )
            return

    await message.reply_text(
        "📄 *PDF yaratish*\n\n"
        "• `/pdf print('salom')`\n"
        "• Matn/kod faylini yuborib izohiga `/pdf` yozing\n"
        "• Faylga javoban `/pdf` yuboring",
        parse_mode="Markdown",
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context) or not update.effective_message:
        return
    await update.effective_message.reply_text(_help_text(), parse_mode="Markdown")


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    if not update.effective_chat or not update.effective_message:
        return
    cleared = await _get_service(context).reset_history(update.effective_chat.id)
    await update.effective_message.reply_text(
        f"🧹 Suhbat tarixi tozalandi ({cleared} ta xabar o'chirildi). Yangi mavzudan boshlashingiz mumkin!"
    )


async def providers_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context) or not update.effective_message:
        return
    statuses = _get_service(context).get_provider_statuses()
    await update.effective_message.reply_text(
        _format_providers(statuses),
        parse_mode="Markdown",
    )


async def model_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    if not update.effective_chat or not update.effective_message:
        return

    service = _get_service(context)
    config = _get_config(context)
    chat_id = update.effective_chat.id
    if context.args:
        chosen = context.args[0].strip()
        if not MODEL_NAME_PATTERN.match(chosen):
            await update.effective_message.reply_text("⚠️ Noto'g'ri model nomi formati.")
            return
        await service.set_model(chat_id, chosen)
        await update.effective_message.reply_text(
            f"✅ Faol model/rejim o'zgartirildi: `{chosen}`",
            parse_mode="Markdown",
        )
        return

    session = await service.get_session(chat_id)
    await update.effective_message.reply_text(
        f"🤖 Joriy rejim: `{session.model}`\nQuyidagilardan birini tanlang:",
        parse_mode="Markdown",
        reply_markup=_build_model_keyboard(session.model, config),
    )


async def system_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    if not update.effective_chat or not update.effective_message:
        return

    service = _get_service(context)
    chat_id = update.effective_chat.id
    if not context.args:
        session = await service.get_session(chat_id)
        await update.effective_message.reply_text(
            f"🧠 Joriy tizim ko'rsatmasi:\n\n{session.system_instruction}\n\n"
            "O'zgartirish uchun: `/system Sen Python dasturchisan`\n"
            "Asl holatga qaytarish: `/system default`",
            parse_mode="Markdown",
        )
        return

    instruction = " ".join(context.args)
    updated = await service.set_system_instruction(chat_id, instruction)
    await update.effective_message.reply_text(f"✅ Tizim ko'rsatmasi yangilandi:\n\n{updated}")


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    if not update.effective_chat or not update.effective_message:
        return
    stats = await _get_service(context).get_stats(update.effective_chat.id)
    await update.effective_message.reply_text(_format_stats(stats), parse_mode="Markdown")


async def admin_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context) or not update.effective_message:
        return
    if not _can_use_admin(update, context):
        await update.effective_message.reply_text(
            "⛔ Admin panel faqat adminlar uchun. "
            "`ADMIN_USER_IDS` (yoki `ALLOWED_USER_IDS`) orqali ruxsat beriladi.",
            parse_mode="Markdown",
        )
        return
    snapshot = await _get_usage(context).snapshot()
    await update.effective_message.reply_text(
        _format_admin_panel(snapshot, _get_config(context)),
        parse_mode="Markdown",
        reply_markup=_build_admin_keyboard(),
    )


async def broadcast_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context) or not update.effective_message:
        return
    if not _can_use_admin(update, context):
        await update.effective_message.reply_text("⛔ Bu buyruq faqat adminlar uchun.")
        return

    text = " ".join(context.args).strip() if context.args else ""
    if not text:
        await update.effective_message.reply_text(
            "Foydalanish: `/broadcast <xabar matni>`",
            parse_mode="Markdown",
        )
        return

    chat_ids = await _get_service(context).storage.list_chat_ids()
    if not chat_ids:
        await update.effective_message.reply_text("📭 Hali hech qanday chat saqlanmagan.")
        return

    sent = 0
    failed = 0
    for chat_id in chat_ids:
        try:
            await context.bot.send_message(chat_id=chat_id, text=f"📢 {text}")
            sent += 1
        except Exception:
            failed += 1
            logger.warning("Broadcast xatosi (chat_id=%s)", chat_id)
        await asyncio.sleep(0.05)

    result = f"📢 Xabar yuborildi: {sent}/{len(chat_ids)} ta chatga."
    if failed:
        result += f"\n⚠️ Xato: {failed} ta."
    await update.effective_message.reply_text(result)
    await _track(update, context, "broadcasts")


async def callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    query = update.callback_query
    if not query or not query.data or not update.effective_chat:
        return

    await query.answer()
    chat_id = update.effective_chat.id
    service = _get_service(context)
    config = _get_config(context)
    data = query.data

    if data == "action:reset":
        cleared = await service.reset_history(chat_id)
        await query.message.reply_text(
            f"🧹 Suhbat tarixi tozalandi ({cleared} ta xabar o'chirildi)."
        )
    elif data == "action:help":
        await query.message.reply_text(_help_text(), parse_mode="Markdown")
    elif data == "action:providers":
        statuses = service.get_provider_statuses()
        await query.message.reply_text(_format_providers(statuses), parse_mode="Markdown")
    elif data == "action:voice":
        session = await service.get_session(chat_id)
        new_state = await service.set_voice_reply(chat_id, not session.voice_reply)
        msg = (
            "🔊 Ovozli javob rejimi *YOQILDI*."
            if new_state
            else "🔇 Ovozli javob rejimi *O'CHIRILDI*."
        )
        await query.message.reply_text(msg, parse_mode="Markdown")
    elif data == "action:image":
        await query.message.reply_text(
            "🎨 *Rasm yaratish va tahrirlash*\n\n"
            "• Yaratish: `/img quyosh botayotgan tog'lar`\n"
            "• O'lcham: `/img 16:9 kosmosdagi mushuk` (yoki `9:16`, `1:1`, `4:3`, `3:4`, `1024x768`)\n"
            "• Tahrirlash: rasm yuborib izohiga `/img akvarel uslubida` yozing "
            "yoki rasmga javoban `/img ...` yuboring.",
            parse_mode="Markdown",
        )
    elif data.startswith("admin:"):
        if not _can_use_admin(update, context):
            await query.message.reply_text("⛔ Ruxsat yo'q.")
            return
        if data == "admin:users":
            snapshot = await _get_usage(context).snapshot()
            chat_ids = await service.storage.list_chat_ids()
            text = _format_admin_users(snapshot, len(chat_ids))
        elif data == "admin:providers":
            text = _format_providers(service.get_provider_statuses())
        elif data == "admin:broadcast":
            text = (
                "📢 *Ommaviy xabar yuborish*\n\n"
                "Barcha foydalanuvchilarga xabar yuborish uchun:\n"
                "`/broadcast <xabar matni>`\n\n"
                "Masalan: `/broadcast Botga yangi /pdf funksiyasi qo'shildi!`"
            )
        else:
            snapshot = await _get_usage(context).snapshot()
            text = _format_admin_panel(snapshot, config)
        await query.edit_message_text(
            text,
            parse_mode="Markdown",
            reply_markup=_build_admin_keyboard(),
        )
    elif data == "action:stats":
        stats = await service.get_stats(chat_id)
        await query.message.reply_text(_format_stats(stats), parse_mode="Markdown")
    elif data == "action:models":
        session = await service.get_session(chat_id)
        await query.message.reply_text(
            f"🤖 Joriy rejim: `{session.model}`\nQuyidagilardan birini tanlang:",
            parse_mode="Markdown",
            reply_markup=_build_model_keyboard(session.model, config),
        )
    elif data.startswith("model:"):
        chosen = data.split(":", 1)[1]
        await service.set_model(chat_id, chosen)
        await query.edit_message_text(
            f"✅ Faol rejim tanlandi: `{chosen}`",
            parse_mode="Markdown",
            reply_markup=_build_model_keyboard(chosen, config),
        )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_message or not update.effective_message.text:
        return
    await _track(update, context, "messages")
    await _process_ai_request(update, context, text=update.effective_message.text)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    message = update.effective_message
    if not message or not message.photo:
        return
    await _track(update, context, "photos")

    largest_photo = message.photo[-1]
    if largest_photo.file_size and largest_photo.file_size > MAX_FILE_BYTES:
        await message.reply_text("⚠️ Rasm hajmi juda katta (maksimum 15 MB).")
        return

    caption = (message.caption or "").strip()
    edit_prompt = _extract_image_caption(caption)
    if edit_prompt is not None:
        if not edit_prompt:
            await message.reply_text(
                "🎨 Tahrirlash uchun izohga tavsif yozing, masalan: "
                "`/img akvarel uslubida`",
                parse_mode="Markdown",
            )
            return
        raw_bytes = await _download_media(message, largest_photo)
        if raw_bytes is None:
            return
        await _process_image_edit(update, context, edit_prompt, raw_bytes)
        return

    raw_bytes = await _download_media(message, largest_photo)
    if raw_bytes is None:
        return
    caption = caption or "Ushbu rasmni tahlil qil va tushuntirib ber."
    await _process_ai_request(
        update,
        context,
        text=caption,
        media_parts=[(raw_bytes, "image/jpeg")],
    )


async def handle_voice_or_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    message = update.effective_message
    if not message:
        return

    media_obj = message.voice or message.audio
    if not media_obj:
        return
    await _track(update, context, "voice")
    if media_obj.file_size and media_obj.file_size > MAX_FILE_BYTES:
        await message.reply_text("⚠️ Audio hajmi juda katta (maksimum 15 MB).")
        return

    raw_bytes = await _download_media(message, media_obj)
    if raw_bytes is None:
        return
    mime_type = getattr(media_obj, "mime_type", None) or "audio/ogg"
    filename = getattr(media_obj, "file_name", None) or "voice.ogg"

    voice_service = _get_voice_service(context)
    caption = (message.caption or "").strip()

    try:
        transcript = await voice_service.transcribe_audio(
            raw_bytes,
            mime_type=mime_type,
            filename=filename,
        )
        prompt = f"{caption}\n\n{transcript}".strip() if caption else transcript
        await _process_ai_request(
            update,
            context,
            text=prompt,
            force_voice_reply=True,
        )
    except VoiceServiceError:
        prompt = caption or "Ushbu audio/ovozli xabarni tingla, mazmunini tushun va unga javob ber."
        await _process_ai_request(
            update,
            context,
            text=prompt,
            media_parts=[(raw_bytes, mime_type)],
            force_voice_reply=True,
        )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _ensure_authorized(update, context):
        return
    message = update.effective_message
    if not message or not message.document:
        return

    doc = message.document
    if doc.file_size and doc.file_size > MAX_FILE_BYTES:
        await message.reply_text("⚠️ Fayl hajmi juda katta (maksimum 15 MB).")
        return
    await _track(update, context, "documents")

    file_name = doc.file_name or "fayl"
    ext = Path(file_name).suffix.lower()
    mime_type = (doc.mime_type or "").lower()
    raw_caption = (message.caption or "").strip()
    caption = raw_caption or f"Ushbu `{file_name}` faylini tahlil qil va tushuntirib ber."

    raw_bytes = await _download_media(message, doc)
    if raw_bytes is None:
        return

    if _extract_pdf_caption(raw_caption) is not None:
        if ext in TEXT_FILE_EXTENSIONS or mime_type.startswith("text/"):
            await _send_text_as_pdf(
                update,
                context,
                _decode_text_document(raw_bytes),
                f"{Path(file_name).stem}.pdf",
            )
        elif mime_type == "application/pdf":
            await message.reply_text("📄 Bu fayl allaqachon PDF.")
        else:
            await message.reply_text("⚠️ /pdf faqat matn/kod fayllari uchun ishlaydi.")
        return

    if ext in TEXT_FILE_EXTENSIONS or mime_type.startswith("text/"):
        decoded_text = _decode_text_document(raw_bytes)
        combined_prompt = f"{caption}\n\nFayl nomi: {file_name}\n```\n{decoded_text[:50000]}\n```"
        await _process_ai_request(update, context, text=combined_prompt)
        return

    if mime_type in SUPPORTED_BINARY_MIMES or mime_type.startswith(SUPPORTED_BINARY_MIME_PREFIXES):
        await _process_ai_request(
            update,
            context,
            text=caption,
            media_parts=[(raw_bytes, mime_type)],
        )
        return

    await message.reply_text(
        "⚠️ Hozircha bu turdagi fayl qo'llab-quvvatlanmaydi. "
        "Matn/kod fayllari, PDF, rasm yoki audio yuborishingiz mumkin."
    )


async def _post_init(application: Application) -> None:
    service = application.bot_data.get("ai_service")
    if isinstance(service, GeminiAIService) and isinstance(service.storage, MongoChatStorage):
        await service.storage.ping()
        logger.info("MongoDB ulanishi muvaffaqiyatli tekshirildi.")

    commands = [
        BotCommand("start", "Botni ishga tushirish"),
        BotCommand("call", "AI ga jonli qo'ng'iroq qilish"),
        BotCommand("voice", "Ovozli javob rejimini yoqish/o'chirish"),
        BotCommand("img", "Matn tavsifidan rasm yaratish"),
        BotCommand("pdf", "Matn/kodni PDF ga aylantirish"),
        BotCommand("help", "Buyruqlar va yordam"),
        BotCommand("reset", "Suhbat tarixini tozalash"),
        BotCommand("clear", "Suhbat tarixini tozalash"),
        BotCommand("model", "AI rejim/modelini tanlash"),
        BotCommand("providers", "Ulangan AI provayderlar holati"),
        BotCommand("system", "Bot ko'rsatmasini sozlash"),
        BotCommand("stats", "Chat statistikasini ko'rish"),
        BotCommand("admin", "Admin panel va statistika"),
    ]
    await application.bot.set_my_commands(commands)


async def _post_shutdown(application: Application) -> None:
    service = application.bot_data.get("ai_service")
    if isinstance(service, GeminiAIService):
        await service.close()
    voice_service = application.bot_data.get("voice_service")
    if isinstance(voice_service, VoiceService):
        await voice_service.close()
    image_service = application.bot_data.get("image_service")
    if isinstance(image_service, ImageService):
        await image_service.close()
    usage_tracker = application.bot_data.get("usage_tracker")
    if usage_tracker is not None:
        await usage_tracker.close()


def build_application(config: BotConfig) -> Application:
    """Telegram Bot Application obyektini yig'adi va handlerlarni ulaydi."""
    app = (
        Application.builder()
        .token(config.telegram_token)
        .post_init(_post_init)
        .post_shutdown(_post_shutdown)
        .build()
    )
    app.bot_data["config"] = config
    app.bot_data["ai_service"] = GeminiAIService(config)
    app.bot_data["voice_service"] = VoiceService(config)
    app.bot_data["image_service"] = ImageService(config)
    app.bot_data["usage_tracker"] = create_usage_tracker_from_config(config)

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("call", call_command))
    app.add_handler(CommandHandler("voice", voice_command))
    app.add_handler(CommandHandler(["img", "image", "rasm"], image_command))
    app.add_handler(CommandHandler(["pdf", "topdf"], pdf_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler(["reset", "clear"], reset_command))
    app.add_handler(CommandHandler("model", model_command))
    app.add_handler(CommandHandler("providers", providers_command))
    app.add_handler(CommandHandler("system", system_command))
    app.add_handler(CommandHandler("stats", stats_command))
    app.add_handler(CommandHandler("admin", admin_command))
    app.add_handler(CommandHandler("broadcast", broadcast_command))
    app.add_handler(CallbackQueryHandler(callback_handler))

    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice_or_audio))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    return app


def _derive_webhook_secret(token: str) -> str:
    return hashlib.sha256(f"tg-webhook:{token}".encode("utf-8")).hexdigest()[:32]


async def _handle_voice_call_api(
    app: Application,
    user_id: int,
    payload: dict[str, Any],
) -> dict[str, Any]:
    ai_service: GeminiAIService = app.bot_data["ai_service"]
    voice_service: VoiceService = app.bot_data["voice_service"]

    transcript = str(payload.get("text") or "").strip()
    if not transcript:
        audio_b64 = str(payload.get("audio_base64") or "").strip()
        audio_mime = str(payload.get("audio_mime") or "audio/webm").strip()
        if not audio_b64:
            raise ValueError("Matn yoki audio yuborilishi kerak.")
        audio_bytes = base64.b64decode(audio_b64)
        ext = "mp4" if "mp4" in audio_mime else "webm"
        transcript = await voice_service.transcribe_audio(
            audio_bytes,
            mime_type=audio_mime,
            filename=f"call.{ext}",
        )

    result = await ai_service.generate_reply_result(chat_id=user_id, text=transcript)
    synthesized = await voice_service.synthesize_speech(result.text)

    return {
        "transcript": transcript,
        "reply": result.text,
        "provider": result.provider,
        "model": result.model,
        "switched_from": result.switched_from,
        "audio_base64": base64.b64encode(synthesized.data).decode("ascii") if synthesized else "",
        "audio_mime": synthesized.mime_type if synthesized else "",
    }


async def _run_with_web_server(app: Application, config: BotConfig) -> None:
    assert config.port is not None
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    webhook_secret = _derive_webhook_secret(config.telegram_token) if config.webhook_url else ""

    async def on_webhook_update(payload: dict[str, Any]) -> None:
        update = Update.de_json(payload, app.bot)
        if update is not None:
            await app.update_queue.put(update)

    async def on_voice_call(user_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return await _handle_voice_call_api(app, user_id, payload)

    await app.initialize()
    await app.start()
    # Webhook rejimida PTB post_init ni o'zi chaqirmaydi (faqat run_polling da)
    if app.post_init is not None:
        await app.post_init(app)

    server = None
    try:
        server = await start_http_server(
            port=config.port,
            webhook_callback=on_webhook_update if config.webhook_url else None,
            webhook_secret=webhook_secret,
            voice_call_callback=on_voice_call,
            bot_token=config.telegram_token,
            allowed_user_ids=config.allowed_user_ids,
        )
    except OSError as exc:
        logger.warning(
            "PORT %s band (%s). Agar Render Start Command 'python -m http.server $PORT & python bot.py' "
            "bo'lsa, uni shunchaki 'python bot.py' ga o'zgartiring — shunda /call Mini App ham ishlaydi.",
            config.port,
            exc,
        )

    try:
        if config.webhook_url and server is not None:
            target_url = f"{config.webhook_url}/webhook"
            await app.bot.set_webhook(
                url=target_url,
                secret_token=webhook_secret,
                allowed_updates=Update.ALL_TYPES,
            )
            logger.info("Telegram webhook o'rnatildi: %s", target_url)
        else:
            await app.bot.delete_webhook(drop_pending_updates=False)
            await app.updater.start_polling(allowed_updates=Update.ALL_TYPES)
            logger.info("Telegram polling rejimida ishlamoqda.")

        await stop_event.wait()
    finally:
        if server is not None:
            server.close()
            await server.wait_closed()
        if app.updater and app.updater.running:
            await app.updater.stop()
        await app.stop()
        await app.shutdown()


def main() -> None:
    config = load_config()
    logger.info(
        "Telegram AI Bot ishga tushmoqda (provayderlar=%s)...",
        [p.name for p in config.effective_providers()],
    )
    app = build_application(config)
    if config.port is not None:
        asyncio.run(_run_with_web_server(app, config))
    else:
        app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
