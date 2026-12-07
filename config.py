"""Ilova sozlamalarini va ko'p AI provayder konfiguratsiyasini yuklash moduli."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

DEFAULT_MODEL = "auto"
DEFAULT_SYSTEM_INSTRUCTION = (
    "Sen foydali, aniq va do'stona AI yordamchisan. "
    "Foydalanuvchi qaysi tilda murojaat qilsa, o'sha tilda javob ber."
)
DEFAULT_MONGODB_DB_NAME = "telegram_ai_bot"
DEFAULT_PROVIDER_ORDER = (
    "gemini",
    "groq",
    "openrouter",
    "cerebras",
    "mistral",
    "deepseek",
    "openai",
)
AVAILABLE_MODELS = (
    "auto",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemma-4-31b-it",
    "groq:openai/gpt-oss-120b",
    "groq:qwen/qwen3.8-27b",
    "openrouter:openrouter/free",
)
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB


@dataclass(frozen=True)
class ProviderSpec:
    """Bitta AI provayderning default endpoint va modellari."""

    name: str
    kind: str  # "gemini" | "openai"
    base_url: str
    default_models: tuple[str, ...]
    env_singular: str
    env_plural: str
    env_models: str
    env_base_url: str = ""


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        name="gemini",
        kind="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/models",
        default_models=("gemini-flash-lite-latest", "gemini-flash-latest", "gemma-4-31b-it"),
        env_singular="GEMINI_API_KEY",
        env_plural="GEMINI_API_KEYS",
        env_models="GEMINI_MODELS",
    ),
    "groq": ProviderSpec(
        name="groq",
        kind="openai",
        base_url="https://api.groq.com/openai/v1/chat/completions",
        default_models=("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"),
        env_singular="GROQ_API_KEY",
        env_plural="GROQ_API_KEYS",
        env_models="GROQ_MODELS",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        kind="openai",
        base_url="https://openrouter.ai/api/v1/chat/completions",
        default_models=(
            "openrouter/free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "qwen/qwen-2.5-72b-instruct:free",
        ),
        env_singular="OPENROUTER_API_KEY",
        env_plural="OPENROUTER_API_KEYS",
        env_models="OPENROUTER_MODELS",
    ),
    "cerebras": ProviderSpec(
        name="cerebras",
        kind="openai",
        base_url="https://api.cerebras.ai/v1/chat/completions",
        default_models=("llama-3.3-70b", "llama3.1-8b"),
        env_singular="CEREBRAS_API_KEY",
        env_plural="CEREBRAS_API_KEYS",
        env_models="CEREBRAS_MODELS",
    ),
    "mistral": ProviderSpec(
        name="mistral",
        kind="openai",
        base_url="https://api.mistral.ai/v1/chat/completions",
        default_models=("mistral-small-latest", "open-mistral-nemo"),
        env_singular="MISTRAL_API_KEY",
        env_plural="MISTRAL_API_KEYS",
        env_models="MISTRAL_MODELS",
    ),
    "deepseek": ProviderSpec(
        name="deepseek",
        kind="openai",
        base_url="https://api.deepseek.com/v1/chat/completions",
        default_models=("deepseek-chat",),
        env_singular="DEEPSEEK_API_KEY",
        env_plural="DEEPSEEK_API_KEYS",
        env_models="DEEPSEEK_MODELS",
    ),
    "openai": ProviderSpec(
        name="openai",
        kind="openai",
        base_url="https://api.openai.com/v1/chat/completions",
        default_models=("gpt-4o-mini",),
        env_singular="OPENAI_API_KEY",
        env_plural="OPENAI_API_KEYS",
        env_models="OPENAI_MODELS",
        env_base_url="OPENAI_BASE_URL",
    ),
}


@dataclass(frozen=True)
class AIProviderConfig:
    """Sozlangan bitta AI provayderning kalitlari va modellari."""

    name: str
    kind: str
    base_url: str
    api_keys: tuple[str, ...]
    models: tuple[str, ...]


@dataclass(frozen=True)
class BotConfig:
    """Telegram AI bot konfiguratsiyasi."""

    telegram_token: str
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_MODEL
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION
    max_history_messages: int = 20
    allowed_user_ids: frozenset[int] = field(default_factory=frozenset)
    admin_user_ids: frozenset[int] = field(default_factory=frozenset)
    mongodb_uri: str = ""
    mongodb_db_name: str = DEFAULT_MONGODB_DB_NAME
    port: int | None = None
    webhook_url: str = ""
    public_url: str = ""
    providers: tuple[AIProviderConfig, ...] = ()
    show_ai_source: bool = True

    def effective_admin_ids(self) -> frozenset[int]:
        """Adminlar: ADMIN_USER_IDS berilmasa, ruxsat berilgan foydalanuvchilar hisoblanadi."""
        return self.admin_user_ids or self.allowed_user_ids

    def effective_providers(self) -> tuple[AIProviderConfig, ...]:
        """Agar providers bo'sh bo'lsa, gemini_api_key asosida provayder qaytaradi."""
        if self.providers:
            return self.providers
        if self.gemini_api_key:
            spec = PROVIDER_SPECS["gemini"]
            models = (
                (self.gemini_model,)
                if self.gemini_model and self.gemini_model != "auto" and ":" not in self.gemini_model
                else spec.default_models
            )
            return (
                AIProviderConfig(
                    name=spec.name,
                    kind=spec.kind,
                    base_url=spec.base_url,
                    api_keys=(self.gemini_api_key,),
                    models=models,
                ),
            )
        return ()

    def get_provider(self, name: str) -> AIProviderConfig | None:
        """Nom bo'yicha provayder konfiguratsiyasini qaytaradi."""
        for prov in self.effective_providers():
            if prov.name == name:
                return prov
        return None


def _parse_csv(raw: str) -> tuple[str, ...]:
    items: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return tuple(items)


def _parse_allowed_users(raw: str) -> frozenset[int]:
    """Vergul bilan ajratilgan user ID lar ro'yxatini int to'plamiga o'giradi."""
    ids: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        try:
            ids.add(int(cleaned))
        except ValueError as exc:
            raise ValueError(
                f"ALLOWED_USER_IDS noto'g'ri formatda: {cleaned!r} butun son bo'lishi kerak."
            ) from exc
    return frozenset(ids)


def _parse_optional_port(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        port = int(cleaned)
    except ValueError as exc:
        raise ValueError(f"PORT noto'g'ri formatda: {cleaned!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"PORT 1..65535 oralig'ida bo'lishi kerak: {port}")
    return port


def _parse_bool(raw: str, default: bool = True) -> bool:
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    return cleaned in {"1", "true", "yes", "ha", "on"}


def _load_providers_from_env() -> tuple[AIProviderConfig, ...]:
    raw_order = _parse_csv(os.getenv("AI_PROVIDER_ORDER", ""))
    order: list[str] = []
    for name in [*raw_order, *DEFAULT_PROVIDER_ORDER]:
        lowered = name.lower()
        if lowered in PROVIDER_SPECS and lowered not in order:
            order.append(lowered)

    configured: list[AIProviderConfig] = []
    for name in order:
        spec = PROVIDER_SPECS[name]
        keys_raw = ",".join(
            part
            for part in (
                os.getenv(spec.env_plural, ""),
                os.getenv(spec.env_singular, ""),
            )
            if part
        )
        api_keys = _parse_csv(keys_raw)
        if not api_keys:
            continue

        custom_models = _parse_csv(os.getenv(spec.env_models, ""))
        if name == "gemini" and not custom_models:
            legacy_model = os.getenv("GEMINI_MODEL", "").strip()
            if legacy_model and legacy_model != "auto":
                custom_models = tuple(dict.fromkeys([legacy_model, *spec.default_models]))
        models = custom_models or spec.default_models

        base_url = spec.base_url
        if spec.env_base_url:
            env_url = os.getenv(spec.env_base_url, "").strip()
            if env_url:
                base_url = env_url.rstrip("/")

        configured.append(
            AIProviderConfig(
                name=spec.name,
                kind=spec.kind,
                base_url=base_url,
                api_keys=api_keys,
                models=models,
            )
        )

    return tuple(configured)


def load_config(env_path: str | None = None) -> BotConfig:
    """Muhit o'zgaruvchilaridan konfiguratsiyani o'qiydi va tekshiradi."""
    load_dotenv(dotenv_path=env_path)

    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not telegram_token:
        raise ValueError("TELEGRAM_BOT_TOKEN o'rnatilmagan (.env faylini tekshiring).")

    providers = _load_providers_from_env()
    if not providers:
        raise ValueError(
            "Kamida bitta AI provayder kaliti o'rnatilishi kerak "
            "(GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, CEREBRAS_API_KEY, "
            "MISTRAL_API_KEY, DEEPSEEK_API_KEY yoki OPENAI_API_KEY)."
        )

    gemini_api_key = ""
    for provider in providers:
        if provider.name == "gemini" and provider.api_keys:
            gemini_api_key = provider.api_keys[0]
            break

    raw_max_history = os.getenv("MAX_HISTORY_MESSAGES", "20").strip()
    try:
        max_history = max(2, int(raw_max_history))
    except ValueError as exc:
        raise ValueError("MAX_HISTORY_MESSAGES butun son bo'lishi kerak.") from exc

    default_model = (
        os.getenv("DEFAULT_AI_MODEL", "").strip()
        or os.getenv("GEMINI_MODEL", "auto").strip()
        or "auto"
    )
    system_instruction = (
        os.getenv("SYSTEM_INSTRUCTION", DEFAULT_SYSTEM_INSTRUCTION).strip()
        or DEFAULT_SYSTEM_INSTRUCTION
    )
    allowed_user_ids = _parse_allowed_users(os.getenv("ALLOWED_USER_IDS", ""))
    admin_user_ids = _parse_allowed_users(os.getenv("ADMIN_USER_IDS", ""))
    mongodb_uri = os.getenv("MONGODB_URI", "").strip()
    mongodb_db_name = (
        os.getenv("MONGODB_DB_NAME", DEFAULT_MONGODB_DB_NAME).strip()
        or DEFAULT_MONGODB_DB_NAME
    )
    port = _parse_optional_port(os.getenv("PORT", ""))
    webhook_url = os.getenv("WEBHOOK_URL", "").strip().rstrip("/")
    render_external_url = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    public_url = webhook_url or render_external_url
    show_ai_source = _parse_bool(os.getenv("SHOW_AI_SOURCE", "true"), default=True)

    return BotConfig(
        telegram_token=telegram_token,
        gemini_api_key=gemini_api_key,
        gemini_model=default_model,
        system_instruction=system_instruction,
        max_history_messages=max_history,
        allowed_user_ids=allowed_user_ids,
        admin_user_ids=admin_user_ids,
        mongodb_uri=mongodb_uri,
        mongodb_db_name=mongodb_db_name,
        port=port,
        webhook_url=webhook_url,
        public_url=public_url,
        providers=providers,
        show_ai_source=show_ai_source,
    )
