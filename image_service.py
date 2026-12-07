"""Matn tavsifidan rasm yaratish va mavjud rasmni tahrirlash xizmati."""

from __future__ import annotations

import base64
import logging
import random
import re
import urllib.parse
from dataclasses import dataclass

import httpx

from config import BotConfig

logger = logging.getLogger(__name__)

POLLINATIONS_BASE_URL = "https://image.pollinations.ai/prompt"
GEMINI_IMAGE_MODELS = ("gemini-2.5-flash-image", "gemini-2.0-flash-preview-image-generation")
OPENAI_IMAGE_MODELS = ("gpt-image-1", "dall-e-3")
MAX_PROMPT_LENGTH = 1000
DEFAULT_IMAGE_SIZE = (1024, 1024)
MIN_IMAGE_DIMENSION = 256
MAX_IMAGE_DIMENSION = 1536

SIZE_PRESETS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "4:3": (1024, 768),
    "3:4": (768, 1024),
}
SIZE_PREFIX_PATTERN = re.compile(r"^(\d{2,4})[xX×](\d{2,4})$")
GEMINI_ASPECT_RATIOS: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 3),
    (3, 2),
    (3, 4),
    (4, 3),
    (4, 5),
    (5, 4),
    (9, 16),
    (16, 9),
    (21, 9),
)


class ImageGenerationError(RuntimeError):
    """Barcha rasm provayderlari xato berganda chiqariladigan xato."""


@dataclass(frozen=True)
class GeneratedImage:
    """Yaratilgan rasm va uni qaysi provayder bergani haqida ma'lumot."""

    data: bytes
    mime_type: str
    provider: str
    model: str = ""


def sniff_image_mime(data: bytes) -> str:
    """Rasm baytlarining boshidan formatini aniqlaydi."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _clamp_dimension(value: int) -> int:
    return max(MIN_IMAGE_DIMENSION, min(MAX_IMAGE_DIMENSION, value))


def parse_prompt_and_size(raw: str) -> tuple[str, tuple[int, int]]:
    """Tavsif boshidagi ixtiyoriy o'lchamni ajratadi.

    Misollar: ``16:9 kosmos`` -> ``("kosmos", (1024, 576))``;
    ``1024x768 mushuk`` -> ``("mushuk", (1024, 768))``.
    """
    text = raw.strip()
    if not text:
        return "", DEFAULT_IMAGE_SIZE

    first, _, rest = text.partition(" ")
    token = first.strip().lower()
    if token in SIZE_PRESETS:
        return rest.strip(), SIZE_PRESETS[token]

    match = SIZE_PREFIX_PATTERN.match(token)
    if match:
        width = _clamp_dimension(int(match.group(1)))
        height = _clamp_dimension(int(match.group(2)))
        return rest.strip(), (width, height)

    return text, DEFAULT_IMAGE_SIZE


def _closest_aspect_ratio(width: int, height: int) -> str:
    target = width / height
    best = min(GEMINI_ASPECT_RATIOS, key=lambda pair: abs((pair[0] / pair[1]) - target))
    return f"{best[0]}:{best[1]}"


def _openai_size(width: int, height: int) -> str:
    if width == height:
        return "1024x1024"
    return "1536x1024" if width > height else "1024x1536"


class ImageService:
    """Pollinations, Gemini va OpenAI orqali rasm yaratadi va tahrirlaydi."""

    def __init__(
        self,
        config: BotConfig,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._http_client = http_client
        self._owns_client = http_client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(90.0, connect=10.0),
                follow_redirects=True,
            )
        return self._http_client

    async def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    async def generate(
        self,
        prompt: str,
        size: tuple[int, int] | None = None,
    ) -> GeneratedImage:
        """Tavsif asosida yangi rasm yaratadi."""
        cleaned = prompt.strip()[:MAX_PROMPT_LENGTH]
        if not cleaned:
            raise ImageGenerationError("Rasm uchun tavsif bo'sh bo'lishi mumkin emas.")

        width, height = size or DEFAULT_IMAGE_SIZE
        width, height = _clamp_dimension(width), _clamp_dimension(height)

        attempts = [lambda: self._generate_pollinations(cleaned, width, height)]
        if self._config.get_provider("gemini"):
            attempts.append(lambda: self._generate_gemini(cleaned, width, height))
        if self._config.get_provider("openai"):
            attempts.append(lambda: self._generate_openai(cleaned, width, height))

        return await self._run_attempts(attempts)

    async def edit(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> GeneratedImage:
        """Yuborilgan rasmni tavsif bo'yicha tahrirlaydi (Gemini image modeli orqali)."""
        cleaned = prompt.strip()[:MAX_PROMPT_LENGTH]
        if not cleaned:
            raise ImageGenerationError("Tahrirlash uchun tavsif bo'sh bo'lishi mumkin emas.")
        if not image_bytes:
            raise ImageGenerationError("Tahrirlash uchun rasm bo'sh.")
        if not self._config.get_provider("gemini"):
            raise ImageGenerationError(
                "Rasmni tahrirlash uchun Gemini API kaliti kerak."
            )

        parts = [
            {
                "inlineData": {
                    "mimeType": mime_type,
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                }
            },
            {"text": f"Ushbu rasmni quyidagicha o'zgartir: {cleaned}"},
        ]
        return await self._gemini_image_request(parts, aspect_ratio=None)

    async def _run_attempts(self, attempts: list) -> GeneratedImage:
        errors: list[str] = []
        for attempt in attempts:
            try:
                return await attempt()
            except Exception as exc:
                logger.warning("Rasm provayderi xatosi: %s", exc)
                errors.append(str(exc))
        raise ImageGenerationError(" | ".join(errors)[:400] or "Noma'lum xato")

    async def _generate_pollinations(
        self,
        prompt: str,
        width: int,
        height: int,
    ) -> GeneratedImage:
        client = self._get_client()
        encoded = urllib.parse.quote(prompt, safe="")
        seed = random.randint(1, 1_000_000)
        url = (
            f"{POLLINATIONS_BASE_URL}/{encoded}"
            f"?width={width}&height={height}&nologo=true&seed={seed}"
        )
        response = await client.get(url)
        if response.status_code >= 400:
            raise RuntimeError(f"pollinations HTTP {response.status_code}")
        data = response.content
        content_type = response.headers.get("content-type", "")
        if not data or not content_type.startswith("image/"):
            raise RuntimeError("pollinations rasm qaytarmadi")
        return GeneratedImage(
            data=data,
            mime_type=sniff_image_mime(data),
            provider="pollinations",
            model="flux",
        )

    async def _generate_gemini(
        self,
        prompt: str,
        width: int,
        height: int,
    ) -> GeneratedImage:
        parts = [{"text": prompt}]
        return await self._gemini_image_request(
            parts,
            aspect_ratio=_closest_aspect_ratio(width, height),
        )

    async def _gemini_image_request(
        self,
        parts: list[dict],
        aspect_ratio: str | None,
    ) -> GeneratedImage:
        provider = self._config.get_provider("gemini")
        if provider is None:
            raise RuntimeError("gemini sozlanmagan")
        client = self._get_client()
        errors: list[str] = []

        for key in provider.api_keys:
            for model in GEMINI_IMAGE_MODELS:
                url = f"{provider.base_url}/{model}:generateContent"
                generation_config: dict[str, object] = {
                    "responseModalities": ["TEXT", "IMAGE"]
                }
                if aspect_ratio:
                    generation_config["imageConfig"] = {"aspectRatio": aspect_ratio}
                payload = {
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": generation_config,
                }
                headers = {
                    "x-goog-api-key": key,
                    "Content-Type": "application/json",
                }
                response = await client.post(url, json=payload, headers=headers)
                if response.status_code == 400 and aspect_ratio:
                    # Eski modellar imageConfig ni qo'llab-quvvatlamasligi mumkin
                    generation_config.pop("imageConfig", None)
                    response = await client.post(url, json=payload, headers=headers)
                if response.status_code >= 400:
                    errors.append(f"gemini {model}: HTTP {response.status_code}")
                    continue
                try:
                    body = response.json()
                except ValueError:
                    errors.append(f"gemini {model}: noto'g'ri JSON")
                    continue

                candidates = body.get("candidates") or []
                content = (candidates[0].get("content") if candidates else {}) or {}
                for part in content.get("parts") or []:
                    inline = part.get("inlineData") if isinstance(part, dict) else None
                    if not isinstance(inline, dict):
                        continue
                    mime_type = str(inline.get("mimeType") or "")
                    encoded = str(inline.get("data") or "")
                    if mime_type.startswith("image/") and encoded:
                        return GeneratedImage(
                            data=base64.b64decode(encoded),
                            mime_type=mime_type,
                            provider="gemini",
                            model=model,
                        )
                errors.append(f"gemini {model}: rasm qaytarmadi")

        raise RuntimeError("; ".join(errors)[:300] or "gemini xatosi")

    async def _generate_openai(
        self,
        prompt: str,
        width: int,
        height: int,
    ) -> GeneratedImage:
        provider = self._config.get_provider("openai")
        if provider is None:
            raise RuntimeError("openai sozlanmagan")
        base = provider.base_url.rstrip("/")
        if not base.endswith("/chat/completions"):
            raise RuntimeError("openai images endpointini aniqlab bo'lmadi")
        url = base[: -len("/chat/completions")] + "/images/generations"
        client = self._get_client()
        errors: list[str] = []

        for key in provider.api_keys:
            for model in OPENAI_IMAGE_MODELS:
                payload = {
                    "model": model,
                    "prompt": prompt,
                    "n": 1,
                    "size": _openai_size(width, height),
                }
                response = await client.post(
                    url,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                )
                if response.status_code >= 400:
                    errors.append(f"openai {model}: HTTP {response.status_code}")
                    continue
                try:
                    items = response.json().get("data") or []
                except ValueError:
                    errors.append(f"openai {model}: noto'g'ri JSON")
                    continue
                if not items:
                    errors.append(f"openai {model}: rasm qaytarmadi")
                    continue

                item = items[0]
                if item.get("b64_json"):
                    data = base64.b64decode(item["b64_json"])
                    return GeneratedImage(
                        data=data,
                        mime_type=sniff_image_mime(data),
                        provider="openai",
                        model=model,
                    )
                if item.get("url"):
                    img_response = await client.get(item["url"])
                    if img_response.status_code < 400 and img_response.content:
                        return GeneratedImage(
                            data=img_response.content,
                            mime_type=sniff_image_mime(img_response.content),
                            provider="openai",
                            model=model,
                        )
                errors.append(f"openai {model}: bo'sh javob")

        raise RuntimeError("; ".join(errors)[:300] or "openai xatosi")
