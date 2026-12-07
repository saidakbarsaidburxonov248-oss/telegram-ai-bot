"""Ovozli suhbat (Speech-to-Text va Text-to-Speech) xizmati."""

from __future__ import annotations

import base64
import io
import logging
import re
import wave
from dataclasses import dataclass

import httpx

from config import BotConfig

logger = logging.getLogger(__name__)

GROQ_STT_MODELS = ("whisper-large-v3-turbo", "whisper-large-v3")
GEMINI_TTS_MODELS = ("gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts")


class VoiceServiceError(RuntimeError):
    """Ovozni matnga aylantirishda barcha provayderlar xato berganda."""


@dataclass(frozen=True)
class SynthesizedAudio:
    """Sintez qilingan ovozli javob."""

    data: bytes
    mime_type: str
    filename: str


def pcm_to_wav(
    pcm_bytes: bytes,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Xom L16 PCM baytlarini WAV konteyneriga o'raydi."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def clean_text_for_speech(text: str, max_chars: int = 1400) -> str:
    """Markdown va AI manbasi qatorini olib tashlab, o'qishga qulay matn qaytaradi."""
    lines = [
        line
        for line in text.splitlines()
        if not line.strip().startswith(("🤖 ", "⚡ "))
    ]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"```[\s\S]*?```", " kod bo'lagi ", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[*_~#>]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def _parse_pcm_rate(mime_type: str) -> int:
    match = re.search(r"rate=(\d+)", mime_type)
    if match:
        return int(match.group(1))
    return 24000


def _guess_gtts_lang(text: str) -> str:
    if re.search(r"[\u0400-\u04FF]", text):
        return "ru"
    if re.search(r"\b(the|and|is|are|you|hello|what|how)\b", text.lower()):
        return "en"
    return "tr"


class VoiceService:
    """Ko'p provayderli STT (ovoz -> matn) va TTS (matn -> ovoz) xizmati."""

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
            self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(35.0, connect=10.0))
        return self._http_client

    async def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/ogg",
        filename: str = "voice.ogg",
    ) -> str:
        """Audioni matnga aylantiradi (Groq Whisper -> OpenAI Whisper -> Gemini)."""
        client = self._get_client()
        errors: list[str] = []

        # 1. Groq Whisper (juda tez va bepul)
        groq_prov = self._config.get_provider("groq")
        if groq_prov:
            for key in groq_prov.api_keys:
                for model in GROQ_STT_MODELS:
                    try:
                        resp = await client.post(
                            "https://api.groq.com/openai/v1/audio/transcriptions",
                            headers={"Authorization": f"Bearer {key}"},
                            data={"model": model, "response_format": "json"},
                            files={"file": (filename, audio_bytes, mime_type)},
                        )
                        if resp.status_code < 400:
                            text = (resp.json().get("text") or "").strip()
                            if text:
                                return text
                        errors.append(f"groq/{model}: {resp.status_code}")
                    except Exception as exc:
                        errors.append(f"groq/{model}: {exc}")

        # 2. OpenAI Whisper
        openai_prov = self._config.get_provider("openai")
        if openai_prov:
            stt_url = "https://api.openai.com/v1/audio/transcriptions"
            for key in openai_prov.api_keys:
                try:
                    resp = await client.post(
                        stt_url,
                        headers={"Authorization": f"Bearer {key}"},
                        data={"model": "whisper-1"},
                        files={"file": (filename, audio_bytes, mime_type)},
                    )
                    if resp.status_code < 400:
                        text = (resp.json().get("text") or "").strip()
                        if text:
                            return text
                    errors.append(f"openai/whisper-1: {resp.status_code}")
                except Exception as exc:
                    errors.append(f"openai/whisper-1: {exc}")

        # 3. Gemini Audio STT
        gemini_prov = self._config.get_provider("gemini")
        if gemini_prov:
            b64 = base64.b64encode(audio_bytes).decode("ascii")
            for key in gemini_prov.api_keys:
                for model in gemini_prov.models:
                    try:
                        resp = await client.post(
                            f"{gemini_prov.base_url}/{model}:generateContent",
                            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                            json={
                                "contents": [
                                    {
                                        "role": "user",
                                        "parts": [
                                            {"inlineData": {"mimeType": mime_type, "data": b64}},
                                            {
                                                "text": (
                                                    "Transcribe the exact words spoken in this audio. "
                                                    "Return only the transcript text without extra commentary."
                                                )
                                            },
                                        ],
                                    }
                                ]
                            },
                        )
                        if resp.status_code < 400:
                            cands = resp.json().get("candidates") or []
                            if cands:
                                parts = (cands[0].get("content") or {}).get("parts") or []
                                text = " ".join(
                                    p["text"] for p in parts if isinstance(p, dict) and p.get("text")
                                ).strip()
                                if text:
                                    return text
                        errors.append(f"gemini/{model}: {resp.status_code}")
                    except Exception as exc:
                        errors.append(f"gemini/{model}: {exc}")

        raise VoiceServiceError(f"Ovozni tanib bo'lmadi: {'; '.join(errors[:4])}")

    async def synthesize_speech(self, text: str) -> SynthesizedAudio | None:
        """Matnni ovozga aylantiradi (Gemini TTS -> OpenAI TTS -> GTTS zaxira)."""
        spoken_text = clean_text_for_speech(text)
        if not spoken_text:
            return None

        client = self._get_client()

        # 1. Gemini Native TTS (o'zbek va boshqa tillarda tabiiy ovoz)
        gemini_prov = self._config.get_provider("gemini")
        if gemini_prov:
            for key in gemini_prov.api_keys:
                for model in GEMINI_TTS_MODELS:
                    try:
                        resp = await client.post(
                            f"{gemini_prov.base_url}/{model}:generateContent",
                            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                            json={
                                "contents": [
                                    {
                                        "parts": [
                                            {
                                                "text": (
                                                    "Read aloud in a friendly, natural voice:\n"
                                                    f"{spoken_text}"
                                                )
                                            }
                                        ]
                                    }
                                ],
                                "generationConfig": {
                                    "responseModalities": ["AUDIO"],
                                    "speechConfig": {
                                        "voiceConfig": {
                                            "prebuiltVoiceConfig": {"voiceName": "Kore"}
                                        }
                                    },
                                },
                            },
                        )
                        if resp.status_code < 400:
                            cands = resp.json().get("candidates") or []
                            if cands:
                                parts = (cands[0].get("content") or {}).get("parts") or []
                                for part in parts:
                                    inline = part.get("inlineData") if isinstance(part, dict) else None
                                    if inline and inline.get("data"):
                                        raw_audio = base64.b64decode(inline["data"])
                                        mime = str(inline.get("mimeType") or "audio/L16;rate=24000")
                                        if "pcm" in mime.lower() or "l16" in mime.lower():
                                            wav_bytes = pcm_to_wav(
                                                raw_audio,
                                                sample_rate=_parse_pcm_rate(mime),
                                            )
                                            return SynthesizedAudio(
                                                data=wav_bytes,
                                                mime_type="audio/wav",
                                                filename="reply.wav",
                                            )
                                        return SynthesizedAudio(
                                            data=raw_audio,
                                            mime_type=mime,
                                            filename="reply.audio",
                                        )
                    except Exception as exc:
                        logger.warning("Gemini TTS xatosi (%s): %s", model, exc)

        # 2. OpenAI TTS
        openai_prov = self._config.get_provider("openai")
        if openai_prov:
            for key in openai_prov.api_keys:
                try:
                    resp = await client.post(
                        "https://api.openai.com/v1/audio/speech",
                        headers={
                            "Authorization": f"Bearer {key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": "gpt-4o-mini-tts",
                            "input": spoken_text,
                            "voice": "nova",
                            "response_format": "opus",
                        },
                    )
                    if resp.status_code < 400 and resp.content:
                        return SynthesizedAudio(
                            data=resp.content,
                            mime_type="audio/ogg",
                            filename="reply.ogg",
                        )
                except Exception as exc:
                    logger.warning("OpenAI TTS xatosi: %s", exc)

        # 3. Google Translate TTS (qisqa matnlar uchun yengil zaxira)
        try:
            lang = _guess_gtts_lang(spoken_text)
            snippet = spoken_text[:190]
            resp = await client.get(
                "https://translate.google.com/translate_tts",
                params={"ie": "UTF-8", "client": "tw-ob", "tl": lang, "q": snippet},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if resp.status_code < 400 and resp.content:
                return SynthesizedAudio(
                    data=resp.content,
                    mime_type="audio/mpeg",
                    filename="reply.mp3",
                )
        except Exception as exc:
            logger.warning("GTTS zaxira xatosi: %s", exc)

        return None
