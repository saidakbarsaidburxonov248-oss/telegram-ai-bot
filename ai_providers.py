"""Ko'p AI provayderlararo avtomatik zaxira (failover) va kalit rotatsiyasi moduli."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from config import AIProviderConfig

logger = logging.getLogger(__name__)

FAILOVER_STATUS_CODES = frozenset({401, 402, 403, 404, 408, 429, 500, 502, 503, 504, 529})
FAILOVER_KEYWORDS = (
    "quota",
    "rate limit",
    "rate_limit",
    "too many requests",
    "limit",
    "exceeded",
    "insufficient",
    "credit",
    "billing",
    "overloaded",
    "capacity",
    "temporarily unavailable",
)


class AllAIProvidersFailedError(RuntimeError):
    """Barcha sozlangan AI provayderlar javob bera olmaganda chiqariladigan xato."""


@dataclass(frozen=True)
class AIResult:
    """AI javobi va qaysi provayder/model javob bergani haqida ma'lumot."""

    text: str
    provider: str
    model: str
    switched_from: str | None = None


@dataclass(frozen=True)
class _Candidate:
    provider: str
    kind: str
    base_url: str
    api_key: str
    key_index: int
    model: str


class _FailoverTrigger(RuntimeError):
    """Keyingi kalit yoki provayderga o'tish kerakligini bildiruvchi ichki xato."""

    def __init__(self, message: str, cooldown_seconds: float, disable_key: bool = False) -> None:
        super().__init__(message)
        self.cooldown_seconds = cooldown_seconds
        self.disable_key = disable_key


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        block_reason = (payload.get("promptFeedback") or {}).get("blockReason")
        if block_reason:
            raise _FailoverTrigger(
                f"Gemini xavfsizlik filtri: {block_reason}",
                cooldown_seconds=5.0,
            )
        return ""

    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    texts = [
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]
    return "\n".join(texts).strip()


def _extract_openai_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        return "\n".join(texts).strip()
    return ""


def _convert_contents_to_openai_messages(
    system_instruction: str,
    contents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_instruction.strip():
        messages.append({"role": "system", "content": system_instruction.strip()})

    for item in contents:
        role = "assistant" if item.get("role") == "model" else "user"
        parts = item.get("parts") or []
        content_blocks: list[dict[str, Any]] = []
        text_only: list[str] = []
        has_image = False

        for part in parts:
            if not isinstance(part, dict):
                continue
            if isinstance(part.get("text"), str):
                text_only.append(part["text"])
                content_blocks.append({"type": "text", "text": part["text"]})
            elif "inlineData" in part:
                inline = part["inlineData"] or {}
                mime = str(inline.get("mimeType") or "application/octet-stream")
                data = str(inline.get("data") or "")
                if mime.startswith("image/") and data and role == "user":
                    has_image = True
                    content_blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{data}"},
                        }
                    )
                else:
                    note = f"[Yuborilgan media: {mime}]"
                    text_only.append(note)
                    content_blocks.append({"type": "text", "text": note})

        if has_image:
            messages.append({"role": role, "content": content_blocks})
        else:
            joined = "\n".join(t for t in text_only if t).strip()
            if joined:
                messages.append({"role": role, "content": joined})

    return messages


def _parse_error_detail(response: httpx.Response) -> str:
    detail = response.text
    try:
        err_json = response.json()
        err = err_json.get("error")
        if isinstance(err, dict):
            detail = str(err.get("message") or detail)
        elif isinstance(err, str):
            detail = err
        elif isinstance(err_json.get("message"), str):
            detail = err_json["message"]
    except ValueError:
        pass
    return detail[:400]


def _classify_http_failure(
    response: httpx.Response,
    has_media: bool,
) -> tuple[bool, float, bool, str]:
    """(should_failover, cooldown_seconds, disable_key, detail) qaytaradi."""
    status = response.status_code
    detail = _parse_error_detail(response)
    lowered = detail.lower()

    retry_after_raw = response.headers.get("retry-after", "").strip()
    retry_after = 0.0
    if retry_after_raw.isdigit():
        retry_after = min(600.0, float(retry_after_raw))

    if status in (401, 403):
        return True, 3600.0, True, f"{status}: {detail}"
    if status == 402 or any(k in lowered for k in ("insufficient", "credit", "billing")):
        return True, 1800.0, True, f"{status}: {detail}"
    if status == 429:
        cooldown = retry_after or (300.0 if "quota" in lowered or "daily" in lowered else 60.0)
        return True, cooldown, False, f"429: {detail}"
    if status == 404:
        return True, 3600.0, False, f"404: {detail}"
    if status == 400 and has_media and any(
        k in lowered for k in ("image", "vision", "multimodal", "unsupported", "content")
    ):
        return True, 15.0, False, f"400 (media mos emas): {detail}"
    if status in FAILOVER_STATUS_CODES or any(k in lowered for k in FAILOVER_KEYWORDS):
        return True, retry_after or 45.0, False, f"{status}: {detail}"

    return False, 0.0, False, f"{status}: {detail}"


class MultiProviderRouter:
    """Bir nechta AI provayder va kalitlar o'rtasida avtomatik almashuvchi router."""

    def __init__(
        self,
        providers: tuple[AIProviderConfig, ...],
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._providers = providers
        self._http_client = http_client
        self._owns_client = http_client is None
        # Kalit: (provider, key_index, model_or_star) -> monotonic deadline
        self._cooldowns: dict[tuple[str, int, str], float] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0))
        return self._http_client

    async def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def _get_cooldown_until(self, provider: str, key_index: int, model: str) -> float:
        now = time.monotonic()
        key_deadline = self._cooldowns.get((provider, key_index, "*"), 0.0)
        model_deadline = self._cooldowns.get((provider, key_index, model), 0.0)
        deadline = max(key_deadline, model_deadline)
        return deadline if deadline > now else 0.0

    def _mark_cooldown(
        self,
        provider: str,
        key_index: int,
        model: str,
        seconds: float,
        disable_key: bool,
    ) -> None:
        deadline = time.monotonic() + max(1.0, seconds)
        target_model = "*" if disable_key else model
        self._cooldowns[(provider, key_index, target_model)] = deadline

    def _build_candidates(self, preferred_model: str) -> list[_Candidate]:
        all_candidates: list[_Candidate] = []
        for prov in self._providers:
            for model in prov.models:
                for idx, key in enumerate(prov.api_keys):
                    all_candidates.append(
                        _Candidate(
                            provider=prov.name,
                            kind=prov.kind,
                            base_url=prov.base_url,
                            api_key=key,
                            key_index=idx,
                            model=model,
                        )
                    )

        pref = (preferred_model or "auto").strip()
        if not pref or pref == "auto":
            return all_candidates

        pref_provider = ""
        pref_model = pref
        if ":" in pref:
            pref_provider, pref_model = pref.split(":", 1)
            pref_provider = pref_provider.strip().lower()
            pref_model = pref_model.strip()

        def priority_key(c: _Candidate) -> tuple[int, int]:
            if pref_provider:
                if c.provider == pref_provider and c.model == pref_model:
                    return (0, c.key_index)
                if c.provider == pref_provider:
                    return (1, c.key_index)
                return (2, c.key_index)
            if c.model == pref_model:
                return (0, c.key_index)
            return (1, c.key_index)

        # Agar foydalanuvchi ro'yxatda yo'q modelni qo'lda kiritgan bo'lsa (masalan gemini-2.5-pro)
        exact_exists = any(
            (not pref_provider or c.provider == pref_provider) and c.model == pref_model
            for c in all_candidates
        )
        ordered = sorted(all_candidates, key=priority_key)
        if not exact_exists:
            target_prov = pref_provider or "gemini"
            for prov in self._providers:
                if prov.name == target_prov:
                    injected = [
                        _Candidate(
                            provider=prov.name,
                            kind=prov.kind,
                            base_url=prov.base_url,
                            api_key=key,
                            key_index=idx,
                            model=pref_model,
                        )
                        for idx, key in enumerate(prov.api_keys)
                    ]
                    ordered = [*injected, *ordered]
                    break

        return ordered

    async def _invoke_candidate(
        self,
        candidate: _Candidate,
        system_instruction: str,
        contents: list[dict[str, Any]],
        has_media: bool,
    ) -> str:
        client = self._get_client()

        try:
            if candidate.kind == "gemini":
                url = f"{candidate.base_url}/{candidate.model}:generateContent"
                payload = {
                    "systemInstruction": {"parts": [{"text": system_instruction}]},
                    "contents": contents,
                }
                headers = {
                    "x-goog-api-key": candidate.api_key,
                    "Content-Type": "application/json",
                }
                response = await client.post(url, json=payload, headers=headers)
                if response.status_code >= 400:
                    failover, cooldown, disable_key, detail = _classify_http_failure(
                        response, has_media
                    )
                    if failover:
                        raise _FailoverTrigger(detail, cooldown, disable_key=disable_key)
                    raise AllAIProvidersFailedError(f"{candidate.provider} xatosi: {detail}")
                text = _extract_gemini_text(response.json())
            else:
                messages = _convert_contents_to_openai_messages(system_instruction, contents)
                payload = {
                    "model": candidate.model,
                    "messages": messages,
                }
                headers = {
                    "Authorization": f"Bearer {candidate.api_key}",
                    "Content-Type": "application/json",
                }
                if candidate.provider == "openrouter":
                    headers["X-Title"] = "Telegram AI Bot"
                response = await client.post(candidate.base_url, json=payload, headers=headers)
                if response.status_code >= 400:
                    failover, cooldown, disable_key, detail = _classify_http_failure(
                        response, has_media
                    )
                    if failover:
                        raise _FailoverTrigger(detail, cooldown, disable_key=disable_key)
                    raise AllAIProvidersFailedError(f"{candidate.provider} xatosi: {detail}")
                text = _extract_openai_text(response.json())
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _FailoverTrigger(f"Tarmoq xatosi: {exc}", cooldown_seconds=20.0) from exc

        if not text:
            raise _FailoverTrigger("Bo'sh javob qaytdi", cooldown_seconds=10.0)
        return text

    async def generate(
        self,
        system_instruction: str,
        contents: list[dict[str, Any]],
        preferred_model: str = "auto",
        has_media: bool = False,
    ) -> AIResult:
        """Mavjud provayderlar zanjiridan foydalanib javob yaratadi."""
        candidates = self._build_candidates(preferred_model)
        if not candidates:
            raise AllAIProvidersFailedError("Hech qanday AI provayder sozlanmagan.")

        ready: list[_Candidate] = []
        cooling: list[tuple[float, _Candidate]] = []
        for candidate in candidates:
            deadline = self._get_cooldown_until(
                candidate.provider, candidate.key_index, candidate.model
            )
            if deadline == 0.0:
                ready.append(candidate)
            else:
                cooling.append((deadline, candidate))

        cooling.sort(key=lambda pair: pair[0])
        attempt_order = [*ready, *(c for _, c in cooling)]

        first_label = f"{attempt_order[0].provider}/{attempt_order[0].model}"
        errors: list[str] = []

        for idx, candidate in enumerate(attempt_order):
            try:
                reply = await self._invoke_candidate(
                    candidate=candidate,
                    system_instruction=system_instruction,
                    contents=contents,
                    has_media=has_media,
                )
                switched_from = first_label if idx > 0 else None
                if switched_from:
                    logger.info(
                        "AI failover ishladi: %s -> %s/%s",
                        switched_from,
                        candidate.provider,
                        candidate.model,
                    )
                return AIResult(
                    text=reply,
                    provider=candidate.provider,
                    model=candidate.model,
                    switched_from=switched_from,
                )
            except _FailoverTrigger as exc:
                label = f"{candidate.provider}/{candidate.model}#key{candidate.key_index + 1}"
                logger.warning("Provayder limit/xato (%s): %s", label, exc)
                errors.append(f"{label}: {exc}")
                self._mark_cooldown(
                    provider=candidate.provider,
                    key_index=candidate.key_index,
                    model=candidate.model,
                    seconds=exc.cooldown_seconds,
                    disable_key=exc.disable_key,
                )

        summary = "; ".join(errors[:4])
        raise AllAIProvidersFailedError(
            f"Barcha AI provayderlar band yoki limiti tugagan: {summary}"
        )

    def get_provider_statuses(self) -> list[dict[str, Any]]:
        """Har bir sozlangan provayderning joriy holatini qaytaradi."""
        now = time.monotonic()
        statuses: list[dict[str, Any]] = []
        for prov in self._providers:
            ready_keys = 0
            min_wait = 0
            for idx in range(len(prov.api_keys)):
                key_deadlines = [
                    self._get_cooldown_until(prov.name, idx, model)
                    for model in prov.models
                ]
                # Agar kamida bitta model shu kalitda tayyor bo'lsa, kalit tayyor
                if any(d == 0.0 for d in key_deadlines):
                    ready_keys += 1
                else:
                    wait_sec = max(1, int(min(key_deadlines) - now))
                    if min_wait == 0 or wait_sec < min_wait:
                        min_wait = wait_sec

            statuses.append(
                {
                    "name": prov.name,
                    "total_keys": len(prov.api_keys),
                    "ready_keys": ready_keys,
                    "cooldown_seconds": 0 if ready_keys > 0 else min_wait,
                    "models": prov.models,
                }
            )
        return statuses
