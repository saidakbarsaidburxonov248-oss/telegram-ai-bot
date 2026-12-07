"""Render Web Service uchun asyncio HTTP healthcheck, Telegram webhook va Mini App serveri."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import urllib.parse
from typing import Any, Awaitable, Callable

from call_ui import CALL_HTML
from utils import is_user_allowed

logger = logging.getLogger(__name__)

WebhookCallback = Callable[[dict[str, Any]], Awaitable[None]]
VoiceCallCallback = Callable[[int, dict[str, Any]], Awaitable[dict[str, Any]]]


def verify_telegram_init_data(init_data: str, bot_token: str) -> int | None:
    """Telegram WebApp initData imzosini HMAC-SHA256 bilan tekshiradi va user_id qaytaradi."""
    if not init_data or not bot_token:
        return None
    try:
        pairs = urllib.parse.parse_qsl(init_data, strict_parsing=True)
    except ValueError:
        return None

    data_map = dict(pairs)
    received_hash = data_map.pop("hash", "")
    if not received_hash:
        return None

    check_string = "\n".join(f"{k}={v}" for k, v in sorted(data_map.items()))
    secret_key = hmac.new(b"WebAppData", bot_token.encode("utf-8"), hashlib.sha256).digest()
    expected_hash = hmac.new(
        secret_key, check_string.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    if not hmac.compare_digest(expected_hash, received_hash):
        return None

    user_raw = data_map.get("user")
    if not user_raw:
        return None
    try:
        user_obj = json.loads(user_raw)
        user_id = user_obj.get("id")
        return int(user_id) if user_id is not None else None
    except (ValueError, TypeError, AttributeError):
        return None


def _build_raw_response(
    status_code: int,
    status_text: str,
    content_type: str,
    payload: bytes,
) -> bytes:
    headers = (
        f"HTTP/1.1 {status_code} {status_text}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    return headers + payload


def _build_http_response(status_code: int, status_text: str, body: dict[str, Any]) -> bytes:
    payload = json.dumps(body).encode("utf-8")
    return _build_raw_response(status_code, status_text, "application/json; charset=utf-8", payload)


async def _read_http_request(
    reader: asyncio.StreamReader,
) -> tuple[str, str, dict[str, str], bytes] | None:
    raw_head = await reader.readuntil(b"\r\n\r\n")
    head_text = raw_head.decode("latin-1")
    lines = head_text.split("\r\n")
    if not lines or not lines[0]:
        return None

    request_parts = lines[0].split(" ", 2)
    if len(request_parts) < 2:
        return None
    method = request_parts[0].upper()
    path = request_parts[1].split("?", 1)[0]

    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()

    content_length = int(headers.get("content-length", "0") or "0")
    body = b""
    if content_length > 0:
        body = await reader.readexactly(content_length)

    return method, path, headers, body


async def start_http_server(
    port: int,
    webhook_callback: WebhookCallback | None = None,
    webhook_secret: str = "",
    voice_call_callback: VoiceCallCallback | None = None,
    bot_token: str = "",
    allowed_user_ids: frozenset[int] = frozenset(),
) -> asyncio.AbstractServer:
    """Render port tekshiruvi, Telegram webhook va /call Mini App uchun HTTP server."""

    async def handle_connection(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            parsed = await asyncio.wait_for(_read_http_request(reader), timeout=20.0)
            if parsed is None:
                writer.write(_build_http_response(400, "Bad Request", {"error": "invalid request"}))
                await writer.drain()
                return

            method, path, headers, body = parsed

            if method in ("GET", "HEAD") and path in ("/", "/health"):
                response = _build_http_response(200, "OK", {"status": "ok"})
                writer.write(
                    response
                    if method == "GET"
                    else response.split(b"\r\n\r\n", 1)[0] + b"\r\n\r\n"
                )
                await writer.drain()
                return

            if method == "GET" and path == "/call":
                html_bytes = CALL_HTML.encode("utf-8")
                writer.write(
                    _build_raw_response(200, "OK", "text/html; charset=utf-8", html_bytes)
                )
                await writer.drain()
                return

            if method == "POST" and path == "/api/voice-call" and voice_call_callback is not None:
                req_data = json.loads(body.decode("utf-8"))
                init_data = str(req_data.get("init_data") or "")
                user_id = verify_telegram_init_data(init_data, bot_token)
                if user_id is None:
                    writer.write(
                        _build_http_response(
                            401,
                            "Unauthorized",
                            {"error": "Telegram ilovasi ichidan oching (initData noto'g'ri)."},
                        )
                    )
                    await writer.drain()
                    return
                if not is_user_allowed(user_id, allowed_user_ids):
                    writer.write(
                        _build_http_response(
                            403,
                            "Forbidden",
                            {"error": "Sizda ushbu botdan foydalanish ruxsati yo'q."},
                        )
                    )
                    await writer.drain()
                    return

                result = await voice_call_callback(user_id, req_data)
                writer.write(_build_http_response(200, "OK", result))
                await writer.drain()
                return

            if method == "POST" and path == "/webhook" and webhook_callback is not None:
                if webhook_secret:
                    header_secret = headers.get("x-telegram-bot-api-secret-token", "")
                    if header_secret != webhook_secret:
                        writer.write(
                            _build_http_response(403, "Forbidden", {"error": "invalid secret"})
                        )
                        await writer.drain()
                        return

                data = json.loads(body.decode("utf-8"))
                await webhook_callback(data)
                writer.write(_build_http_response(200, "OK", {"ok": True}))
                await writer.drain()
                return

            writer.write(_build_http_response(404, "Not Found", {"error": "not found"}))
            await writer.drain()
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
            pass
        except Exception as exc:
            logger.exception("HTTP server so'rovni qayta ishlashda xato")
            try:
                writer.write(
                    _build_http_response(500, "Internal Server Error", {"error": str(exc)[:200]})
                )
                await writer.drain()
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    server = await asyncio.start_server(handle_connection, host="0.0.0.0", port=port)
    logger.info("HTTP server 0.0.0.0:%s portida ishga tushdi.", port)
    return server
