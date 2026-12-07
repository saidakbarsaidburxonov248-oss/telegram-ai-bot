"""Telegram AI bot modullari uchun birlik testlari."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import unittest
import urllib.parse
import wave
from typing import Any
from unittest.mock import patch

import httpx

from ai_providers import AllAIProvidersFailedError, MultiProviderRouter
from ai_service import GeminiAIService, GeminiAPIError
from config import AIProviderConfig, BotConfig, load_config
from storage import MongoChatStorage, StoredChatSession, sanitize_content_for_storage
from utils import is_user_allowed, split_message
from voice_service import VoiceService, clean_text_for_speech, pcm_to_wav
from web_server import start_http_server, verify_telegram_init_data


class FakeMongoCollection:
    """MongoDB kolleksiyasining test uchun xotiradagi nusxasi."""

    def __init__(self) -> None:
        self.docs: dict[int, dict[str, Any]] = {}

    def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        doc = self.docs.get(query["_id"])
        return dict(doc) if doc is not None else None

    def update_one(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        upsert: bool = False,
    ) -> None:
        key = query["_id"]
        doc = self.docs.get(key)
        if doc is None:
            if not upsert:
                return
            doc = {"_id": key}
            for k, v in (update.get("$setOnInsert") or {}).items():
                doc[k] = v
        for k, v in (update.get("$set") or {}).items():
            doc[k] = v
        self.docs[key] = doc


class FakeMongoClient:
    def __init__(self) -> None:
        self.collection = FakeMongoCollection()
        self.closed = False

    def __getitem__(self, db_name: str) -> dict[str, FakeMongoCollection]:
        return {"chat_sessions": self.collection}

    def close(self) -> None:
        self.closed = True


class UtilsTestCase(unittest.TestCase):
    def test_split_message_short(self) -> None:
        self.assertEqual(split_message("Salom", max_length=100), ["Salom"])

    def test_split_message_respects_limit(self) -> None:
        text = ("Birinchi qator.\n\n" * 20).strip()
        chunks = split_message(text, max_length=60)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 60 for c in chunks))
        self.assertEqual(" ".join(" ".join(chunks).split()), " ".join(text.split()))

    def test_split_message_hard_wrap_without_spaces(self) -> None:
        text = "a" * 105
        chunks = split_message(text, max_length=40)
        self.assertEqual([len(c) for c in chunks], [40, 40, 25])

    def test_is_user_allowed(self) -> None:
        self.assertTrue(is_user_allowed(123, frozenset()))
        self.assertTrue(is_user_allowed(123, frozenset({123, 456})))
        self.assertFalse(is_user_allowed(789, frozenset({123, 456})))
        self.assertFalse(is_user_allowed(None, frozenset({123})))


class ConfigTestCase(unittest.TestCase):
    def test_load_config_multi_providers_and_keys(self) -> None:
        env = {
            "TELEGRAM_BOT_TOKEN": "tg-token",
            "GEMINI_API_KEYS": "gm-1, gm-2",
            "GROQ_API_KEYS": "gq-1",
            "OPENROUTER_API_KEY": "or-1",
            "AI_PROVIDER_ORDER": "groq,gemini,openrouter",
            "MAX_HISTORY_MESSAGES": "12",
            "ALLOWED_USER_IDS": "100, 200",
            "MONGODB_URI": "mongodb+srv://user:pass@cluster.mongodb.net/",
            "MONGODB_DB_NAME": "my_bot_db",
            "PORT": "10000",
            "WEBHOOK_URL": "https://bot.onrender.com/",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config(env_path="/nonexistent/.env")
        self.assertEqual(cfg.telegram_token, "tg-token")
        self.assertEqual(cfg.gemini_api_key, "gm-1")
        self.assertEqual([p.name for p in cfg.providers], ["groq", "gemini", "openrouter"])
        self.assertEqual(cfg.providers[1].api_keys, ("gm-1", "gm-2"))
        self.assertEqual(cfg.max_history_messages, 12)
        self.assertEqual(cfg.allowed_user_ids, frozenset({100, 200}))
        self.assertEqual(cfg.port, 10000)
        self.assertEqual(cfg.webhook_url, "https://bot.onrender.com")

    def test_load_config_works_without_gemini_when_groq_present(self) -> None:
        env = {
            "TELEGRAM_BOT_TOKEN": "tg-token",
            "GROQ_API_KEY": "gq-only",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config(env_path="/nonexistent/.env")
        self.assertEqual(len(cfg.providers), 1)
        self.assertEqual(cfg.providers[0].name, "groq")

    def test_load_config_requires_tokens(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                load_config(env_path="/nonexistent/.env")


class StorageTestCase(unittest.IsolatedAsyncioTestCase):
    def test_sanitize_content_replaces_binary_data(self) -> None:
        raw = {
            "role": "user",
            "parts": [
                {"inlineData": {"mimeType": "image/jpeg", "data": "AAAA"}},
                {"text": "Bu nima?"},
            ],
        }
        cleaned = sanitize_content_for_storage(raw)
        self.assertEqual(
            cleaned["parts"],
            [{"text": "[Yuborilgan media: image/jpeg]"}, {"text": "Bu nima?"}],
        )

    async def test_mongo_storage_persists_and_resets(self) -> None:
        fake_client = FakeMongoClient()
        storage = MongoChatStorage(
            mongodb_uri="mongodb://unused",
            client=fake_client,
        )
        session = await storage.get_session(55, "auto", "Standart")
        session.model = "groq:llama-3.3-70b-versatile"
        session.history.append({"role": "user", "parts": [{"text": "Salom"}]})
        await storage.save_session(session)

        reloaded = await storage.get_session(55, "auto", "Standart")
        self.assertEqual(reloaded.model, "groq:llama-3.3-70b-versatile")
        self.assertEqual(len(reloaded.history), 1)

        cleared = await storage.reset_history(55, "auto", "Standart")
        self.assertEqual(cleared, 1)
        after_reset = await storage.get_session(55, "auto", "Standart")
        self.assertEqual(after_reset.history, [])
        await storage.close()
        self.assertTrue(fake_client.closed)


class MultiProviderFailoverTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_failover_from_gemini_429_to_groq_and_skips_cooldown(self) -> None:
        calls: list[str] = []
        captured_groq_messages: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            calls.append(url)
            if "generativelanguage.googleapis.com" in url:
                return httpx.Response(
                    429,
                    json={"error": {"message": "Quota exceeded for free tier"}},
                )
            if "api.groq.com" in url:
                body = json.loads(request.content.decode("utf-8"))
                captured_groq_messages.extend(body["messages"])
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "Groq dan salom!"}}]},
                )
            return httpx.Response(500, json={"error": "unexpected"})

        providers = (
            AIProviderConfig(
                name="gemini",
                kind="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/models",
                api_keys=("gm-1",),
                models=("gemini-2.5-flash",),
            ),
            AIProviderConfig(
                name="groq",
                kind="openai",
                base_url="https://api.groq.com/openai/v1/chat/completions",
                api_keys=("gq-1",),
                models=("llama-3.3-70b-versatile",),
            ),
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        router = MultiProviderRouter(providers=providers, http_client=client)
        try:
            r1 = await router.generate(
                system_instruction="Yordamchi bo'l",
                contents=[{"role": "user", "parts": [{"text": "Salom"}]}],
            )
            self.assertEqual(r1.text, "Groq dan salom!")
            self.assertEqual(r1.provider, "groq")
            self.assertEqual(r1.switched_from, "gemini/gemini-2.5-flash")
            self.assertEqual(
                captured_groq_messages,
                [
                    {"role": "system", "content": "Yordamchi bo'l"},
                    {"role": "user", "content": "Salom"},
                ],
            )

            # Keyingi so'rovda Gemini cooldown da bo'lgani uchun darrov Groq chaqirilishi kerak
            calls.clear()
            r2 = await router.generate(
                system_instruction="Yordamchi bo'l",
                contents=[{"role": "user", "parts": [{"text": "Ikkinchi savol"}]}],
            )
            self.assertEqual(r2.provider, "groq")
            self.assertEqual(len(calls), 1)
            self.assertIn("api.groq.com", calls[0])

            statuses = router.get_provider_statuses()
            self.assertEqual(statuses[0]["ready_keys"], 0)
            self.assertGreater(statuses[0]["cooldown_seconds"], 0)
            self.assertEqual(statuses[1]["ready_keys"], 1)
        finally:
            await router.close()
            await client.aclose()

    async def test_key_rotation_within_same_provider(self) -> None:
        used_keys: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            key = request.headers.get("x-goog-api-key", "")
            used_keys.append(key)
            if key == "gm-exhausted":
                return httpx.Response(429, json={"error": {"message": "Rate limit"}})
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "2-kalit ishladi"}]}}]},
            )

        providers = (
            AIProviderConfig(
                name="gemini",
                kind="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/models",
                api_keys=("gm-exhausted", "gm-healthy"),
                models=("gemini-2.5-flash",),
            ),
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        router = MultiProviderRouter(providers=providers, http_client=client)
        try:
            res = await router.generate(
                system_instruction="Test",
                contents=[{"role": "user", "parts": [{"text": "Salom"}]}],
            )
            self.assertEqual(res.text, "2-kalit ishladi")
            self.assertEqual(used_keys, ["gm-exhausted", "gm-healthy"])
        finally:
            await router.close()
            await client.aclose()


class GeminiAIServiceTestCase(unittest.IsolatedAsyncioTestCase):
    def _make_config(self, max_history: int = 4) -> BotConfig:
        return BotConfig(
            telegram_token="tg-token",
            gemini_api_key="gm-key",
            gemini_model="gemini-2.5-flash",
            system_instruction="Test tizim",
            max_history_messages=max_history,
        )

    async def test_conversation_history_and_reset(self) -> None:
        captured_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(body)
            turn = len(captured_payloads)
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": f"Javob {turn}"}]}}]},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        service = GeminiAIService(self._make_config(max_history=4), http_client=client)
        try:
            r1 = await service.generate_reply(chat_id=1, text="Salom")
            r2 = await service.generate_reply(chat_id=1, text="Qalaysan?")
            r3 = await service.generate_reply(chat_id=1, text="Uchinchi savol")

            self.assertEqual(r1, "Javob 1")
            self.assertEqual(r2, "Javob 2")
            self.assertEqual(r3, "Javob 3")

            self.assertEqual(len(captured_payloads[1]["contents"]), 3)
            stats = await service.get_stats(1)
            self.assertEqual(stats["history_count"], 4)

            cleared = await service.reset_history(1)
            self.assertEqual(cleared, 4)
            stats_after = await service.get_stats(1)
            self.assertEqual(stats_after["history_count"], 0)
        finally:
            await service.close()
            await client.aclose()

    async def test_multimodal_and_settings(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Rasmda mushuk bor."}]}}]},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        service = GeminiAIService(self._make_config(), http_client=client)
        try:
            await service.set_model(42, "gemini-2.5-pro")
            await service.set_system_instruction(42, "Qisqa javob ber.")
            reply = await service.generate_reply(
                chat_id=42,
                text="Bu nima?",
                media_parts=[(b"fake-jpeg-bytes", "image/jpeg")],
            )
            self.assertEqual(reply, "Rasmda mushuk bor.")
            self.assertIn("gemini-2.5-pro:generateContent", captured["url"])
            parts = captured["body"]["contents"][0]["parts"]
            self.assertEqual(parts[0]["inlineData"]["mimeType"], "image/jpeg")
            self.assertEqual(base64.b64decode(parts[0]["inlineData"]["data"]), b"fake-jpeg-bytes")
            self.assertEqual(parts[1]["text"], "Bu nima?")
            self.assertEqual(
                captured["body"]["systemInstruction"]["parts"][0]["text"],
                "Qisqa javob ber.",
            )
        finally:
            await service.close()
            await client.aclose()

    async def test_api_error_raises_gemini_api_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        service = GeminiAIService(self._make_config(), http_client=client)
        try:
            with self.assertRaises(GeminiAPIError) as ctx:
                await service.generate_reply(chat_id=7, text="Salom")
            self.assertIn("Invalid API key", str(ctx.exception))
        finally:
            await service.close()
            await client.aclose()


class WebServerTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_health_and_webhook_endpoints(self) -> None:
        received: list[dict] = []

        async def on_webhook(payload: dict) -> None:
            received.append(payload)

        server = await start_http_server(
            port=0,
            webhook_callback=on_webhook,
            webhook_secret="secret123",
        )
        port = server.sockets[0].getsockname()[1]
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                health = await client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json(), {"status": "ok"})

                forbidden = await client.post("/webhook", json={"update_id": 1})
                self.assertEqual(forbidden.status_code, 403)

                ok = await client.post(
                    "/webhook",
                    json={"update_id": 42},
                    headers={"X-Telegram-Bot-Api-Secret-Token": "secret123"},
                )
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(received, [{"update_id": 42}])
        finally:
            server.close()
            await server.wait_closed()

    async def test_call_page_and_voice_call_api_auth(self) -> None:
        bot_token = "123456:ABC-TEST-TOKEN"
        user_json = json.dumps({"id": 5744129385, "first_name": "Test"})
        pairs = [("auth_date", "1700000000"), ("query_id", "AAHd"), ("user", user_json)]
        check_string = "\n".join(f"{k}={v}" for k, v in sorted(pairs))
        secret_key = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
        sig = hmac.new(secret_key, check_string.encode(), hashlib.sha256).hexdigest()
        valid_init_data = urllib.parse.urlencode([*pairs, ("hash", sig)])

        self.assertEqual(verify_telegram_init_data(valid_init_data, bot_token), 5744129385)
        self.assertIsNone(verify_telegram_init_data(valid_init_data + "tamper", bot_token))

        async def on_voice_call(user_id: int, payload: dict[str, Any]) -> dict[str, Any]:
            return {"transcript": payload.get("text", ""), "reply": f"Salom {user_id}", "provider": "groq", "model": "m"}

        server = await start_http_server(
            port=0,
            voice_call_callback=on_voice_call,
            bot_token=bot_token,
            allowed_user_ids=frozenset({5744129385}),
        )
        port = server.sockets[0].getsockname()[1]
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                page = await client.get("/call")
                self.assertEqual(page.status_code, 200)
                self.assertIn("AI Qo'ng'iroq", page.text)

                unauth = await client.post("/api/voice-call", json={"text": "hi", "init_data": "bad"})
                self.assertEqual(unauth.status_code, 401)

                ok = await client.post(
                    "/api/voice-call",
                    json={"text": "Salom", "init_data": valid_init_data},
                )
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.json()["reply"], "Salom 5744129385")
        finally:
            server.close()
            await server.wait_closed()


class VoiceServiceTestCase(unittest.IsolatedAsyncioTestCase):
    def test_clean_text_and_pcm_to_wav(self) -> None:
        cleaned = clean_text_for_speech("**Salom!** `kod`\n\n🤖 gemini / flash")
        self.assertEqual(cleaned, "Salom! kod")

        wav_data = pcm_to_wav(b"\x00\x00" * 100, sample_rate=24000)
        with wave.open(io.BytesIO(wav_data), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnchannels(), 1)

    async def test_transcribe_and_synthesize(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "api.groq.com/openai/v1/audio/transcriptions" in url:
                return httpx.Response(200, json={"text": "Assalomu alaykum"})
            if "gemini-2.5-flash-preview-tts:generateContent" in url:
                pcm_b64 = base64.b64encode(b"\x01\x02" * 50).decode("ascii")
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "inlineData": {
                                                "mimeType": "audio/L16;codec=pcm;rate=24000",
                                                "data": pcm_b64,
                                            }
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        cfg = BotConfig(
            telegram_token="tg-token",
            providers=(
                AIProviderConfig("groq", "openai", "https://api.groq.com/openai/v1/chat/completions", ("gq-1",), ("openai/gpt-oss-120b",)),
                AIProviderConfig("gemini", "gemini", "https://generativelanguage.googleapis.com/v1beta/models", ("gm-1",), ("gemini-flash-lite-latest",)),
            ),
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        vs = VoiceService(cfg, http_client=client)
        try:
            transcript = await vs.transcribe_audio(b"ogg-bytes")
            self.assertEqual(transcript, "Assalomu alaykum")

            audio = await vs.synthesize_speech("Va alaykum assalom!")
            self.assertIsNotNone(audio)
            assert audio is not None
            self.assertEqual(audio.mime_type, "audio/wav")
            self.assertTrue(audio.data.startswith(b"RIFF"))
        finally:
            await vs.close()
            await client.aclose()


if __name__ == "__main__":
    unittest.main()
