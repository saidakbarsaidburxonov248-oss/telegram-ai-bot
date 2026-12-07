# Telegram AI Bot (Multi-AI Failover + MongoDB + Render)

Bir vaqtning o'zida ko'plab bepul AI provayderlar va API kalitlarga ulanadigan, birining bepul limiti tugaganda avtomatik keyingisiga o'tadigan Telegram AI boti.

## Asosiy imkoniyatlar

- **Ko'p AI zaxira zanjiri (Auto Failover)**:
  - Qo'llab-quvvatlanadigan provayderlar: **Gemini**, **Groq**, **OpenRouter (`:free`)**, **Cerebras**, **Mistral**, **DeepSeek**, **OpenAI / custom**.
  - Har bir provayder uchun **bir nechta API kalit** (`key1,key2,key3`) kiritish mumkin.
  - `429` (rate limit / quota), `402` (kredit tugagan), `503` yoki tarmoq xatosi chiqqanda bot javobni to'xtatmasdan keyingi kalit yoki keyingi AI provayderga o'tadi va limitga tushgan provayderni vaqtincha kutish rejimiga (`cooldown`) oladi.
  - Provayder o'zgarganda ham **suhbat konteksti (tarixi) saqlanib qoladi**.
- **Doimiy xotira (MongoDB)**: `MONGODB_URI` berilganda har bir chatning tarixi, tanlangan rejimi va `/system` ko'rsatmasi MongoDB da saqlanadi.
- **Ovozli suhbat va jonli qo'ng'iroq**:
  - Telegram chatda ovozli xabar yuborsangiz, bot uni eshitib (Groq Whisper / Gemini) tushunadi va ham matn, ham ovozda (Gemini TTS / OpenAI TTS) javob qaytaradi.
  - `/call` (yoki `/start` menyusidagi **📞 AI ga qo'ng'iroq qilish** tugmasi) Telegram Mini App orqali jonli ovozli qo'ng'iroq oynasini ochadi.
  - `/voice` buyrug'i matnli xabarlarga ham ovozli javob berishni yoqadi/o'chiradi.
- **Multimodal tushunish**: matn, rasm, hujjat (PDF, kod, TXT) va ovozli/audio xabarlar.
- **Rasm yaratish va tahrirlash**: `/img <tavsif>` buyrug'i bilan matndan rasm. Tavsif boshiga o'lcham yozish mumkin (`16:9`, `9:16`, `1:1`, `4:3`, `3:4` yoki `1024x768`). Yuborilgan rasmni tahrirlash uchun izohiga `/img <o'zgarish>` yozing yoki rasmga javoban `/img` yuboring (Gemini orqali). Yangi rasm uchun bepul Pollinations xizmati ishlatiladi (kalit shart emas), Gemini yoki OpenAI kalitlari bo'lsa ular ham zaxira sifatida ulanadi.
- **Buyruqlar**: `/start`, `/call`, `/voice`, `/img`, `/help`, `/reset`, `/clear`, `/model`, `/providers`, `/system`, `/stats`, `/admin`.
- **Admin panel**: `/admin` buyrug'i bilan umumiy statistika (foydalanuvchilar, xabarlar, AI so'rovlari, rasm/ovoz soni, provayderlar bo'yicha taqsimot). `ADMIN_USER_IDS` orqali boshqariladi; MongoDB bo'lsa statistika doimiy saqlanadi.
- **Render Web Service tayyor**: `/health` HTTP endpointi va ixtiyoriy `WEBHOOK_URL` rejimi.

## Testlarni ishga tushirish

```bash
.venv/bin/python -m unittest discover -s tests -v
```
