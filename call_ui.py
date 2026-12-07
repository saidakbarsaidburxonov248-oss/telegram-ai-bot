"""Telegram Mini App (WebApp) jonli ovozli qo'ng'iroq interfeysi."""

CALL_HTML = """<!doctype html>
<html lang="uz">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no" />
  <title>AI Qo'ng'iroq</title>
  <script src="https://telegram.org/js/telegram-web-app.js"></script>
  <style>
    :root {
      --bg: #0b1020;
      --card: rgba(255, 255, 255, 0.06);
      --border: rgba(255, 255, 255, 0.12);
      --text: #f3f6ff;
      --muted: #9aa7c7;
      --accent: #4f8cff;
      --green: #22c55e;
      --red: #ef4444;
      --amber: #f59e0b;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #18254a 0%, var(--bg) 65%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 20px 16px 28px;
    }
    .header {
      text-align: center;
      display: flex;
      flex-direction: column;
      gap: 6px;
      align-items: center;
    }
    .badge {
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .title { font-size: 22px; font-weight: 700; letter-spacing: 0.2px; }
    .timer { font-size: 14px; color: var(--muted); font-variant-numeric: tabular-nums; }

    .orb-wrap {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      margin: 18px 0;
      gap: 14px;
    }
    .orb {
      width: 148px;
      height: 148px;
      border-radius: 50%;
      background: radial-gradient(circle at 35% 30%, #7cb0ff, #2c5be0 60%, #152b6e);
      box-shadow: 0 0 40px rgba(79, 140, 255, 0.35);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 46px;
      cursor: pointer;
      user-select: none;
      transition: transform 0.2s ease, box-shadow 0.25s ease, background 0.3s ease;
    }
    .orb.listening {
      background: radial-gradient(circle at 35% 30%, #6ee7b7, #16a34a 60%, #064e3b);
      box-shadow: 0 0 0 14px rgba(34, 197, 94, 0.16), 0 0 48px rgba(34, 197, 94, 0.55);
      animation: pulse 1.3s infinite ease-in-out;
    }
    .orb.thinking {
      background: radial-gradient(circle at 35% 30%, #fcd34d, #d97706 60%, #78350f);
      box-shadow: 0 0 44px rgba(245, 158, 11, 0.45);
      animation: pulse 0.9s infinite ease-in-out;
    }
    .orb.speaking {
      background: radial-gradient(circle at 35% 30%, #a5b4fc, #4f46e5 60%, #1e1b4b);
      box-shadow: 0 0 0 18px rgba(99, 102, 241, 0.18), 0 0 54px rgba(99, 102, 241, 0.6);
      animation: pulse 1.1s infinite ease-in-out;
    }
    @keyframes pulse {
      0%, 100% { transform: scale(1); }
      50% { transform: scale(1.07); }
    }
    .status-text {
      font-size: 15px;
      color: var(--muted);
      text-align: center;
      min-height: 22px;
    }

    .transcript-box {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 12px 14px;
      max-height: 190px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
      font-size: 14px;
      line-height: 1.45;
      margin-bottom: 16px;
    }
    .msg-user { color: #93c5fd; }
    .msg-ai { color: #e2e8f0; }
    .msg-err { color: #fca5a5; }

    .controls {
      display: flex;
      justify-content: center;
      align-items: center;
      gap: 18px;
    }
    .btn {
      border: none;
      border-radius: 999px;
      padding: 14px 20px;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      color: #fff;
      background: var(--card);
      border: 1px solid var(--border);
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .btn-talk {
      background: var(--green);
      border-color: transparent;
      padding: 16px 26px;
      font-size: 16px;
    }
    .btn-talk.recording {
      background: var(--amber);
      color: #111827;
    }
    .btn-hangup {
      background: var(--red);
      border-color: transparent;
    }
    .text-row {
      display: flex;
      gap: 8px;
      margin-bottom: 12px;
    }
    .text-input {
      flex: 1;
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 12px;
      padding: 10px 12px;
      font-size: 14px;
      outline: none;
    }
    .btn-send {
      background: var(--accent);
      border-color: transparent;
      border-radius: 12px;
      padding: 10px 16px;
    }
  </style>
</head>
<body>
  <div class="header">
    <span class="badge" id="providerBadge">Ko'p AI ovozli suhbat</span>
    <div class="title">AI Qo'ng'iroq</div>
    <div class="timer" id="timer">00:00</div>
  </div>

  <div class="orb-wrap">
    <div class="orb" id="orb" onclick="toggleTalk()">🎙️</div>
    <div class="status-text" id="status">Gapirish uchun pastdagi tugmani bosing</div>
  </div>

  <div>
    <div class="transcript-box" id="log">
      <div class="msg-ai">Salom! Men eshitib turibman. "Gapirish" tugmasini bosing, gapirib bo'lgach "Yuborish" ni bosing.</div>
    </div>

    <div class="text-row">
      <input class="text-input" id="textInput" placeholder="Yoki matn yozib yuboring..." />
      <button class="btn btn-send" onclick="sendTextTurn()">Yuborish</button>
    </div>

    <div class="controls">
      <button class="btn" id="autoBtn" onclick="toggleAuto()">🔁 Avto: YOQ</button>
      <button class="btn btn-talk" id="talkBtn" onclick="toggleTalk()">🎙️ Gapirish</button>
      <button class="btn btn-hangup" onclick="endCall()">📵</button>
    </div>
  </div>

  <script>
    const tg = window.Telegram && window.Telegram.WebApp ? window.Telegram.WebApp : null;
    if (tg) {
      tg.ready();
      tg.expand();
    }
    const initData = tg ? (tg.initData || "") : "";

    let mediaRecorder = null;
    let audioChunks = [];
    let isRecording = false;
    let autoContinue = true;
    let currentAudio = null;
    let seconds = 0;

    setInterval(() => {
      seconds += 1;
      const m = String(Math.floor(seconds / 60)).padStart(2, "0");
      const s = String(seconds % 60).padStart(2, "0");
      document.getElementById("timer").textContent = m + ":" + s;
    }, 1000);

    function setState(state, text) {
      const orb = document.getElementById("orb");
      orb.className = "orb " + state;
      orb.textContent = state === "listening" ? "🟢" : state === "thinking" ? "⏳" : state === "speaking" ? "🔊" : "🎙️";
      document.getElementById("status").textContent = text;
    }

    function appendLog(cls, prefix, text) {
      const box = document.getElementById("log");
      const div = document.createElement("div");
      div.className = cls;
      div.textContent = prefix + text;
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    function toggleAuto() {
      autoContinue = !autoContinue;
      document.getElementById("autoBtn").textContent = "🔁 Avto: " + (autoContinue ? "YOQ" : "O'CH");
    }

    function stopCurrentAudio() {
      if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
      }
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    }

    async function toggleTalk() {
      if (isRecording) {
        stopRecording();
      } else {
        await startRecording();
      }
    }

    async function startRecording() {
      stopCurrentAudio();
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        appendLog("msg-err", "Xato: ", "Mikrofon qo'llab-quvvatlanmaydi. Pastdagi matn maydonidan foydalaning.");
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        audioChunks = [];
        const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? "audio/webm;codecs=opus"
          : (MediaRecorder.isTypeSupported("audio/mp4") ? "audio/mp4" : "");
        mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
        mediaRecorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) audioChunks.push(e.data);
        };
        mediaRecorder.onstop = async () => {
          stream.getTracks().forEach((t) => t.stop());
          const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
          await sendAudioBlob(blob);
        };
        mediaRecorder.start();
        isRecording = true;
        const btn = document.getElementById("talkBtn");
        btn.classList.add("recording");
        btn.textContent = "⏹️ Yuborish";
        setState("listening", "Tinglayapman... Gapirib bo'lgach 'Yuborish' ni bosing");
      } catch (err) {
        appendLog("msg-err", "Mikrofon xatosi: ", err.message || String(err));
        setState("", "Mikrofonga ruxsat berilmadi");
      }
    }

    function stopRecording() {
      if (mediaRecorder && isRecording) {
        isRecording = false;
        const btn = document.getElementById("talkBtn");
        btn.classList.remove("recording");
        btn.textContent = "🎙️ Gapirish";
        mediaRecorder.stop();
      }
    }

    function blobToBase64(blob) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onloadend = () => {
          const res = String(reader.result || "");
          resolve(res.split(",")[1] || "");
        };
        reader.onerror = reject;
        reader.readAsDataURL(blob);
      });
    }

    async function sendAudioBlob(blob) {
      if (!blob || blob.size < 400) {
        setState("", "Ovoz juda qisqa, qayta gapiring");
        return;
      }
      setState("thinking", "Ovoz qayta ishlanmoqda...");
      const b64 = await blobToBase64(blob);
      await callBackend({ audio_base64: b64, audio_mime: blob.type || "audio/webm" });
    }

    async function sendTextTurn() {
      const input = document.getElementById("textInput");
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      stopCurrentAudio();
      setState("thinking", "Javob tayyorlanmoqda...");
      await callBackend({ text });
    }

    async function callBackend(body) {
      try {
        const resp = await fetch("/api/voice-call", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...body, init_data: initData }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          appendLog("msg-err", "Xato: ", data.error || ("HTTP " + resp.status));
          setState("", "Xatolik yuz berdi");
          return;
        }
        if (data.transcript) {
          appendLog("msg-user", "Siz: ", data.transcript);
        }
        appendLog("msg-ai", "AI: ", data.reply);
        document.getElementById("providerBadge").textContent = data.provider + " / " + data.model;

        if (data.audio_base64) {
          setState("speaking", "AI gapirmoqda...");
          const src = "data:" + (data.audio_mime || "audio/wav") + ";base64," + data.audio_base64;
          currentAudio = new Audio(src);
          currentAudio.onended = () => {
            setState("", "Tayyor");
            if (autoContinue) {
              setTimeout(() => { if (!isRecording) startRecording(); }, 350);
            }
          };
          currentAudio.onerror = () => {
            setState("", "Audio ijro etilmadi");
          };
          await currentAudio.play();
        } else if ("speechSynthesis" in window) {
          setState("speaking", "AI gapirmoqda...");
          const utter = new SpeechSynthesisUtterance(data.reply);
          utter.onend = () => {
            setState("", "Tayyor");
            if (autoContinue) {
              setTimeout(() => { if (!isRecording) startRecording(); }, 350);
            }
          };
          window.speechSynthesis.speak(utter);
        } else {
          setState("", "Javob tayyor");
        }
      } catch (err) {
        appendLog("msg-err", "Tarmoq xatosi: ", err.message || String(err));
        setState("", "Ulanish xatosi");
      }
    }

    function endCall() {
      stopRecording();
      stopCurrentAudio();
      if (tg) {
        tg.close();
      } else {
        setState("", "Qo'ng'iroq tugatildi");
      }
    }
  </script>
</body>
</html>
"""
