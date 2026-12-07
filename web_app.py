import asyncio
import base64
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import edge_tts
import requests
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
AUDIO_CACHE_DIR = BASE_DIR / "audio_cache"
CONFIG_FILE = BASE_DIR / "agent_config.json"

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_MODEL = "llama3.2:3b"
EXIT_PHRASES = {
    "tata",
    "goodbye",
    "bye",
    "bye bye",
    "good bye",
    "अलविदा",
    "बाय",
    "ठीक है बाय",
    "नमस्ते अलविदा",
}

NEURAL_VOICES = [
    {
        "name": "hi-IN-SwaraNeural",
        "label": "Swara Neural (Hindi + English Female)",
        "gender": "Female",
        "culture": "hi-IN",
        "engine": "edge",
    },
    {
        "name": "en-IN-NeerjaNeural",
        "label": "Neerja Neural (Indian English Female)",
        "gender": "Female",
        "culture": "en-IN",
        "engine": "edge",
    },
    {
        "name": "en-US-JennyNeural",
        "label": "Jenny Neural (US English Female)",
        "gender": "Female",
        "culture": "en-US",
        "engine": "edge",
    },
    {
        "name": "hi-IN-MadhurNeural",
        "label": "Madhur Neural (Hindi Male)",
        "gender": "Male",
        "culture": "hi-IN",
        "engine": "edge",
    },
]

DEFAULT_CONFIG = {
    "agent_name": "Ana",
    "speaking_from": "IIST",
    "language": "auto",
    "task_purpose": (
        "Inform parents about their child's low attendance in college "
        "and speak with them politely regarding this."
    ),
    "talking_points": [
        "Inform parents that the student has low attendance in college",
        "Ask if they are available to discuss attendance and next steps",
        "Listen carefully and answer parents' questions politely",
    ],
    "opening_line": (
        "Hello! I am Ana, an AI voice assistant from IIST. "
        "Dear parents, this is to inform you that your child has low "
        "attendance in college. May I speak with you regarding this?"
    ),
    "tone": "Friendly, polite, natural, and conversational",
    "extra_instructions": (
        "Keep your answers short and conversational. "
        "Do not use markdown, bullet points, or complicated formatting. "
        "Never repeat the initial greeting unnecessarily."
    ),
    "model": DEFAULT_MODEL,
    "tts_voice": "auto",
    "tts_rate": 0,
}


class AgentConfig(BaseModel):
    agent_name: str = Field(default="Ana", min_length=1, max_length=80)
    speaking_from: str = Field(default="", max_length=200)
    language: str = Field(default="auto", max_length=20)
    task_purpose: str = Field(default="", max_length=1000)
    talking_points: List[str] = Field(default_factory=list)
    opening_line: str = Field(default="", max_length=1000)
    tone: str = Field(
        default="Friendly, polite, natural, and conversational", max_length=200
    )
    extra_instructions: str = Field(default="", max_length=2000)
    model: str = Field(default=DEFAULT_MODEL, max_length=100)
    tts_voice: str = Field(default="auto", max_length=120)
    tts_rate: int = Field(default=0, ge=-5, le=5)


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    speak: bool = True


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


class RuntimeState:
    """Holds shared Whisper model, active config, and conversation history."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.whisper_lock = threading.Lock()
        self.whisper_model: Optional[WhisperModel] = None
        self.whisper_status: str = "loading"
        self.whisper_error: Optional[str] = None
        self.config: AgentConfig = load_saved_config()
        self.session_id: str = str(uuid.uuid4())
        self.messages: List[dict] = [
            {"role": "system", "content": build_system_prompt(self.config)}
        ]
        self.ended: bool = False


HINGLISH_MARKERS = {
    "namaste",
    "haan",
    "nahi",
    "kya",
    "kaise",
    "aap",
    "aapke",
    "aapka",
    "main",
    "bol",
    "rahi",
    "hoon",
    "hai",
    "hain",
    "baat",
    "kar",
    "sakte",
    "sakti",
    "theek",
    "acha",
    "achha",
    "batao",
    "bataiye",
    "samajh",
    "matlab",
    "abhi",
    "thoda",
    "thodi",
    "zyada",
    "kam",
    "kal",
    "aaj",
    "shukriya",
    "dhanyavaad",
}


def has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def needs_indian_hindi_voice(text: str, language: str) -> bool:
    if has_devanagari(text) or language in {"hi", "hinglish"}:
        return True
    words = set(re.findall(r"[a-zA-Z]+", (text or "").lower()))
    return len(words & HINGLISH_MARKERS) >= 2


def load_saved_config() -> AgentConfig:
    if CONFIG_FILE.exists():
        try:
            raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            merged = {**DEFAULT_CONFIG, **raw}
            if not str(merged.get("agent_name", "")).strip():
                merged["agent_name"] = "Ana"
            return AgentConfig(**merged)
        except Exception:
            pass
    return AgentConfig(**DEFAULT_CONFIG)


def save_config(cfg: AgentConfig) -> None:
    if not cfg.agent_name.strip():
        cfg.agent_name = "Ana"
    CONFIG_FILE.write_text(
        json.dumps(cfg.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def get_language_instruction(lang: str) -> str:
    if lang in {"hi", "hinglish"}:
        return (
            "Language requirement: Speak and reply in natural, friendly everyday "
            "Hinglish (simple conversational Hindi + English mix written in easy "
            "Roman script, e.g., 'Namaste! Aapke child ki attendance thodi kam hai, "
            "kya hum is baare mein baat kar sakte hain?'). Avoid heavy or formal "
            "shuddh Hindi words. Keep it natural like how people speak in India."
        )
    if lang == "en":
        return (
            "Language requirement: Speak and reply ONLY in natural, polite "
            "conversational English."
        )
    return (
        "Language requirement: You are fluent in both English and Hinglish "
        "(friendly Hindi + English mix). Match the caller's language automatically: "
        "if the user speaks or writes in Hindi or Hinglish, reply in casual, "
        "easy-to-understand Hinglish (Roman script, avoiding heavy bookish Hindi); "
        "if the user speaks or writes in English, reply in English."
    )


def build_system_prompt(cfg: AgentConfig) -> str:
    name = cfg.agent_name.strip() or "Ana"
    place = cfg.speaking_from.strip()
    purpose = cfg.task_purpose.strip()
    points = [p.strip() for p in cfg.talking_points if p.strip()]
    extra = cfg.extra_instructions.strip()
    tone = cfg.tone.strip() or "Friendly, polite, natural, and conversational"
    lang = (cfg.language or "auto").strip().lower()

    lines = [f"Your name is {name}."]
    if place:
        lines.append(f"You are speaking from {place}.")
    lines.append("You are an AI voice assistant speaking on a live call.")
    lines.append(get_language_instruction(lang))

    if purpose:
        lines.append("")
        lines.append("Your main task and goal:")
        lines.append(purpose)

    if points:
        lines.append("")
        lines.append("Key topics and talking points you should cover:")
        for idx, pt in enumerate(points, start=1):
            lines.append(f"{idx}. {pt}")

    if extra:
        lines.append("")
        lines.append("Additional user instructions and context:")
        lines.append(extra)

    lines.extend(
        [
            "",
            "Voice conversation rules:",
            f"- Tone: {tone}.",
            "- Speak naturally and politely.",
            "- Keep your answers short, clear, and conversational for spoken playback.",
            "- Respond directly according to the user's previous messages.",
            "- Do not use markdown, bullet lists, emojis, or complicated formatting.",
            "- Never repeat the initial greeting unnecessarily.",
        ]
    )
    return "\n".join(lines)


def build_default_opening(cfg: AgentConfig) -> str:
    if cfg.opening_line.strip():
        return cfg.opening_line.strip()
    name = cfg.agent_name.strip() or "Ana"
    place = cfg.speaking_from.strip()
    purpose = cfg.task_purpose.strip()
    lang = (cfg.language or "auto").strip().lower()

    if lang in {"hi", "hinglish"}:
        intro = f"Hello! Main {name} bol rahi hoon"
        if place:
            intro += f" {place} se"
        intro += "."
        if purpose:
            return f"{intro} {purpose} Kya abhi baat karne ka sahi time hai?"
        return f"{intro} Bataiye, main aapki kya help kar sakti hoon?"

    intro = f"Hello! I am {name}, an AI voice assistant"
    if place:
        intro += f" from {place}"
    intro += "."
    if purpose:
        return f"{intro} {purpose} May I speak with you regarding this?"
    return f"{intro} How can I help you today?"


def load_whisper_background(state: RuntimeState) -> None:
    with state.whisper_lock:
        if state.whisper_model is not None:
            return
        try:
            state.whisper_status = "loading"
            model = WhisperModel("base", device="cpu", compute_type="int8")
            state.whisper_model = model
            state.whisper_status = "ready"
            state.whisper_error = None
        except Exception as exc:
            state.whisper_status = "error"
            state.whisper_error = str(exc)


def ensure_whisper(state: RuntimeState) -> WhisperModel:
    if state.whisper_model is None:
        load_whisper_background(state)
    if state.whisper_model is None:
        raise RuntimeError(
            state.whisper_error or "Whisper speech-to-text model failed to load."
        )
    return state.whisper_model


def list_installed_sapi_voices() -> List[dict]:
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.GetInstalledVoices() | Where-Object { $_.Enabled } | "
        "ForEach-Object { [PSCustomObject]@{ "
        "name = $_.VoiceInfo.Name; "
        "gender = $_.VoiceInfo.Gender.ToString(); "
        "culture = $_.VoiceInfo.Culture.Name; "
        "engine = 'sapi' } } | ConvertTo-Json -Compress; "
        "$s.Dispose()"
    )
    try:
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return []
        parsed = json.loads(res.stdout.strip())
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return []
        for item in parsed:
            item["label"] = f"{item.get('name', '')} (Offline {item.get('gender', '')})"
        return parsed
    except Exception:
        return []


def cleanup_old_audio(max_age_seconds: int = 1800) -> None:
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for item in AUDIO_CACHE_DIR.iterdir():
        if item.is_file() and (now - item.stat().st_mtime) > max_age_seconds:
            try:
                item.unlink()
            except OSError:
                pass


def synthesize_sapi_wav(text: str, voice_pref: str = "auto", rate: int = 0) -> str:
    """Synthesizes English speech offline using Windows System.Speech."""
    cleanup_old_audio()
    filename = f"ana_{uuid.uuid4().hex}.wav"
    out_path = AUDIO_CACHE_DIR / filename

    encoded_text = base64.b64encode(text.encode("utf-16le")).decode("ascii")
    encoded_path = base64.b64encode(str(out_path).encode("utf-16le")).decode("ascii")
    encoded_voice = base64.b64encode(voice_pref.encode("utf-16le")).decode("ascii")

    ps_script = f"""
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Speech

    $text = [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('{encoded_text}'))
    $outPath = [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('{encoded_path}'))
    $voicePref = [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('{encoded_voice}'))

    $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $speaker.Volume = 100
    $speaker.Rate = {int(rate)}

    $voices = $speaker.GetInstalledVoices() | Where-Object {{ $_.Enabled }}
    $selected = $null

    if ($voicePref -and $voicePref -ne 'auto') {{
        $selected = $voices | Where-Object {{ $_.VoiceInfo.Name -eq $voicePref }} | Select-Object -First 1
    }}

    if (-not $selected) {{
        $selected = $voices | Where-Object {{ $_.VoiceInfo.Gender.ToString() -eq 'Female' }} | Select-Object -First 1
    }}

    if (-not $selected) {{
        $selected = $voices | Where-Object {{ $_.VoiceInfo.Name -match 'Zira|Aria|Jenny' }} | Select-Object -First 1
    }}

    if (-not $selected) {{
        $selected = $voices | Select-Object -First 1
    }}

    if ($selected) {{
        $speaker.SelectVoice($selected.VoiceInfo.Name)
    }}

    $speaker.SetOutputToWaveFile($outPath)
    $speaker.Speak($text)
    $speaker.SetOutputToDefaultAudioDevice()
    $speaker.Dispose()
    """

    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0 or not out_path.exists() or out_path.stat().st_size <= 64:
        raise RuntimeError(result.stderr.strip() or "Failed to synthesize SAPI speech.")
    return filename


def synthesize_edge_mp3(
    text: str, voice_name: str, rate: int = 0
) -> str:
    """Synthesizes natural Hindi/English neural speech to MP3 using edge-tts."""
    cleanup_old_audio()
    filename = f"ana_{uuid.uuid4().hex}.mp3"
    out_path = AUDIO_CACHE_DIR / filename

    pct = int(rate) * 10
    rate_str = f"+{pct}%" if pct >= 0 else f"{pct}%"

    async def _run() -> None:
        comm = edge_tts.Communicate(text=text, voice=voice_name, rate=rate_str)
        await comm.save(str(out_path))

    asyncio.run(_run())
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError("Edge TTS returned empty audio.")
    return filename


def synthesize_tts_audio(
    text: str, voice_pref: str = "auto", rate: int = 0, language: str = "auto"
) -> Optional[str]:
    """Selects best Hindi/English voice (neural Edge TTS with SAPI5 fallback)."""
    is_hindi_text = has_devanagari(text)
    neural_names = {v["name"] for v in NEURAL_VOICES}

    if voice_pref in neural_names:
        try:
            return synthesize_edge_mp3(text, voice_pref, rate)
        except Exception:
            if not is_hindi_text:
                return synthesize_sapi_wav(text, "auto", rate)
            return None

    if voice_pref != "auto" and voice_pref not in neural_names:
        if not is_hindi_text:
            return synthesize_sapi_wav(text, voice_pref, rate)
        # Offline English SAPI voices cannot speak Devanagari; switch to Hindi neural voice
        try:
            return synthesize_edge_mp3(text, "hi-IN-SwaraNeural", rate)
        except Exception:
            return None

    # Auto mode: pick SwaraNeural for Hinglish/Hindi, NeerjaNeural for English
    target_neural = (
        "hi-IN-SwaraNeural"
        if needs_indian_hindi_voice(text, language)
        else "en-IN-NeerjaNeural"
    )
    try:
        return synthesize_edge_mp3(text, target_neural, rate)
    except Exception:
        if not is_hindi_text:
            try:
                return synthesize_sapi_wav(text, "auto", rate)
            except Exception:
                return None
        return None


def call_ollama(messages: List[dict], model_name: str) -> str:
    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": model_name or DEFAULT_MODEL,
            "messages": messages,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    return data["message"]["content"].strip()


def fetch_ollama_models() -> tuple[bool, List[str]]:
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=3)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", []) if "name" in m]
        return True, models
    except Exception:
        return False, []


state = RuntimeState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=load_whisper_background, args=(state,), daemon=True).start()
    yield


app = FastAPI(title="Ana Voice Agent Studio", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict:
    ollama_ok, ollama_models = await asyncio.to_thread(fetch_ollama_models)
    sapi_voices = await asyncio.to_thread(list_installed_sapi_voices)
    all_voices = list(NEURAL_VOICES) + sapi_voices
    return {
        "ollama_connected": ollama_ok,
        "ollama_models": ollama_models,
        "whisper_status": state.whisper_status,
        "whisper_error": state.whisper_error,
        "tts_voices": all_voices,
    }


@app.get("/api/config")
async def get_config() -> dict:
    with state.lock:
        return {
            "config": state.config.model_dump(),
            "system_prompt": build_system_prompt(state.config),
            "session_id": state.session_id,
            "messages": [m for m in state.messages if m["role"] != "system"],
        }


@app.post("/api/config")
async def update_config(cfg: AgentConfig) -> dict:
    if not cfg.agent_name.strip():
        cfg.agent_name = "Ana"
    save_config(cfg)
    system_prompt = build_system_prompt(cfg)
    with state.lock:
        state.config = cfg
        if state.messages and state.messages[0]["role"] == "system":
            state.messages[0]["content"] = system_prompt
        else:
            state.messages.insert(0, {"role": "system", "content": system_prompt})
    return {
        "saved": True,
        "config": cfg.model_dump(),
        "system_prompt": system_prompt,
    }


@app.post("/api/session/start")
async def start_session(cfg: Optional[AgentConfig] = None) -> dict:
    if cfg is not None:
        if not cfg.agent_name.strip():
            cfg.agent_name = "Ana"
        save_config(cfg)
        with state.lock:
            state.config = cfg

    with state.lock:
        active_cfg = state.config
        system_prompt = build_system_prompt(active_cfg)
        greeting = build_default_opening(active_cfg)
        state.session_id = str(uuid.uuid4())
        state.ended = False
        state.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "assistant", "content": greeting},
        ]
        voice_pref = active_cfg.tts_voice
        rate = active_cfg.tts_rate
        lang = active_cfg.language
        visible_messages = [m for m in state.messages if m["role"] != "system"]

    audio_name = await asyncio.to_thread(
        synthesize_tts_audio, greeting, voice_pref, rate, lang
    )
    audio_url = f"/api/audio/{audio_name}" if audio_name else None

    return {
        "session_id": state.session_id,
        "greeting_text": greeting,
        "audio_url": audio_url,
        "system_prompt": system_prompt,
        "messages": visible_messages,
    }


@app.post("/api/session/reset")
async def reset_session() -> dict:
    with state.lock:
        system_prompt = build_system_prompt(state.config)
        state.session_id = str(uuid.uuid4())
        state.ended = False
        state.messages = [{"role": "system", "content": system_prompt}]
    return {"reset": True, "session_id": state.session_id}


def _process_user_turn(user_text: str, should_speak: bool) -> dict:
    cleaned = user_text.strip()
    if not cleaned:
        return {
            "user_text": "",
            "assistant_text": "",
            "audio_url": None,
            "ended": False,
        }

    with state.lock:
        cfg = state.config
        if not state.messages:
            state.messages = [{"role": "system", "content": build_system_prompt(cfg)}]
        model_name = cfg.model or DEFAULT_MODEL
        voice_pref = cfg.tts_voice
        rate = cfg.tts_rate
        lang = cfg.language

        is_exit = cleaned.lower().strip(" .!?।") in EXIT_PHRASES
        if is_exit:
            if needs_indian_hindi_voice(cleaned, lang):
                answer = "Thank you! Aapka din achha rahe. Goodbye!"
            else:
                answer = "Goodbye! Have a nice day."
            state.messages.append({"role": "user", "content": cleaned})
            state.messages.append({"role": "assistant", "content": answer})
            state.ended = True
            audio_url = None
            if should_speak:
                audio_name = synthesize_tts_audio(answer, voice_pref, rate, lang)
                audio_url = f"/api/audio/{audio_name}" if audio_name else None
            return {
                "user_text": cleaned,
                "assistant_text": answer,
                "audio_url": audio_url,
                "ended": True,
            }

        state.messages.append({"role": "user", "content": cleaned})
        messages_snapshot = list(state.messages)

    try:
        answer = call_ollama(messages_snapshot, model_name)
    except requests.exceptions.RequestException as exc:
        with state.lock:
            if state.messages and state.messages[-1]["role"] == "user":
                state.messages.pop()
        raise HTTPException(
            status_code=503,
            detail=f"Unable to reach Ollama at {OLLAMA_CHAT_URL}: {exc}",
        ) from exc
    except (KeyError, ValueError) as exc:
        with state.lock:
            if state.messages and state.messages[-1]["role"] == "user":
                state.messages.pop()
        raise HTTPException(
            status_code=502, detail=f"Unexpected Ollama response format: {exc}"
        ) from exc

    with state.lock:
        state.messages.append({"role": "assistant", "content": answer})

    audio_url = None
    if should_speak and answer:
        audio_name = synthesize_tts_audio(answer, voice_pref, rate, lang)
        audio_url = f"/api/audio/{audio_name}" if audio_name else None

    return {
        "user_text": cleaned,
        "assistant_text": answer,
        "audio_url": audio_url,
        "ended": False,
    }


@app.post("/api/chat")
async def chat_turn(payload: ChatRequest) -> dict:
    return await asyncio.to_thread(_process_user_turn, payload.text, payload.speak)


@app.post("/api/voice-turn")
async def voice_turn(audio: UploadFile = File(...), speak: bool = True) -> dict:
    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")

    suffix = Path(audio.filename or "recording.wav").suffix or ".wav"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            temp_path = tmp.name

        with state.lock:
            lang = state.config.language

        def transcribe_and_reply() -> dict:
            whisper = ensure_whisper(state)
            kwargs = {"beam_size": 5}
            if lang == "hi":
                kwargs["language"] = "hi"
                kwargs["initial_prompt"] = "नमस्ते, मैं हिंदी में बात कर रहा हूँ।"
            elif lang == "hinglish":
                kwargs["initial_prompt"] = "Hello, main Hinglish mein baat kar raha hoon."
            elif lang == "en":
                kwargs["language"] = "en"

            segments, _info = whisper.transcribe(temp_path, **kwargs)
            transcript = " ".join(seg.text for seg in segments).strip()
            if not transcript:
                return {
                    "user_text": "",
                    "assistant_text": "",
                    "audio_url": None,
                    "ended": False,
                }
            return _process_user_turn(transcript, speak)

        return await asyncio.to_thread(transcribe_and_reply)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


@app.post("/api/tts")
async def generate_tts(payload: TTSRequest) -> dict:
    with state.lock:
        voice_pref = state.config.tts_voice
        rate = state.config.tts_rate
        lang = state.config.language
    audio_name = await asyncio.to_thread(
        synthesize_tts_audio, payload.text, voice_pref, rate, lang
    )
    return {"audio_url": f"/api/audio/{audio_name}" if audio_name else None}


@app.get("/api/audio/{filename}")
async def serve_audio(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = AUDIO_CACHE_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    media_type = "audio/mpeg" if target.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(path=str(target), media_type=media_type)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
