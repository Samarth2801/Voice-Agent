#!/usr/bin/env python3
"""
Ana & FormBharo Voice Agent Studio (FastAPI Web UI).

Features:
- Supports BOTH ultra-low-latency Groq (whisper-large-v3-turbo + openai/gpt-oss-20b)
  and local Ollama + Faster-Whisper fallback.
- Full FormBharo hybrid workflow (arXiv:2608.06027v1):
    EXTRACT LLM -> deterministic FormStateManager validation/branching -> REPLY LLM
- Live "How Much" FormBharo task progress & field tracker API for the Web UI.
- 100% RAM TTS synthesis (`io.BytesIO` served directly from memory — ZERO .mp3/.wav files saved).
- Saves complete conversation transcripts, latency metrics, and validated form_state
  in UTF-8 JSON (`conversations/conversation_<timestamp>.json`).
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
import uuid
from typing import Any, List, Optional

from dotenv import load_dotenv
import edge_tts
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import BaseModel, Field
import requests
import uvicorn

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None  # type: ignore[assignment,misc]

from local_voice_agent import (
    ConversationRecorder,
    DEFAULT_CONVERSATIONS_DIR,
    DEFAULT_GROQ_LLM_MODEL,
    DEFAULT_GROQ_STT_MODEL,
    FormSchema,
    FormStateManager,
    build_formbharo_armman_schema,
    clean_spoken_text,
    generate_persona_setup,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CONFIG_FILE = BASE_DIR / "agent_config.json"

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
MAX_MEMORY_AUDIO_ITEMS = 32

EXIT_PHRASES = {
    "tata",
    "goodbye",
    "bye",
    "bye bye",
    "good bye",
    "stop",
    "exit",
    "quit",
    "अलविदा",
    "बाय",
    "ठीक है बाय",
    "नमस्ते अलविदा",
}

NEURAL_VOICES = [
    {
        "name": "hi-IN-SwaraNeural",
        "label": "Swara Neural (Hindi + Hinglish Female)",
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

HINGLISH_MARKERS = {
    "namaste", "haan", "nahi", "kya", "kaise", "aap", "aapke", "aapka",
    "main", "bol", "rahi", "hoon", "hai", "hain", "baat", "kar", "sakte",
    "sakti", "theek", "acha", "achha", "batao", "bataiye", "samajh",
    "matlab", "abhi", "thoda", "thodi", "zyada", "kam", "kal", "aaj",
    "shukriya", "dhanyavaad", "garbhvati", "zila", "naam", "mahine",
}


def has_groq_key() -> bool:
    key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(key and key != "your_groq_api_key_here")


DEFAULT_CONFIG = {
    "agent_name": "Ana",
    "speaking_from": "ARMMAN Maternal Health",
    "preset": "formbharo",
    "mode": "formbharo",
    "language": "hinglish",
    "task_purpose": (
        "FormBharo: Conduct a friendly Hindi/Hinglish voice call to fill the 12-field "
        "ARMMAN maternal and child health enrollment form one question at a time."
    ),
    "talking_points": [
        "Full Name & Anganwadi / Clinic Name",
        "District (Kamrup Metropolitan, Gaya, Leh, Mayurbhanj, Dakshina Kannada)",
        "Pregnancy Status -> Gestational Age OR Child's Name & Date of Birth",
        "Clinic Phone & WhatsApp Number + Aadhaar Last 4 Digits (optional)",
    ],
    "opening_line": build_formbharo_armman_schema().opening_greeting,
    "tone": "Friendly, polite, natural, and conversational",
    "extra_instructions": (
        "Ask one clear question at a time. Never use markdown, bullet points, or emojis."
    ),
    "provider": "groq" if has_groq_key() else "ollama",
    "model": DEFAULT_GROQ_LLM_MODEL if has_groq_key() else DEFAULT_OLLAMA_MODEL,
    "tts_voice": "auto",
    "tts_rate": 0,
}


class AgentConfig(BaseModel):
    agent_name: str = Field(default="Ana", min_length=1, max_length=80)
    speaking_from: str = Field(default="", max_length=200)
    preset: str = Field(default="formbharo", max_length=40)
    mode: str = Field(default="formbharo", max_length=40)
    language: str = Field(default="auto", max_length=20)
    task_purpose: str = Field(default="", max_length=1500)
    talking_points: List[str] = Field(default_factory=list)
    opening_line: str = Field(default="", max_length=1000)
    tone: str = Field(default="Friendly, polite, natural, and conversational", max_length=200)
    extra_instructions: str = Field(default="", max_length=2000)
    provider: str = Field(default="auto", max_length=20)
    model: str = Field(default=DEFAULT_GROQ_LLM_MODEL, max_length=100)
    tts_voice: str = Field(default="auto", max_length=120)
    tts_rate: int = Field(default=0, ge=-5, le=5)


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    speak: bool = True


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


class InMemoryAudioStore:
    """Bounded RAM-only audio cache so zero .mp3/.wav files are written to disk."""

    def __init__(self, max_items: int = MAX_MEMORY_AUDIO_ITEMS) -> None:
        self._max_items = max_items
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[bytes, str]] = OrderedDict()

    def put(self, audio_bytes: bytes, media_type: str, ext: str) -> str:
        audio_id = f"mem_{uuid.uuid4().hex}.{ext}"
        with self._lock:
            self._store[audio_id] = (audio_bytes, media_type)
            self._store.move_to_end(audio_id)
            while len(self._store) > self._max_items:
                self._store.popitem(last=False)
        return audio_id

    def get(self, audio_id: str) -> tuple[bytes, str] | None:
        with self._lock:
            item = self._store.get(audio_id)
            if item is not None:
                self._store.move_to_end(audio_id)
            return item


class RuntimeState:
    """Shared studio configuration, FormBharo state manager, recorder, and STT handles."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.whisper_lock = threading.Lock()
        self.whisper_model: Any = None
        self.whisper_status: str = "groq-ready" if has_groq_key() else ("loading" if WhisperModel else "unavailable")
        self.whisper_error: Optional[str] = None
        self.audio_store = InMemoryAudioStore()

        self.config: AgentConfig = load_saved_config()
        self.session_id: str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.messages: List[dict] = [
            {"role": "system", "content": build_system_prompt(self.config)}
        ]
        self.ended: bool = False
        self.form_schema: Optional[FormSchema] = None
        self.form_manager: Optional[FormStateManager] = None
        self.recorder: Optional[ConversationRecorder] = None
        self.last_metrics: dict[str, float] = {}
        self.last_capture_events: list[str] = []

        self._init_form_for_config(self.config)

    def _init_form_for_config(self, cfg: AgentConfig) -> None:
        if cfg.preset == "formbharo" or cfg.mode == "formbharo":
            self.form_schema = build_formbharo_armman_schema()
            self.form_manager = FormStateManager(self.form_schema)
        else:
            self.form_schema = None
            self.form_manager = None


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
            "Hinglish or simple Hindi. Keep sentences short and natural for voice."
        )
    if lang == "en":
        return "Language requirement: Speak and reply ONLY in natural, polite conversational English."
    return (
        "Language requirement: Match the caller's language automatically — reply in "
        "friendly Hinglish if they speak Hindi/Hinglish, or English if they speak English."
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
    if cfg.mode in {"formbharo", "form"} or cfg.preset == "formbharo":
        lines.append(
            "You run the FormBharo hybrid pipeline: EXTRACT LLM -> Rule-Based Validation & Branching -> REPLY LLM."
        )
    else:
        lines.append("You are an AI voice assistant speaking on a live call.")
    lines.append(get_language_instruction(lang))

    if purpose:
        lines.extend(["", "Your main task and goal:", purpose])
    if points:
        lines.extend(["", "Fields / Talking points to cover:"])
        for idx, pt in enumerate(points, start=1):
            lines.append(f"{idx}. {pt}")
    if extra:
        lines.extend(["", "Additional instructions:", extra])

    lines.extend(
        [
            "",
            "Voice conversation rules:",
            f"- Tone: {tone}.",
            "- Keep replies to 1-2 short spoken sentences.",
            "- Never use markdown, bullet lists, or emojis.",
        ]
    )
    return "\n".join(lines)


def build_default_opening(cfg: AgentConfig, schema: FormSchema | None = None) -> str:
    if cfg.opening_line.strip():
        return cfg.opening_line.strip()
    if schema is not None:
        return schema.opening_greeting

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


def resolve_provider(cfg: AgentConfig) -> str:
    prov = (cfg.provider or "auto").strip().lower()
    if prov == "groq" and has_groq_key():
        return "groq"
    if prov == "ollama":
        return "ollama"
    return "groq" if has_groq_key() else "ollama"


def build_form_progress(
    schema: FormSchema | None,
    manager: FormStateManager | None,
    turns_count: int = 0,
    last_events: list[str] | None = None,
) -> dict[str, Any]:
    """Build live 'how much completed' progress + per-field state payload for the UI."""
    if schema is None or manager is None:
        return {
            "enabled": False,
            "title": "Conversational Voice Mode",
            "total_schema_fields": 0,
            "active_total": 0,
            "captured_count": 0,
            "skipped_user_count": 0,
            "skipped_inactive_count": 0,
            "remaining_count": 0,
            "percent": 0,
            "retries_total": 0,
            "active_field": None,
            "active_field_label": None,
            "outcome": "chat",
            "turns_count": turns_count,
            "last_events": last_events or [],
            "fields": [],
        }

    field_items: list[dict[str, Any]] = []
    captured_count = 0
    skipped_user_count = 0
    skipped_inactive_count = 0
    remaining_count = 0
    retries_total = sum(manager.retries.values())

    for idx, f in enumerate(schema.fields, start=1):
        status = manager.statuses.get(f.name, "pending")
        if status == "captured":
            captured_count += 1
        elif status in ("skipped_by_user", "skipped_max_retries"):
            skipped_user_count += 1
        elif status == "skipped_inactive":
            skipped_inactive_count += 1
        else:
            remaining_count += 1

        ui_status = status
        if status == "pending" and manager.current_field_name == f.name:
            ui_status = "active"

        field_items.append(
            {
                "index": idx,
                "name": f.name,
                "label": f.label,
                "field_type": f.field_type,
                "status": ui_status,
                "raw_status": status,
                "value": manager.values.get(f.name),
                "retries": manager.retries.get(f.name, 0),
                "max_retries": f.max_retries,
                "on_fail": f.on_fail,
                "condition": f.condition,
                "question_prompt": f.question_prompt,
            }
        )

    active_total = max(1, len(schema.fields) - skipped_inactive_count)
    resolved_count = captured_count + skipped_user_count
    percent = 100 if manager.outcome == "completed" else min(100, round((resolved_count / active_total) * 100))
    active_label = None
    if manager.current_field_name:
        for f in schema.fields:
            if f.name == manager.current_field_name:
                active_label = f.label
                break

    return {
        "enabled": True,
        "title": schema.title,
        "total_schema_fields": len(schema.fields),
        "active_total": active_total,
        "captured_count": captured_count,
        "skipped_user_count": skipped_user_count,
        "skipped_inactive_count": skipped_inactive_count,
        "remaining_count": remaining_count,
        "percent": percent,
        "retries_total": retries_total,
        "active_field": manager.current_field_name,
        "active_field_label": active_label,
        "outcome": manager.outcome,
        "turns_count": turns_count,
        "last_events": last_events or [],
        "fields": field_items,
    }


def load_whisper_background(state_obj: RuntimeState) -> None:
    if WhisperModel is None:
        return
    with state_obj.whisper_lock:
        if state_obj.whisper_model is not None:
            return
        try:
            state_obj.whisper_status = "loading"
            model = WhisperModel("base", device="cpu", compute_type="int8")
            state_obj.whisper_model = model
            state_obj.whisper_status = "ready"
            state_obj.whisper_error = None
        except Exception as exc:
            state_obj.whisper_status = "error"
            state_obj.whisper_error = str(exc)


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
            timeout=10,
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


def synthesize_edge_mp3_bytes(text: str, voice_name: str, rate: int = 0) -> bytes:
    """Synthesize neural speech strictly in RAM via io.BytesIO (zero MP3 files on disk)."""
    pct = int(rate) * 10
    rate_str = f"+{pct}%" if pct >= 0 else f"{pct}%"

    async def _run() -> bytes:
        buf = io.BytesIO()
        comm = edge_tts.Communicate(text=clean_spoken_text(text), voice=voice_name, rate=rate_str)
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    audio_bytes = asyncio.run(_run())
    if not audio_bytes:
        raise RuntimeError("Edge TTS returned empty audio.")
    return audio_bytes


def synthesize_tts_in_memory(
    audio_store: InMemoryAudioStore,
    text: str,
    voice_pref: str = "auto",
    rate: int = 0,
    language: str = "auto",
) -> Optional[str]:
    """Synthesize TTS in RAM and return an in-memory `/api/audio/<id>` URL (zero disk audio)."""
    cleaned = clean_spoken_text(text)
    if not cleaned:
        return None

    neural_names = {v["name"] for v in NEURAL_VOICES}
    if voice_pref in neural_names:
        target_voice = voice_pref
    else:
        target_voice = (
            "hi-IN-SwaraNeural"
            if needs_indian_hindi_voice(cleaned, language)
            else "en-IN-NeerjaNeural"
        )

    try:
        mp3_bytes = synthesize_edge_mp3_bytes(cleaned, target_voice, rate)
        audio_id = audio_store.put(mp3_bytes, "audio/mpeg", "mp3")
        return f"/api/audio/{audio_id}"
    except Exception:
        return None


def call_llm_chat(
    messages: List[dict],
    cfg: AgentConfig,
    json_mode: bool = False,
    max_tokens: int = 350,
    temperature: float = 0.2,
) -> str:
    provider = resolve_provider(cfg)
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        client = Groq(api_key=api_key)
        model_name = cfg.model if ("/" in cfg.model or "llama" in cfg.model or "mixtral" in cfg.model or "gemma" in cfg.model or "gpt-oss" in cfg.model) else DEFAULT_GROQ_LLM_MODEL
        if ":" in model_name:
            model_name = DEFAULT_GROQ_LLM_MODEL
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }
        if "gpt-oss" in model_name:
            kwargs["reasoning_effort"] = "low"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()

    model_name = cfg.model if ":" in cfg.model else DEFAULT_OLLAMA_MODEL
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if json_mode:
        payload["format"] = "json"
    response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def fetch_ollama_models() -> tuple[bool, List[str]]:
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=2)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", []) if "name" in m]
        return True, models
    except Exception:
        return False, []


def _run_formbharo_turn(
    cfg: AgentConfig,
    schema: FormSchema,
    manager: FormStateManager,
    history: list[dict[str, str]],
) -> tuple[str, bool, str, list[str], float]:
    """
    Execute FormBharo's hybrid EXTRACT -> Rule-Based Validation/Branching -> REPLY turn.
    Returns (assistant_reply, ended, outcome, events, llm_ms).
    """
    t0 = time.monotonic()
    pending = [
        f
        for f in schema.fields
        if manager.statuses.get(f.name) == "pending"
        and not manager._is_condition_definitely_false(f)
    ]
    field_lines: list[str] = []
    for f in pending:
        extra = ""
        if f.field_type == "categorical" and f.options:
            opts = ", ".join(f"{idx}={opt}" for idx, opt in enumerate(f.options))
            extra = f" | options(return integer index): [{opts}]"
        elif f.field_type == "boolean":
            extra = " | return JSON true or false"
        elif f.field_type == "date":
            extra = " | normalize to DD-MM-YYYY"
        elif f.field_type in ("phone", "digits"):
            extra = f" | return as a {f.exact_digits or 10}-digit JSON string preserving leading zeros"
        field_lines.append(f'- "{f.name}" ({f.field_type}): {f.label}{extra}')

    cur_field = manager.current_field_name or "none"
    lang_hint = "short natural Hindi/Hinglish (e.g. 'Theek hai.')" if schema.language == "hi" else "short natural English (e.g. 'Got it.')"
    extract_prompt = (
        "You are the EXTRACT module of a FormBharo voice form-filling agent.\n"
        f"Form: {schema.title}\n"
        f"Currently asked field: {cur_field}\n"
        "Pending fields:\n"
        + "\n".join(field_lines)
        + "\n\nExtract EVERY field answered in the caller's latest turn.\n"
        "Return ONLY a JSON object:\n"
        '- "extracted": object mapping field_name -> value (omit unanswered fields).\n'
        '- "skip_fields": array of optional field names the caller declined/does not know.\n'
        f'- "acknowledgement": a 1-3 word {lang_hint} receipt without repeating captured values (or "" if unclear).\n'
        "Never invent values."
    )

    extracted: dict[str, Any] = {}
    skip_fields: list[str] = []
    ack = ""
    try:
        raw_extract = call_llm_chat(
            [{"role": "system", "content": extract_prompt}, *history[-16:]],
            cfg,
            json_mode=True,
            max_tokens=320,
            temperature=0.0,
        )
        raw_extract = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_extract, flags=re.IGNORECASE)
        parsed = json.loads(raw_extract)
        if isinstance(parsed.get("extracted"), dict):
            extracted = parsed["extracted"]
        if isinstance(parsed.get("skip_fields"), list):
            skip_fields = [str(s) for s in parsed["skip_fields"]]
        ack = clean_spoken_text(str(parsed.get("acknowledgement", "")))
    except Exception:
        pass

    decision = manager.apply_extraction(extracted, skip_fields)

    events: list[str] = []
    for k, v in decision.captured_this_turn.items():
        events.append(f"Captured {k} = {v}")
    for k in decision.skipped_this_turn:
        events.append(f"Skipped {k}")
    if decision.action == "retry_field" and decision.target_field is not None:
        events.append(
            f"Retry {decision.target_field.name} ({manager.retries[decision.target_field.name]}/{decision.target_field.max_retries}): {decision.validation_error}"
        )

    if decision.action == "end_complete":
        reply = schema.completion_script
        ended = True
        outcome = "completed"
    elif decision.action == "end_incomplete":
        reply = schema.incomplete_script
        ended = True
        outcome = "incomplete"
    else:
        assert decision.target_field is not None
        target = decision.target_field
        is_hi = schema.language == "hi"
        lang_rule = (
            "Write strictly in natural, easy-to-speak Hindi/Hinglish."
            if is_hi
            else "Write strictly in natural, concise conversational English."
        )
        progress_line = f"\nInclude progress note briefly first: {decision.progress_note}" if decision.progress_note else ""
        retry_line = (
            f"\nPrevious attempt failed validation ({decision.validation_error}). Politely ask again and clarify."
            if decision.action == "retry_field"
            else ""
        )
        reply_prompt = (
            "You are the REPLY module of a FormBharo voice agent.\n"
            f"Target question to ask next (field '{target.name}'): {target.question_prompt}"
            f"{progress_line}{retry_line}\n\n"
            "STRICT RULES:\n"
            f"- {lang_rule}\n"
            "- Ask ONLY this single question in 1 short sentence.\n"
            "- Do NOT include any acknowledgement (like 'Okay', 'Got it', 'Theek hai').\n"
            "- Do NOT repeat or echo the caller's previous answer.\n"
            "- Plain text only: no markdown, no bullets, no emojis."
        )
        try:
            question_text = clean_spoken_text(
                call_llm_chat(
                    [{"role": "system", "content": reply_prompt}, *history[-6:]],
                    cfg,
                    json_mode=False,
                    max_tokens=160,
                    temperature=0.0,
                )
            )
        except Exception:
            question_text = target.question_prompt

        if not question_text:
            question_text = target.question_prompt

        if ack:
            if ack[-1] not in ".?!।":
                ack += "."
            reply = f"{ack} {question_text}"
        else:
            reply = question_text
        ended = False
        outcome = "in_progress"

    llm_ms = round((time.monotonic() - t0) * 1000.0, 1)
    return reply, ended, outcome, events, llm_ms


state = RuntimeState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=load_whisper_background, args=(state,), daemon=True).start()
    yield


app = FastAPI(title="Ana & FormBharo Voice Agent Studio", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict:
    ollama_ok, ollama_models = await asyncio.to_thread(fetch_ollama_models)
    sapi_voices = await asyncio.to_thread(list_installed_sapi_voices)
    all_voices = list(NEURAL_VOICES) + sapi_voices
    groq_ok = has_groq_key()
    groq_models = [DEFAULT_GROQ_LLM_MODEL, "llama-3.3-70b-versatile", "llama-3.1-8b-instant"] if groq_ok else []
    return {
        "groq_connected": groq_ok,
        "groq_models": groq_models,
        "ollama_connected": ollama_ok,
        "ollama_models": ollama_models,
        "whisper_status": "groq-ready" if groq_ok else state.whisper_status,
        "whisper_error": state.whisper_error,
        "tts_voices": all_voices,
        "storage_policy": "json_only_zero_mp3",
    }


def _session_payload_locked() -> dict:
    visible = [m for m in state.messages if m["role"] != "system"]
    return {
        "config": state.config.model_dump(),
        "system_prompt": build_system_prompt(state.config),
        "session_id": state.session_id,
        "ended": state.ended,
        "messages": visible,
        "form_progress": build_form_progress(
            state.form_schema,
            state.form_manager,
            turns_count=len(visible),
            last_events=state.last_capture_events,
        ),
        "json_path": str(state.recorder.output_path) if state.recorder else None,
        "last_metrics": dict(state.last_metrics),
    }


@app.get("/api/config")
async def get_config() -> dict:
    with state.lock:
        return _session_payload_locked()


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
    else:
        with state.lock:
            cfg = state.config

    # Determine schema if FormBharo preset OR dynamic form mode
    schema: Optional[FormSchema] = None
    mode = (cfg.mode or "auto").strip().lower()
    if cfg.preset == "formbharo" or mode == "formbharo":
        schema = build_formbharo_armman_schema()
        mode = "formbharo"
    elif mode in ("form", "auto") and has_groq_key() and cfg.task_purpose.strip():
        try:
            persona = await generate_persona_setup(
                api_key=os.getenv("GROQ_API_KEY", "").strip(),
                task_description=cfg.task_purpose.strip(),
                requested_mode="form" if mode == "form" else "auto",
            )
            if persona.form_schema is not None:
                schema = persona.form_schema
                mode = "form"
            else:
                mode = "chat"
        except Exception:
            if mode == "auto":
                mode = "chat"

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    system_prompt = build_system_prompt(cfg)
    greeting = build_default_opening(cfg, schema)
    form_mgr = FormStateManager(schema) if schema is not None else None

    json_path = DEFAULT_CONVERSATIONS_DIR / f"conversation_{session_id}.json"
    voice_label = (
        "hi-IN-SwaraNeural"
        if cfg.tts_voice == "auto" and needs_indian_hindi_voice(greeting, cfg.language)
        else ("en-IN-NeerjaNeural" if cfg.tts_voice == "auto" else cfg.tts_voice)
    )
    recorder = ConversationRecorder(
        output_path=json_path,
        session_id=session_id,
        task_description=cfg.task_purpose.strip() or (schema.title if schema else "Voice conversation"),
        system_instruction=system_prompt,
        checklist=([f.label for f in schema.fields] if schema else list(cfg.talking_points)),
        voice=voice_label,
        language=cfg.language,
        mode=mode,
        form_schema=schema.to_dict() if schema else None,
        stt_model=DEFAULT_GROQ_STT_MODEL if resolve_provider(cfg) == "groq" else "faster-whisper-base",
        llm_model=cfg.model,
    )
    if form_mgr is not None:
        recorder.update_form_state(form_mgr.snapshot())
    recorder.record_turn("assistant", greeting, turn_type="opening_greeting")
    await recorder.save_async()

    t_tts = time.monotonic()
    audio_url = await asyncio.to_thread(
        synthesize_tts_in_memory, state.audio_store, greeting, cfg.tts_voice, cfg.tts_rate, cfg.language
    )
    tts_ms = round((time.monotonic() - t_tts) * 1000.0, 1)

    with state.lock:
        state.config = cfg
        state.session_id = session_id
        state.ended = False
        state.form_schema = schema
        state.form_manager = form_mgr
        state.recorder = recorder
        state.last_capture_events = []
        state.last_metrics = {"tts": tts_ms}
        state.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "assistant", "content": greeting},
        ]
        payload = _session_payload_locked()

    payload["greeting_text"] = greeting
    payload["audio_url"] = audio_url
    return payload


@app.post("/api/session/reset")
async def reset_session() -> dict:
    with state.lock:
        cfg = state.config
        if state.recorder is not None:
            state.recorder.finalize(default_status="ended")
        system_prompt = build_system_prompt(cfg)
        state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        state.ended = False
        state._init_form_for_config(cfg)
        state.recorder = None
        state.last_capture_events = []
        state.last_metrics = {}
        state.messages = [{"role": "system", "content": system_prompt}]
        payload = _session_payload_locked()
    payload["reset"] = True
    return payload


@app.get("/api/session/state")
async def get_session_state() -> dict:
    with state.lock:
        return _session_payload_locked()


@app.get("/api/session/json")
async def download_session_json() -> Response:
    with state.lock:
        if state.recorder is not None:
            payload = state.recorder.build_payload()
        else:
            payload = _session_payload_locked()
        sid = state.session_id
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return Response(
        content=serialized,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="conversation_{sid}.json"'},
    )


def _process_user_turn(user_text: str, should_speak: bool, stt_ms: float | None = None) -> dict:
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
        if state.recorder is None:
            json_path = DEFAULT_CONVERSATIONS_DIR / f"conversation_{state.session_id}.json"
            state.recorder = ConversationRecorder(
                output_path=json_path,
                session_id=state.session_id,
                task_description=cfg.task_purpose.strip() or "Voice conversation",
                system_instruction=build_system_prompt(cfg),
                checklist=list(cfg.talking_points),
                voice=cfg.tts_voice,
                language=cfg.language,
                mode=cfg.mode,
                form_schema=state.form_schema.to_dict() if state.form_schema else None,
            )

        voice_pref = cfg.tts_voice
        rate = cfg.tts_rate
        lang = cfg.language
        schema = state.form_schema
        manager = state.form_manager
        recorder = state.recorder

        is_exit = cleaned.lower().strip(" .!?।") in EXIT_PHRASES
        if is_exit:
            answer = (
                "Thank you! Aapka din achha rahe. Goodbye!"
                if needs_indian_hindi_voice(cleaned, lang)
                else "Goodbye! Have a nice day."
            )
            state.messages.append({"role": "user", "content": cleaned})
            state.messages.append({"role": "assistant", "content": answer})
            state.ended = True
            recorder.record_turn("user", cleaned, turn_type="user_speech")
            recorder.record_turn("assistant", answer, turn_type="farewell")
            recorder.set_status("user_exited")
            recorder.finalize(default_status="user_exited")

            audio_url = (
                synthesize_tts_in_memory(state.audio_store, answer, voice_pref, rate, lang)
                if should_speak
                else None
            )
            return {
                "user_text": cleaned,
                "assistant_text": answer,
                "audio_url": audio_url,
                "ended": True,
                "form_progress": build_form_progress(
                    schema,
                    manager,
                    turns_count=len([m for m in state.messages if m["role"] != "system"]),
                    last_events=["User ended session"],
                ),
                "json_path": str(recorder.output_path),
                "last_metrics": dict(state.last_metrics),
            }

        state.messages.append({"role": "user", "content": cleaned})
        recorder.record_turn("user", cleaned, turn_type="user_speech")
        history_snapshot = [
            {"role": m["role"], "content": m["content"]}
            for m in state.messages
            if m.get("role") in ("user", "assistant")
        ]
        full_snapshot = list(state.messages)

    events: list[str] = []
    ended = False
    outcome = "in_progress"
    llm_ms = 0.0

    try:
        if schema is not None and manager is not None:
            answer, ended, outcome, events, llm_ms = _run_formbharo_turn(
                cfg, schema, manager, history_snapshot
            )
        else:
            t_llm = time.monotonic()
            answer = clean_spoken_text(call_llm_chat(full_snapshot, cfg))
            llm_ms = round((time.monotonic() - t_llm) * 1000.0, 1)
    except Exception as exc:
        with state.lock:
            if state.messages and state.messages[-1]["role"] == "user":
                state.messages.pop()
        raise HTTPException(status_code=503, detail=f"LLM error: {exc}") from exc

    t_tts = time.monotonic()
    audio_url = (
        synthesize_tts_in_memory(state.audio_store, answer, voice_pref, rate, lang)
        if should_speak and answer
        else None
    )
    tts_ms = round((time.monotonic() - t_tts) * 1000.0, 1) if audio_url else 0.0

    turn_metrics: dict[str, float] = {}
    if stt_ms is not None:
        turn_metrics["stt"] = stt_ms
    turn_metrics["llm"] = llm_ms
    if tts_ms:
        turn_metrics["tts"] = tts_ms
    turn_metrics["total_e2e"] = round((stt_ms or 0.0) + llm_ms + tts_ms, 1)

    with state.lock:
        state.messages.append({"role": "assistant", "content": answer})
        state.ended = ended
        state.last_metrics = turn_metrics
        state.last_capture_events = events
        if manager is not None:
            recorder.update_form_state(manager.snapshot())
        recorder.record_turn("assistant", answer, turn_type="assistant_reply", metrics_ms=turn_metrics)
        if ended:
            recorder.set_status(outcome)
            recorder.finalize(default_status=outcome)
        else:
            recorder.save()

        progress = build_form_progress(
            schema,
            manager,
            turns_count=len([m for m in state.messages if m["role"] != "system"]),
            last_events=events,
        )
        json_path_str = str(recorder.output_path)

    return {
        "user_text": cleaned,
        "assistant_text": answer,
        "audio_url": audio_url,
        "ended": ended,
        "form_progress": progress,
        "json_path": json_path_str,
        "last_metrics": turn_metrics,
    }


@app.post("/api/chat")
async def chat_turn(payload: ChatRequest) -> dict:
    return await asyncio.to_thread(_process_user_turn, payload.text, payload.speak, None)


@app.post("/api/voice-turn")
async def voice_turn(audio: UploadFile = File(...), speak: bool = True) -> dict:
    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")

    with state.lock:
        cfg = state.config
        lang = cfg.language
    provider = resolve_provider(cfg)

    def transcribe_and_reply() -> dict:
        t_stt = time.monotonic()
        transcript = ""

        if provider == "groq" and has_groq_key():
            client = Groq(api_key=os.getenv("GROQ_API_KEY", "").strip())
            audio_bio = io.BytesIO(raw_bytes)
            audio_bio.name = audio.filename or "recording.wav"
            stt_kwargs: dict[str, Any] = {
                "file": audio_bio,
                "model": DEFAULT_GROQ_STT_MODEL,
                "temperature": 0.0,
            }
            if lang in {"hi", "hinglish"}:
                stt_kwargs["language"] = "hi"
            elif lang == "en":
                stt_kwargs["language"] = "en"
            res = client.audio.transcriptions.create(**stt_kwargs)
            transcript = (getattr(res, "text", "") or "").strip()
        else:
            if WhisperModel is None:
                raise HTTPException(
                    status_code=503,
                    detail="No GROQ_API_KEY configured and faster-whisper is not installed.",
                )
            if state.whisper_model is None:
                load_whisper_background(state)
            if state.whisper_model is None:
                raise HTTPException(status_code=503, detail="Whisper model unavailable.")
            suffix = Path(audio.filename or "recording.wav").suffix or ".wav"
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(raw_bytes)
                    temp_path = tmp.name
                kw: dict[str, Any] = {"beam_size": 5}
                if lang in {"hi", "hinglish"}:
                    kw["language"] = "hi"
                elif lang == "en":
                    kw["language"] = "en"
                segments, _ = state.whisper_model.transcribe(temp_path, **kw)
                transcript = " ".join(seg.text for seg in segments).strip()
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        stt_ms = round((time.monotonic() - t_stt) * 1000.0, 1)
        if not transcript:
            return {
                "user_text": "",
                "assistant_text": "",
                "audio_url": None,
                "ended": False,
            }
        return _process_user_turn(transcript, speak, stt_ms=stt_ms)

    return await asyncio.to_thread(transcribe_and_reply)


@app.post("/api/tts")
async def generate_tts(payload: TTSRequest) -> dict:
    with state.lock:
        voice_pref = state.config.tts_voice
        rate = state.config.tts_rate
        lang = state.config.language
    audio_url = await asyncio.to_thread(
        synthesize_tts_in_memory, state.audio_store, payload.text, voice_pref, rate, lang
    )
    return {"audio_url": audio_url}


@app.get("/api/audio/{audio_id}")
async def serve_audio(audio_id: str) -> Response:
    safe_id = Path(audio_id).name
    item = state.audio_store.get(safe_id)
    if item is None:
        raise HTTPException(status_code=404, detail="In-memory audio clip expired or not found.")
    audio_bytes, media_type = item
    return Response(content=audio_bytes, media_type=media_type)


def run_web_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_web_server()
