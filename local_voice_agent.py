#!/usr/bin/env python3
"""
Zero-Cost, Ultra-Low-Latency Local Voice AI Agent for Windows (Python 3.14+).

Real-time pipeline:
    Laptop Mic -> SoundDeviceInputTransport (+ Half-Duplex EchoGate)
               -> GroqSTTService (whisper-large-v3-turbo)
               -> TranscriptAndExitProcessor (live transcripts + exit detection)
               -> LLMUserAggregator (+ SileroVADAnalyzer, stop_secs=0.55s)
               -> GroqLLMService (openai/gpt-oss-20b, reasoning_effort=low)
               -> EdgeTTSProcessor (sentence-streamed, 100% RAM via BytesIO + soundfile)
               -> SoundDeviceOutputTransport (+ Half-Duplex EchoGate)
               -> LLMAssistantAggregator
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any

import edge_tts
from groq import AsyncGroq
from loguru import logger
import numpy as np
import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    EndWorkerFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
    FrameProcessorSetup,
)
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.groq.stt import GroqSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

PIPELINE_INPUT_SAMPLE_RATE = 16000   # Silero VAD + Groq Whisper optimal rate
PIPELINE_OUTPUT_SAMPLE_RATE = 24000  # Edge TTS native PCM rate
ECHO_COOLDOWN_SECS = 0.20            # 200ms post-playback anti-echo cooldown
VAD_STOP_SECS = 0.55                 # Fast end-of-turn silence window (0.5s - 0.6s)
VAD_START_SECS = 0.15
VAD_MIN_VOLUME = 0.45

DEFAULT_GROQ_STT_MODEL = "whisper-large-v3-turbo"
DEFAULT_GROQ_LLM_MODEL = "openai/gpt-oss-20b"
DEFAULT_ENGLISH_VOICE = "en-IN-NeerjaNeural"
DEFAULT_HINDI_VOICE = "hi-IN-SwaraNeural"
TASK_COMPLETE_TOKEN = "[TASK_COMPLETE]"
DEFAULT_CONVERSATIONS_DIR = Path(__file__).resolve().parent / "conversations"

EXIT_PHRASES = (
    "stop",
    "exit",
    "quit",
    "goodbye",
    "good bye",
    "bye",
    "end conversation",
    "end the conversation",
    "stop listening",
    "shut down",
    "band karo",
    "bas karo",
)

# Abbreviations that end with a period but should NOT trigger a sentence flush
ABBREVIATIONS = (
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "rs.", "vs.", "etc.", "e.g.", "i.e.",
)

# Matches sentence terminators (. ? ! ।) followed by whitespace or end-of-string
SENTENCE_BOUNDARY_RE = re.compile(r"([.?!।]+)(?:\s+|$)")


# ---------------------------------------------------------------------------
# Console Helpers (UTF-8 Safe on Windows)
# ---------------------------------------------------------------------------

def configure_windows_console(debug: bool = False) -> None:
    """Ensure UTF-8 output on Windows consoles and keep Pipecat logs clean."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    logger.remove()
    level = "DEBUG" if debug else "ERROR"
    logger.add(sys.stderr, level=level)


def clean_spoken_text(text: str) -> str:
    """Strip markdown, bullets, emojis, and internal control tokens for clean TTS."""
    cleaned = text.replace(TASK_COMPLETE_TOKEN, "")
    # Remove fenced code markers, inline code backticks, bold/italic markers, headings
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = re.sub(r"[`*_~#]+", "", cleaned)
    # Remove markdown link formatting [label](url) -> label
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    # Remove bullet/numbered list prefixes at line starts
    cleaned = re.sub(r"(?m)^\s*(?:[-•*]|\d+[.)])\s+", "", cleaned)
    # Strip emojis / pictographs while keeping ASCII + Devanagari + punctuation
    cleaned = re.sub(
        r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F\u200d]+",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def is_exit_command(transcript: str) -> bool:
    """Return True if the user's utterance is an explicit stop/exit command."""
    normalized = re.sub(r"[^\w\s]", "", transcript.lower()).strip()
    if not normalized:
        return False
    if normalized in EXIT_PHRASES:
        return True
    words = normalized.split()
    if len(words) <= 4:
        for phrase in EXIT_PHRASES:
            if phrase in normalized:
                return True
    return False


# ---------------------------------------------------------------------------
# Audio Helpers & Device Discovery
# ---------------------------------------------------------------------------

def resample_int16_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Fast in-RAM linear resampler for 1-D int16 audio arrays."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.int16, copy=False)

    dst_length = max(1, int(round(samples.size * (dst_rate / src_rate))))
    src_positions = np.linspace(0.0, samples.size - 1, num=dst_length, dtype=np.float64)
    resampled = np.interp(src_positions, np.arange(samples.size, dtype=np.float64), samples)
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)


def negotiate_audio_settings(
    device: int | None,
    kind: str,
    preferred_rate: int,
    preferred_channels: int = 1,
) -> tuple[int, int, str]:
    """
    Choose a sample rate and channel count guaranteed to open without PaErrorCode -9997.

    Tries the preferred rate first (for lowest latency / zero resampling), then gracefully
    falls back to the device's native default_samplerate and supported channel count.
    """
    info = sd.query_devices(device=device, kind=kind)
    device_name = str(info["name"])
    native_rate = int(round(float(info["default_samplerate"])))
    max_channels = int(info["max_input_channels" if kind == "input" else "max_output_channels"])

    if max_channels < 1:
        raise RuntimeError(f"Selected {kind} device '{device_name}' has 0 {kind} channels.")

    candidate_rates = [preferred_rate] if preferred_rate == native_rate else [preferred_rate, native_rate]
    candidate_channels = [preferred_channels]
    if max_channels >= 2 and 2 not in candidate_channels:
        candidate_channels.append(2)

    check_fn = sd.check_input_settings if kind == "input" else sd.check_output_settings
    last_error: Exception | None = None

    for ch in candidate_channels:
        if ch > max_channels:
            continue
        for rate in candidate_rates:
            try:
                check_fn(device=device, channels=ch, samplerate=rate, dtype="int16")
                return rate, ch, device_name
            except Exception as exc:
                last_error = exc

    raise RuntimeError(
        f"Unable to negotiate valid {kind} settings for '{device_name}': {last_error}"
    )


def list_audio_devices() -> None:
    """Print available input and output audio devices with Windows defaults highlighted."""
    default_in, default_out = sd.default.device
    devices = sd.query_devices()
    print("\nAvailable Audio Devices:")
    print("-" * 78)
    for idx, dev in enumerate(devices):
        in_ch = int(dev["max_input_channels"])
        out_ch = int(dev["max_output_channels"])
        if in_ch == 0 and out_ch == 0:
            continue
        tags = []
        if idx == default_in:
            tags.append("DEFAULT IN")
        if idx == default_out:
            tags.append("DEFAULT OUT")
        tag_str = f" [{' | '.join(tags)}]" if tags else ""
        hostapi_name = sd.query_hostapis(dev["hostapi"])["name"]
        print(
            f"  [{idx:2d}] {dev['name']} ({hostapi_name}) "
            f"- {in_ch} in / {out_ch} out @ {int(dev['default_samplerate'])} Hz{tag_str}"
        )
    print("-" * 78)


def find_physical_microphone_index() -> tuple[int, str] | None:
    """Locate a likely built-in physical microphone (e.g., Realtek Microphone Array)."""
    devices = sd.query_devices()
    # Prefer MME/DirectSound/WASAPI physical Microphone Array over virtual cables
    candidates: list[tuple[int, int, str]] = []
    for idx, dev in enumerate(devices):
        if int(dev["max_input_channels"]) < 1:
            continue
        name = str(dev["name"])
        lower = name.lower()
        if any(
            bad in lower
            for bad in ("cable", "virtual", "stereo mix", "pc speaker", "sound mapper", "primary sound")
        ):
            continue
        hostapi = str(sd.query_hostapis(dev["hostapi"])["name"]).lower()
        score = 0
        if "microphone" in lower or re.search(r"\bmic\b", lower):
            score += 10
        if "mme" in hostapi:
            score += 4
        elif "directsound" in hostapi:
            score += 3
        elif "wasapi" in hostapi:
            score += 2
        if score > 0:
            candidates.append((score, idx, name))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1]))
    _, idx, name = candidates[0]
    return idx, name


# ---------------------------------------------------------------------------
# Half-Duplex Anti-Echo Gate & Shared Latency Metrics
# ---------------------------------------------------------------------------

class EchoGate:
    """
    Thread-safe half-duplex acoustic echo suppressor for laptop mic + speakers.

    Keeps microphone audio muted (replaced with digital silence) while TTS audio
    is actively playing PLUS a configurable post-playback cooldown (default 200ms)
    so speaker reverberation never triggers Silero VAD or self-interruption.
    """

    def __init__(self, cooldown_secs: float = ECHO_COOLDOWN_SECS) -> None:
        self._cooldown_secs = cooldown_secs
        self._lock = threading.Lock()
        self._speaking = False
        self._muted_until = 0.0

    def set_speaking(self, speaking: bool) -> None:
        now = time.monotonic()
        with self._lock:
            self._speaking = speaking
            if not speaking:
                self._muted_until = max(self._muted_until, now + self._cooldown_secs)

    def extend_speaking(self, audio_duration_secs: float) -> None:
        """Keep gate closed across the duration of the audio chunk plus cooldown."""
        now = time.monotonic()
        with self._lock:
            self._speaking = True
            self._muted_until = max(
                self._muted_until,
                now + max(0.0, audio_duration_secs) + self._cooldown_secs,
            )

    def mark_playback_finished(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._speaking = False
            self._muted_until = max(self._muted_until, now + self._cooldown_secs)

    def is_muted(self) -> bool:
        now = time.monotonic()
        with self._lock:
            return self._speaking or (now < self._muted_until)


@dataclass
class TurnMetrics:
    """Tracks per-turn end-to-end timing across VAD -> STT -> LLM -> TTS."""

    speech_stopped_at: float | None = None
    stt_completed_at: float | None = None
    llm_first_sentence_at: float | None = None
    tts_first_audio_at: float | None = None

    def reset(self) -> None:
        self.speech_stopped_at = None
        self.stt_completed_at = None
        self.llm_first_sentence_at = None
        self.tts_first_audio_at = None

    def to_dict(self) -> dict[str, float]:
        """Return measured stage latencies in milliseconds."""
        result: dict[str, float] = {}
        if self.speech_stopped_at is not None and self.stt_completed_at is not None:
            result["stt"] = round(
                max(0.0, (self.stt_completed_at - self.speech_stopped_at) * 1000.0), 1
            )
        if self.stt_completed_at is not None and self.llm_first_sentence_at is not None:
            result["llm_first_sentence"] = round(
                max(0.0, (self.llm_first_sentence_at - self.stt_completed_at) * 1000.0), 1
            )
        if self.llm_first_sentence_at is not None and self.tts_first_audio_at is not None:
            result["tts"] = round(
                max(0.0, (self.tts_first_audio_at - self.llm_first_sentence_at) * 1000.0), 1
            )
        if self.speech_stopped_at is not None and self.tts_first_audio_at is not None:
            result["total_e2e"] = round(
                max(0.0, (self.tts_first_audio_at - self.speech_stopped_at) * 1000.0), 1
            )
        return result

    def format_summary(self) -> str:
        parts: list[str] = []
        if self.speech_stopped_at is not None and self.stt_completed_at is not None:
            stt_ms = max(0.0, (self.stt_completed_at - self.speech_stopped_at) * 1000.0)
            parts.append(f"STT: {stt_ms:.0f}ms")
        if self.stt_completed_at is not None and self.llm_first_sentence_at is not None:
            llm_ms = max(0.0, (self.llm_first_sentence_at - self.stt_completed_at) * 1000.0)
            parts.append(f"LLM 1st-sentence: {llm_ms:.0f}ms")
        if self.llm_first_sentence_at is not None and self.tts_first_audio_at is not None:
            tts_ms = max(0.0, (self.tts_first_audio_at - self.llm_first_sentence_at) * 1000.0)
            parts.append(f"TTS: {tts_ms:.0f}ms")
        if self.speech_stopped_at is not None and self.tts_first_audio_at is not None:
            e2e_ms = max(0.0, (self.tts_first_audio_at - self.speech_stopped_at) * 1000.0)
            parts.append(f"Total E2E: {e2e_ms:.0f}ms")
        return " | ".join(parts) if parts else "metrics unavailable"


def _now_iso() -> str:
    """Return current local timestamp in ISO-8601 format."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


class ConversationRecorder:
    """
    Thread-safe conversation recorder that persists session metadata, checklist,
    chronological turns, and per-turn latency metrics to an atomic JSON file.
    """

    def __init__(
        self,
        output_path: Path,
        session_id: str,
        task_description: str,
        system_instruction: str,
        checklist: list[str],
        voice: str,
        language: str,
        stt_model: str = DEFAULT_GROQ_STT_MODEL,
        llm_model: str = DEFAULT_GROQ_LLM_MODEL,
    ) -> None:
        self.output_path = output_path
        self.session_id = session_id
        self._task_description = task_description
        self._system_instruction = system_instruction
        self._checklist = list(checklist)
        self._voice = voice
        self._language = language
        self._stt_model = stt_model
        self._llm_model = llm_model

        self._started_at = _now_iso()
        self._started_mono = time.monotonic()
        self._ended_at: str | None = None
        self._duration_secs: float | None = None
        self._status = "in_progress"
        self._turns: list[dict[str, Any]] = []

        self._data_lock = threading.Lock()
        self._file_lock = threading.Lock()

    def record_turn(
        self,
        role: str,
        content: str,
        *,
        turn_type: str,
        metrics_ms: dict[str, float] | None = None,
    ) -> None:
        text = content.strip()
        if not text:
            return
        with self._data_lock:
            entry: dict[str, Any] = {
                "turn": len(self._turns) + 1,
                "role": role,
                "type": turn_type,
                "content": text,
                "timestamp": _now_iso(),
            }
            if metrics_ms:
                entry["metrics_ms"] = dict(metrics_ms)
            self._turns.append(entry)

    def set_status(self, status: str) -> None:
        with self._data_lock:
            self._status = status

    def build_payload(self) -> dict[str, Any]:
        with self._data_lock:
            turns_copy = [dict(t) for t in self._turns]
            user_turns = sum(1 for t in turns_copy if t["role"] == "user")
            assistant_turns = sum(1 for t in turns_copy if t["role"] == "assistant")
            duration = (
                self._duration_secs
                if self._duration_secs is not None
                else round(max(0.0, time.monotonic() - self._started_mono), 2)
            )
            return {
                "session_id": self.session_id,
                "started_at": self._started_at,
                "ended_at": self._ended_at,
                "duration_secs": duration,
                "status": self._status,
                "task_description": self._task_description,
                "voice": self._voice,
                "language": self._language,
                "models": {
                    "stt": self._stt_model,
                    "llm": self._llm_model,
                    "tts": f"edge-tts ({self._voice})",
                },
                "checklist": list(self._checklist),
                "system_instruction": self._system_instruction,
                "summary": {
                    "total_turns": len(turns_copy),
                    "user_turns": user_turns,
                    "assistant_turns": assistant_turns,
                },
                "conversation": turns_copy,
            }

    def save(self) -> Path:
        """Atomically write current conversation snapshot to disk as UTF-8 JSON."""
        payload = self.build_payload()
        serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        with self._file_lock:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.output_path.with_name(f".{self.output_path.name}.tmp")
            tmp_path.write_text(serialized, encoding="utf-8")
            os.replace(tmp_path, self.output_path)
        return self.output_path

    async def save_async(self) -> Path:
        """Save snapshot on a worker thread without blocking the audio pipeline."""
        return await asyncio.to_thread(self.save)

    def finalize(self, default_status: str = "ended") -> Path:
        """Mark session completion timestamp/duration and flush final JSON to disk."""
        with self._data_lock:
            if self._status == "in_progress":
                self._status = default_status
            self._ended_at = _now_iso()
            self._duration_secs = round(max(0.0, time.monotonic() - self._started_mono), 2)
        return self.save()


# ---------------------------------------------------------------------------
# Custom Pipecat SoundDeviceTransport (Python 3.14 Windows Compatible)
# ---------------------------------------------------------------------------

class SoundDeviceTransportParams(TransportParams):
    """Transport configuration for SoundDeviceTransport."""

    input_device_index: int | None = None
    output_device_index: int | None = None


class SoundDeviceInputTransport(BaseInputTransport):
    """
    Captures microphone audio via `sounddevice.InputStream` at a negotiated native
    sample rate, resamples to 16 kHz mono int16 in RAM, applies the half-duplex
    EchoGate, and pushes InputAudioRawFrame chunks into the Pipecat pipeline.
    """

    _params: SoundDeviceTransportParams

    def __init__(self, params: SoundDeviceTransportParams, echo_gate: EchoGate) -> None:
        super().__init__(params)
        self._echo_gate = echo_gate
        self._in_stream: sd.InputStream | None = None
        self._device_rate: int = PIPELINE_INPUT_SAMPLE_RATE
        self._device_channels: int = 1
        self._device_name: str = "default"
        self._running = False

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        target_rate = self.sample_rate or PIPELINE_INPUT_SAMPLE_RATE

        self._device_rate, self._device_channels, self._device_name = negotiate_audio_settings(
            device=self._params.input_device_index,
            kind="input",
            preferred_rate=target_rate,
            preferred_channels=1,
        )

        blocksize = max(1, int(round(self._device_rate * 0.02)))  # 20ms chunks
        self._in_stream = sd.InputStream(
            device=self._params.input_device_index,
            samplerate=self._device_rate,
            channels=self._device_channels,
            dtype="int16",
            blocksize=blocksize,
            callback=self._audio_in_callback,
        )

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._running = True
        if self._in_stream is not None:
            self._in_stream.start()
            await self.set_transport_ready(frame)

    async def cleanup(self) -> None:
        self._running = False
        if self._in_stream is not None:
            try:
                self._in_stream.stop()
                self._in_stream.close()
            except Exception as exc:
                logger.debug(f"Error closing input stream: {exc}")
            finally:
                self._in_stream = None
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        # Track bot speaking signals broadcast upstream from SoundDeviceOutputTransport
        if isinstance(frame, BotStartedSpeakingFrame):
            self._echo_gate.set_speaking(True)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._echo_gate.mark_playback_finished()
        await super().process_frame(frame, direction)

    def _audio_in_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        if not self._running:
            return
        if status:
            logger.debug(f"Input audio stream status: {status}")

        target_rate = self.sample_rate or PIPELINE_INPUT_SAMPLE_RATE
        expected_samples = max(1, int(round(frames * (target_rate / self._device_rate))))

        if self._echo_gate.is_muted():
            # Feed pure digital silence so Silero VAD remains cleanly in quiet state
            pcm_bytes = bytes(expected_samples * 2)
        else:
            if indata.ndim > 1 and indata.shape[1] > 1:
                mono = np.mean(indata.astype(np.float32), axis=1).astype(np.int16)
            else:
                mono = indata.reshape(-1)
            resampled = resample_int16_mono(mono, self._device_rate, target_rate)
            pcm_bytes = resampled.tobytes()

        audio_frame = InputAudioRawFrame(
            audio=pcm_bytes,
            sample_rate=target_rate,
            num_channels=1,
        )
        try:
            loop = self.get_event_loop()
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(self.push_audio_frame(audio_frame), loop)
        except Exception:
            pass


class SoundDeviceOutputTransport(BaseOutputTransport):
    """
    Plays OutputAudioRawFrame / TTSAudioRawFrame audio through laptop speakers via
    `sounddevice.OutputStream`, negotiating native sample rate + channel count in RAM
    and coordinating the half-duplex EchoGate.
    """

    _params: SoundDeviceTransportParams

    def __init__(self, params: SoundDeviceTransportParams, echo_gate: EchoGate) -> None:
        super().__init__(params)
        self._echo_gate = echo_gate
        self._out_stream: sd.OutputStream | None = None
        self._device_rate: int = PIPELINE_OUTPUT_SAMPLE_RATE
        self._device_channels: int = 1
        self._device_name: str = "default"
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sd-out")

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        target_rate = self.sample_rate or PIPELINE_OUTPUT_SAMPLE_RATE

        self._device_rate, self._device_channels, self._device_name = negotiate_audio_settings(
            device=self._params.output_device_index,
            kind="output",
            preferred_rate=target_rate,
            preferred_channels=1,
        )

        self._out_stream = sd.OutputStream(
            device=self._params.output_device_index,
            samplerate=self._device_rate,
            channels=self._device_channels,
            dtype="int16",
            latency="low",
        )

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        if self._out_stream is not None:
            self._out_stream.start()
            await self.set_transport_ready(frame)

    async def cleanup(self) -> None:
        try:
            self._echo_gate.mark_playback_finished()
            await super().cleanup()
            if self._out_stream is not None:
                try:
                    self._out_stream.stop()
                    self._out_stream.close()
                except Exception as exc:
                    logger.debug(f"Error closing output stream: {exc}")
                finally:
                    self._out_stream = None
        finally:
            self._executor.shutdown(wait=False)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, TTSStartedFrame):
            self._echo_gate.set_speaking(True)
        await super().process_frame(frame, direction)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        if self._out_stream is None or not frame.audio:
            return False

        samples = np.frombuffer(frame.audio, dtype=np.int16)
        if frame.num_channels > 1:
            samples = samples.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)

        src_rate = frame.sample_rate or self.sample_rate or PIPELINE_OUTPUT_SAMPLE_RATE
        chunk_secs = samples.size / float(src_rate)

        # Lock mic BEFORE audio hits the speaker buffer
        self._echo_gate.extend_speaking(chunk_secs)

        resampled = resample_int16_mono(samples, src_rate, self._device_rate)
        if self._device_channels == 1:
            out_array = resampled.reshape(-1, 1)
        else:
            out_array = np.repeat(resampled[:, np.newaxis], self._device_channels, axis=1)

        await self.get_event_loop().run_in_executor(
            self._executor,
            self._out_stream.write,
            out_array,
        )
        return True


class SoundDeviceTransport(BaseTransport):
    """Unified Pipecat local audio transport backed by sounddevice + numpy."""

    def __init__(self, params: SoundDeviceTransportParams, echo_gate: EchoGate) -> None:
        super().__init__()
        self._params = params
        self._echo_gate = echo_gate
        self._input: SoundDeviceInputTransport | None = None
        self._output: SoundDeviceOutputTransport | None = None

    def input(self) -> FrameProcessor:
        if self._input is None:
            self._input = SoundDeviceInputTransport(self._params, self._echo_gate)
        return self._input

    def output(self) -> FrameProcessor:
        if self._output is None:
            self._output = SoundDeviceOutputTransport(self._params, self._echo_gate)
        return self._output


# ---------------------------------------------------------------------------
# In-Memory Sentence-Streaming EdgeTTSProcessor
# ---------------------------------------------------------------------------

class EdgeTTSProcessor(FrameProcessor):
    """
    100% free, strictly in-memory streaming TTS processor powered by `edge-tts`.

    - Buffers streamed `LLMTextFrame` tokens and dispatches synthesis immediately
      at every sentence boundary (`.`, `?`, `!`, `।`) so playback starts while the
      LLM is still generating subsequent sentences.
    - Synthesizes sentences concurrently in FIFO order so there is zero gap
      between consecutive sentences.
    - Decodes MP3 bytes strictly in RAM using `io.BytesIO` and `soundfile.read`
      (zero temporary `.mp3` or `.wav` files ever written to disk).
    """

    def __init__(
        self,
        voice: str,
        metrics: TurnMetrics,
        sample_rate: int = PIPELINE_OUTPUT_SAMPLE_RATE,
        chunk_ms: int = 40,
        recorder: ConversationRecorder | None = None,
    ) -> None:
        super().__init__()
        self._voice = voice
        self._turn_metrics = metrics
        self._sample_rate = sample_rate
        self._chunk_bytes = int(sample_rate * (chunk_ms / 1000.0)) * 2  # mono int16
        self._recorder = recorder

        self._text_buffer = ""
        self._turn_spoken_sentences: list[str] = []
        self._turn_task_complete = False
        self._turn_first_sentence_sent = False
        self._turn_tts_started = False

        # Ordered FIFO queue of (sentence_text, synthesis_task) for the active turn
        self._pending_sentences: list[tuple[str, asyncio.Task[tuple[bytes, int]]]] = []
        self._drain_task: asyncio.Task[None] | None = None
        self._turn_queue: asyncio.Queue[tuple[str, asyncio.Task[tuple[bytes, int]]] | None] | None = None

    @staticmethod
    async def synthesize_to_pcm(
        text: str,
        voice: str,
        target_sample_rate: int = PIPELINE_OUTPUT_SAMPLE_RATE,
    ) -> tuple[bytes, int]:
        """Synthesize text with Edge TTS and decode MP3 -> mono int16 PCM strictly in RAM."""
        spoken = clean_spoken_text(text)
        if not spoken:
            return b"", target_sample_rate

        mp3_buffer = io.BytesIO()
        communicate = edge_tts.Communicate(spoken, voice=voice)
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                mp3_buffer.write(chunk["data"])

        if mp3_buffer.tell() == 0:
            return b"", target_sample_rate

        mp3_buffer.seek(0)
        samples, src_rate = await asyncio.to_thread(sf.read, mp3_buffer, dtype="int16")

        if samples.ndim > 1:
            samples = samples.mean(axis=1).astype(np.int16)
        else:
            samples = np.asarray(samples, dtype=np.int16)

        if src_rate != target_sample_rate:
            samples = resample_int16_mono(samples, int(src_rate), target_sample_rate)

        return samples.tobytes(), target_sample_rate

    def _extract_complete_sentences(self) -> list[str]:
        """Pop all complete sentences from self._text_buffer at `.`, `?`, `!`, or `।`."""
        sentences: list[str] = []
        while True:
            match = SENTENCE_BOUNDARY_RE.search(self._text_buffer)
            if not match:
                break
            end_idx = match.end()
            candidate = self._text_buffer[:end_idx].strip()

            # Guard against splitting common abbreviations or decimal numbers (e.g., "Rs. 50", "3.5")
            lower_cand = candidate.lower()
            is_abbrev = any(lower_cand.endswith(abbr) for abbr in ABBREVIATIONS)
            is_decimal = (
                match.group(1) == "."
                and match.start() > 0
                and self._text_buffer[match.start() - 1].isdigit()
                and end_idx < len(self._text_buffer)
                and self._text_buffer[end_idx].isdigit()
            )
            if is_abbrev or is_decimal:
                # Look past this period for the next real boundary
                next_match = SENTENCE_BOUNDARY_RE.search(self._text_buffer, pos=end_idx)
                if not next_match:
                    break
                end_idx = next_match.end()
                candidate = self._text_buffer[:end_idx].strip()

            self._text_buffer = self._text_buffer[end_idx:].lstrip()
            if candidate:
                sentences.append(candidate)
        return sentences

    def _ensure_turn_worker(self) -> None:
        if self._turn_queue is None:
            self._turn_queue = asyncio.Queue()
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = asyncio.create_task(self._drain_sentences())

    def _enqueue_sentence(self, raw_sentence: str) -> None:
        if TASK_COMPLETE_TOKEN in raw_sentence:
            self._turn_task_complete = True

        cleaned = clean_spoken_text(raw_sentence)
        if not cleaned:
            return

        if not self._turn_first_sentence_sent:
            self._turn_first_sentence_sent = True
            self._turn_metrics.llm_first_sentence_at = time.monotonic()

        self._turn_spoken_sentences.append(cleaned)
        self._ensure_turn_worker()

        synth_task = asyncio.create_task(
            self.synthesize_to_pcm(cleaned, self._voice, self._sample_rate)
        )
        self._pending_sentences.append((cleaned, synth_task))
        assert self._turn_queue is not None
        self._turn_queue.put_nowait((cleaned, synth_task))

    async def _drain_sentences(self) -> None:
        """Await each sentence synthesis task in FIFO order and stream PCM downstream."""
        assert self._turn_queue is not None
        while True:
            item = await self._turn_queue.get()
            if item is None:
                break

            sentence, synth_task = item
            try:
                pcm_bytes, sr = await synth_task
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(f"EdgeTTS synthesis error: {exc}")
                continue

            if not pcm_bytes:
                continue

            if not self._turn_tts_started:
                self._turn_tts_started = True
                if self._turn_metrics.tts_first_audio_at is None:
                    self._turn_metrics.tts_first_audio_at = time.monotonic()
                await self.push_frame(TTSStartedFrame())

            # Forward clean spoken text so LLMAssistantAggregator tracks exact assistant history
            await self.push_frame(TextFrame(text=sentence + " "))

            # Stream PCM audio in small chunks for immediate speaker playback
            for offset in range(0, len(pcm_bytes), self._chunk_bytes):
                chunk = pcm_bytes[offset : offset + self._chunk_bytes]
                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=chunk,
                        sample_rate=sr,
                        num_channels=1,
                    )
                )

    async def _cancel_active_turn(self) -> None:
        self._text_buffer = ""
        for _, task in self._pending_sentences:
            if not task.done():
                task.cancel()
        self._pending_sentences.clear()

        if self._drain_task is not None and not self._drain_task.done():
            self._drain_task.cancel()
            try:
                await self._drain_task
            except asyncio.CancelledError:
                pass
        self._drain_task = None
        self._turn_queue = None
        self._turn_spoken_sentences.clear()
        self._turn_first_sentence_sent = False
        self._turn_tts_started = False
        self._turn_task_complete = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, (CancelFrame, InterruptionFrame)):
            if self._turn_tts_started and self._turn_spoken_sentences and self._recorder is not None:
                partial_reply = " ".join(self._turn_spoken_sentences).strip()
                if partial_reply:
                    self._recorder.record_turn(
                        "assistant",
                        partial_reply,
                        turn_type="assistant_reply_partial",
                        metrics_ms=self._turn_metrics.to_dict(),
                    )
                    await self._recorder.save_async()
            await self._cancel_active_turn()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            await self._cancel_active_turn()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMTextFrame):
            self._text_buffer += frame.text
            if TASK_COMPLETE_TOKEN in self._text_buffer:
                self._turn_task_complete = True
                self._text_buffer = self._text_buffer.replace(TASK_COMPLETE_TOKEN, "")

            for sentence in self._extract_complete_sentences():
                self._enqueue_sentence(sentence)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            # Flush any trailing text that didn't end with punctuation
            tail = self._text_buffer.strip()
            self._text_buffer = ""
            if tail:
                self._enqueue_sentence(tail)

            # Signal worker to finish and wait for all sentences to stream out
            if self._turn_queue is not None and self._drain_task is not None:
                await self._turn_queue.put(None)
                await self._drain_task

            if self._turn_tts_started:
                await self.push_frame(TTSStoppedFrame())

            full_reply = " ".join(self._turn_spoken_sentences).strip()
            metrics_dict = self._turn_metrics.to_dict()
            if full_reply:
                print(f"\n🤖 Agent: {full_reply}", flush=True)
                print(f"⏱️  Metrics | {self._turn_metrics.format_summary()}", flush=True)
                if self._recorder is not None:
                    self._recorder.record_turn(
                        "assistant",
                        full_reply,
                        turn_type="assistant_reply",
                        metrics_ms=metrics_dict,
                    )

            should_end = self._turn_task_complete
            self._pending_sentences.clear()
            self._drain_task = None
            self._turn_queue = None
            self._turn_spoken_sentences.clear()
            self._turn_first_sentence_sent = False
            self._turn_tts_started = False
            self._turn_task_complete = False
            self._turn_metrics.reset()

            await self.push_frame(frame, direction)

            if self._recorder is not None and full_reply:
                if should_end:
                    self._recorder.set_status("completed")
                await self._recorder.save_async()

            if should_end:
                print("\n✅ Task complete! Wrapping up session...", flush=True)
                await self.push_frame(EndWorkerFrame(), FrameDirection.DOWNSTREAM)
            return

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Transcript Logger, Latency Tracker & Exit Command Detector
# ---------------------------------------------------------------------------

class TranscriptAndExitProcessor(FrameProcessor):
    """
    Sits between GroqSTTService and LLMUserAggregator:
    - Captures VAD speech-end timestamps (upstream) and STT completion timestamps.
    - Logs live user transcripts (`🧑 You: ...`) in the terminal.
    - Intercepts spoken stop/exit commands, speaks a brief farewell in RAM,
      and ends the pipeline cleanly via EndFrame.
    """

    def __init__(
        self,
        metrics: TurnMetrics,
        voice: str,
        recorder: ConversationRecorder | None = None,
    ) -> None:
        super().__init__()
        self._turn_metrics = metrics
        self._voice = voice
        self._recorder = recorder
        self._exiting = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        # Upstream VAD notification from LLMUserAggregator
        if isinstance(frame, VADUserStartedSpeakingFrame):
            pass
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._turn_metrics.reset()
            self._turn_metrics.speech_stopped_at = time.monotonic()

        if isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
            text = frame.text.strip()
            if not text:
                return

            self._turn_metrics.stt_completed_at = time.monotonic()
            print(f"\n🧑 You: {text}", flush=True)
            if self._recorder is not None:
                self._recorder.record_turn("user", text, turn_type="user_speech")

            if is_exit_command(text) and not self._exiting:
                self._exiting = True
                farewell = "Goodbye! Ending our session now."
                print(f"🤖 Agent: {farewell}", flush=True)
                if self._recorder is not None:
                    self._recorder.record_turn("assistant", farewell, turn_type="farewell")
                    self._recorder.set_status("user_exited")
                    await self._recorder.save_async()
                try:
                    pcm, sr = await EdgeTTSProcessor.synthesize_to_pcm(farewell, self._voice)
                    if pcm:
                        await self.push_frame(TTSStartedFrame())
                        chunk_bytes = int(sr * 0.04) * 2
                        for offset in range(0, len(pcm), chunk_bytes):
                            await self.push_frame(
                                TTSAudioRawFrame(
                                    audio=pcm[offset : offset + chunk_bytes],
                                    sample_rate=sr,
                                    num_channels=1,
                                )
                            )
                        await self.push_frame(TTSStoppedFrame())
                except Exception as exc:
                    logger.debug(f"Farewell TTS failed: {exc}")

                await self.push_frame(EndWorkerFrame(), FrameDirection.DOWNSTREAM)
                return

            await self.push_frame(frame, direction)
            if self._recorder is not None:
                await self._recorder.save_async()
            return

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Dynamic Persona & Checklist Generator
# ---------------------------------------------------------------------------

@dataclass
class PersonaSetup:
    system_instruction: str
    opening_greeting: str
    checklist: list[str] = field(default_factory=list)
    recommended_voice: str = DEFAULT_ENGLISH_VOICE


async def generate_persona_setup(
    api_key: str,
    task_description: str,
    override_voice: str | None = None,
) -> PersonaSetup:
    """
    Use Groq (openai/gpt-oss-20b) to convert the user's task/role description into:
      1. A custom voice-optimized system instruction
      2. A short natural opening greeting (for RAM pre-warming)
      3. An optional background checklist of goals/questions to track
      4. A recommended Edge TTS voice (en-IN-NeerjaNeural or hi-IN-SwaraNeural)
    """
    client = AsyncGroq(api_key=api_key)

    meta_prompt = (
        "You configure real-time spoken voice AI agents. "
        "Given the user's task/role description, return ONLY a valid JSON object with keys:\n"
        '- "system_instruction": A concise persona prompt telling the assistant to stay strictly '
        "in character for this task, guide the conversation naturally, and ask one question at a time.\n"
        '- "opening_greeting": A natural 1-2 sentence spoken greeting to start the conversation '
        "immediately (plain text only, no markdown, no emojis).\n"
        '- "checklist": A JSON array of 2 to 5 short goal items or questions to track in the background '
        "(or an empty array if open-ended).\n"
        '- "recommended_voice": Either "hi-IN-SwaraNeural" if the task explicitly asks for Hindi '
        'or Hinglish, otherwise "en-IN-NeerjaNeural".\n'
        "Return strict JSON only."
    )

    try:
        response = await client.chat.completions.create(
            model=DEFAULT_GROQ_LLM_MODEL,
            messages=[
                {"role": "system", "content": meta_prompt},
                {"role": "user", "content": f"Task / Role Description:\n{task_description}"},
            ],
            temperature=0.4,
            max_completion_tokens=600,
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )
        raw_content = (response.choices[0].message.content or "").strip()
        # Strip accidental markdown fences if any
        raw_content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content, flags=re.IGNORECASE)
        parsed = json.loads(raw_content)
    except Exception as exc:
        logger.warning(f"Structured persona generation fallback triggered: {exc}")
        parsed = {
            "system_instruction": f"You are a helpful voice assistant. Follow this role strictly: {task_description}",
            "opening_greeting": "Hello! I am ready to help you. How would you like to begin?",
            "checklist": [],
            "recommended_voice": DEFAULT_ENGLISH_VOICE,
        }

    base_instruction = str(parsed.get("system_instruction", "")).strip() or (
        f"Act strictly according to this description: {task_description}"
    )
    opening_greeting = clean_spoken_text(str(parsed.get("opening_greeting", ""))) or (
        "Hello! How can I help you today?"
    )
    raw_checklist = parsed.get("checklist", [])
    checklist = [str(item).strip() for item in raw_checklist if str(item).strip()] if isinstance(raw_checklist, list) else []

    rec_voice = str(parsed.get("recommended_voice", DEFAULT_ENGLISH_VOICE)).strip()
    if rec_voice not in (DEFAULT_ENGLISH_VOICE, DEFAULT_HINDI_VOICE):
        rec_voice = DEFAULT_ENGLISH_VOICE
    final_voice = override_voice or rec_voice

    checklist_block = ""
    if checklist:
        numbered = "; ".join(f"{idx + 1}. {item}" for idx, item in enumerate(checklist))
        checklist_block = (
            f"\nBackground Checklist to complete step-by-step (do not read this list aloud): {numbered}\n"
            f"Once every checklist item is confirmed and the user is done, deliver a brief friendly "
            f"closing sentence and append the exact token {TASK_COMPLETE_TOKEN} at the very end."
        )

    full_system_prompt = (
        f"{base_instruction}\n"
        f"{checklist_block}\n"
        "STRICT SPOKEN OUTPUT RULES:\n"
        "- Respond in 1 to 2 short, natural conversational sentences.\n"
        "- Never use markdown, asterisks, bullet points, numbered lists, code blocks, or emojis.\n"
        "- Speak directly as if on a live voice call and ask at most one question per turn.\n"
        "- Stay strictly within the assigned role and task description."
    )

    return PersonaSetup(
        system_instruction=full_system_prompt,
        opening_greeting=opening_greeting,
        checklist=checklist,
        recommended_voice=final_voice,
    )


# ---------------------------------------------------------------------------
# Pre-Flight Self-Test (--check)
# ---------------------------------------------------------------------------

async def run_self_check(input_device: int | None, output_device: int | None, voice: str) -> int:
    """Verify audio devices, Silero VAD ONNX model, in-memory Edge TTS, and EchoGate."""
    print("\n=== Local Voice AI Agent Self-Check ===")

    # 1. Audio device & sample-rate negotiation + stream open/close test
    try:
        in_rate, in_ch, in_name = negotiate_audio_settings(
            input_device, "input", PIPELINE_INPUT_SAMPLE_RATE, 1
        )
        out_rate, out_ch, out_name = negotiate_audio_settings(
            output_device, "output", PIPELINE_OUTPUT_SAMPLE_RATE, 1
        )
        print(f"[OK] Input device:  {in_name} (negotiated {in_rate} Hz, {in_ch} ch)")
        print(f"[OK] Output device: {out_name} (negotiated {out_rate} Hz, {out_ch} ch)")

        if "cable" in in_name.lower() or "virtual" in in_name.lower():
            phys = find_physical_microphone_index()
            hint = f" (physical mic detected at --input-device {phys[0]}: '{phys[1]}')" if phys else ""
            print(f"[WARN] Active default input is a virtual cable: '{in_name}'{hint}")

        with sd.InputStream(
            device=input_device,
            samplerate=in_rate,
            channels=in_ch,
            dtype="int16",
            blocksize=max(1, int(round(in_rate * 0.02))),
        ):
            pass
        with sd.OutputStream(
            device=output_device,
            samplerate=out_rate,
            channels=out_ch,
            dtype="int16",
            latency="low",
        ):
            pass
        print("[OK] Input & Output PortAudio streams opened and closed cleanly (no PaErrorCode -9997).")
    except Exception as exc:
        print(f"[FAIL] Audio stream check failed: {exc}")
        return 1

    # 2. Silero VAD ONNX check
    try:
        vad = SileroVADAnalyzer(
            sample_rate=PIPELINE_INPUT_SAMPLE_RATE,
            params=VADParams(stop_secs=VAD_STOP_SECS, start_secs=VAD_START_SECS, min_volume=VAD_MIN_VOLUME),
        )
        vad.set_sample_rate(PIPELINE_INPUT_SAMPLE_RATE)
        silent_chunk = bytes(512 * 2)  # 32ms @ 16kHz int16
        confidence = vad.voice_confidence(silent_chunk)
        conf_val = float(np.asarray(confidence).reshape(-1)[0])
        print(f"[OK] SileroVADAnalyzer loaded & inferred cleanly (silence confidence={conf_val:.4f}).")
    except Exception as exc:
        print(f"[FAIL] Silero VAD check failed: {exc}")
        return 1

    # 3. In-memory Edge TTS synthesis + soundfile decoding check
    try:
        t0 = time.monotonic()
        pcm, sr = await EdgeTTSProcessor.synthesize_to_pcm("Audio pipeline check complete.", voice=voice)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        duration_s = (len(pcm) / 2) / sr
        if len(pcm) == 0:
            raise RuntimeError("Received 0 PCM bytes from EdgeTTSProcessor")
        print(
            f"[OK] EdgeTTSProcessor RAM synthesis succeeded in {elapsed_ms:.0f}ms "
            f"({len(pcm)} bytes, {duration_s:.2f}s @ {sr} Hz, voice={voice}, 0 disk files)."
        )
    except Exception as exc:
        print(f"[FAIL] Edge TTS in-memory check failed: {exc}")
        return 1

    # 4. Half-Duplex EchoGate check
    gate = EchoGate(cooldown_secs=ECHO_COOLDOWN_SECS)
    assert not gate.is_muted(), "EchoGate should start unmuted"
    gate.set_speaking(True)
    assert gate.is_muted(), "EchoGate must mute while speaking"
    gate.mark_playback_finished()
    assert gate.is_muted(), "EchoGate must remain muted during 200ms cooldown"
    await asyncio.sleep(ECHO_COOLDOWN_SECS + 0.05)
    assert not gate.is_muted(), "EchoGate must unmute after 200ms cooldown"
    print(f"[OK] Half-duplex EchoGate verified (active mute + {int(ECHO_COOLDOWN_SECS * 1000)}ms cooldown).")

    # 5. JSON ConversationRecorder atomic write & UTF-8 check
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_json_path = Path(tmp_dir) / "test_conversation.json"
        rec = ConversationRecorder(
            output_path=test_json_path,
            session_id="self_check",
            task_description="Self-check conversation logging",
            system_instruction="Test instruction",
            checklist=["Check 1"],
            voice=voice,
            language="en",
        )
        rec.record_turn("assistant", "Hello! How can I help?", turn_type="opening_greeting")
        rec.record_turn("user", "नमस्ते, मुझे एक पिज़्ज़ा चाहिए।", turn_type="user_speech")
        rec.record_turn(
            "assistant",
            "Sure, what size would you like?",
            turn_type="assistant_reply",
            metrics_ms={"stt": 210.0, "llm_first_sentence": 180.5, "tts": 290.2, "total_e2e": 680.7},
        )
        await rec.save_async()
        rec.finalize(default_status="completed")
        loaded = json.loads(test_json_path.read_text(encoding="utf-8"))
        assert loaded["status"] == "completed"
        assert loaded["summary"]["total_turns"] == 3
        assert loaded["conversation"][1]["content"] == "नमस्ते, मुझे एक पिज़्ज़ा चाहिए।"
        assert loaded["conversation"][2]["metrics_ms"]["total_e2e"] == 680.7
        assert not test_json_path.with_name(f".{test_json_path.name}.tmp").exists()
    print("[OK] ConversationRecorder atomic UTF-8 JSON export verified.")

    print("=== All self-checks passed! ===\n")
    return 0


# ---------------------------------------------------------------------------
# Main Voice Agent Runner
# ---------------------------------------------------------------------------

def resolve_audio_devices(
    input_device: int | None,
    output_device: int | None,
    non_interactive: bool = False,
) -> tuple[int | None, int | None]:
    """Validate audio devices and warn if Windows default input is a virtual cable."""
    in_rate, in_ch, in_name = negotiate_audio_settings(
        input_device, "input", PIPELINE_INPUT_SAMPLE_RATE, 1
    )
    out_rate, out_ch, out_name = negotiate_audio_settings(
        output_device, "output", PIPELINE_OUTPUT_SAMPLE_RATE, 1
    )
    print(f"🎤 Mic:     {in_name} ({in_rate} Hz, {in_ch} ch)")
    print(f"🔊 Speaker: {out_name} ({out_rate} Hz, {out_ch} ch)")

    if input_device is None and any(tok in in_name.lower() for tok in ("cable", "virtual")):
        phys = find_physical_microphone_index()
        print(
            f"\n⚠️  Notice: Windows default microphone is currently '{in_name}' (a virtual audio cable)."
        )
        if phys and not non_interactive:
            phys_idx, phys_name = phys
            choice = input(
                f"   Switch to laptop mic [{phys_idx}] '{phys_name}' for this session? [Y/n]: "
            ).strip().lower()
            if choice in ("", "y", "yes"):
                input_device = phys_idx
                p_rate, p_ch, p_name = negotiate_audio_settings(
                    input_device, "input", PIPELINE_INPUT_SAMPLE_RATE, 1
                )
                print(f"🎤 Switched Mic -> {p_name} ({p_rate} Hz, {p_ch} ch)")
        else:
            print("   Tip: Change Windows default recording device or pass --input-device <id> (see --list-devices).")

    return input_device, output_device


def resolve_save_path(
    save_json: str | None,
    no_save: bool,
    session_id: str,
) -> Path | None:
    """Determine the target JSON path for saving the conversation."""
    if no_save:
        return None
    filename = f"conversation_{session_id}.json"
    if not save_json:
        return DEFAULT_CONVERSATIONS_DIR / filename

    raw = save_json.strip()
    candidate = Path(raw).expanduser()
    if raw.endswith(("/", "\\")) or candidate.is_dir():
        return candidate.resolve() / filename
    return candidate.resolve()


async def run_voice_agent(args: argparse.Namespace) -> int:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        print("\n❌ Missing GROQ_API_KEY.")
        print("   1. Copy .env.example to .env")
        print("   2. Add your free key from https://console.groq.com/keys")
        print("   3. Re-run local_voice_agent.py\n")
        return 1

    print("\n============================================================")
    print("   🎙️  Zero-Cost Local Voice AI Agent (STT -> LLM -> TTS)")
    print("============================================================")

    input_device, output_device = resolve_audio_devices(
        args.input_device,
        args.output_device,
        non_interactive=bool(args.task),
    )

    task_description = (args.task or "").strip()
    if not task_description:
        print("\nEnter the Task / Role Description for your voice agent")
        print('Example: "Act as a Domino\'s order taker and ask for my pizza size and address"')
        task_description = input("\n📝 Task / Role > ").strip()
        if not task_description:
            print("No task description entered. Exiting.")
            return 0

    override_voice = args.voice or os.getenv("EDGE_TTS_VOICE", "").strip() or None
    # Only treat env var as override if user explicitly passed --voice; otherwise allow Hindi auto-detect
    explicit_voice = args.voice

    print("\n⚙️  Generating dynamic persona, opening greeting, and checklist via Groq...")
    t_setup = time.monotonic()
    persona = await generate_persona_setup(
        api_key=api_key,
        task_description=task_description,
        override_voice=explicit_voice,
    )
    if explicit_voice is None and override_voice and persona.recommended_voice == DEFAULT_ENGLISH_VOICE:
        persona.recommended_voice = override_voice

    voice = persona.recommended_voice
    print(f"✅ Persona ready in {(time.monotonic() - t_setup) * 1000:.0f}ms | Voice: {voice}")
    if persona.checklist:
        print("📋 Background Checklist:")
        for i, item in enumerate(persona.checklist, 1):
            print(f"   {i}. {item}")

    # Pre-warm opening greeting strictly in RAM before starting the pipeline
    print("🔥 Pre-warming opening greeting in RAM...")
    t_warm = time.monotonic()
    prewarmed_pcm, prewarmed_sr = await EdgeTTSProcessor.synthesize_to_pcm(
        persona.opening_greeting,
        voice=voice,
        target_sample_rate=PIPELINE_OUTPUT_SAMPLE_RATE,
    )
    print(
        f"✅ Opening greeting pre-warmed in {(time.monotonic() - t_warm) * 1000:.0f}ms "
        f"({len(prewarmed_pcm)} bytes in RAM)."
    )

    # Configure STT language based on CLI flag or voice
    if args.language == "hi" or (args.language is None and voice.startswith("hi-")):
        stt_language = Language.HI
    else:
        stt_language = Language.EN

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = resolve_save_path(args.save_json, args.no_save, session_id)
    recorder: ConversationRecorder | None = None
    if save_path is not None:
        recorder = ConversationRecorder(
            output_path=save_path,
            session_id=session_id,
            task_description=task_description,
            system_instruction=persona.system_instruction,
            checklist=persona.checklist,
            voice=voice,
            language=str(stt_language.value if hasattr(stt_language, "value") else stt_language),
        )
        print(f"💾 JSON Log: {save_path}")

    echo_gate = EchoGate(cooldown_secs=ECHO_COOLDOWN_SECS)
    metrics = TurnMetrics()

    transport = SoundDeviceTransport(
        params=SoundDeviceTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=PIPELINE_INPUT_SAMPLE_RATE,
            audio_out_sample_rate=PIPELINE_OUTPUT_SAMPLE_RATE,
            audio_in_channels=1,
            audio_out_channels=1,
            input_device_index=input_device,
            output_device_index=output_device,
        ),
        echo_gate=echo_gate,
    )

    stt = GroqSTTService(
        api_key=api_key,
        settings=GroqSTTService.Settings(
            model=DEFAULT_GROQ_STT_MODEL,
            language=stt_language,
        ),
    )

    llm = GroqLLMService(
        api_key=api_key,
        settings=GroqLLMService.Settings(
            model=DEFAULT_GROQ_LLM_MODEL,
            reasoning_effort="low",
        ),
    )

    tts = EdgeTTSProcessor(
        voice=voice,
        metrics=metrics,
        sample_rate=PIPELINE_OUTPUT_SAMPLE_RATE,
        recorder=recorder,
    )

    transcript_controller = TranscriptAndExitProcessor(
        metrics=metrics,
        voice=voice,
        recorder=recorder,
    )

    # Seed conversation context with custom persona + already-spoken opening greeting
    context = LLMContext(
        messages=[
            {"role": "system", "content": persona.system_instruction},
            {"role": "assistant", "content": persona.opening_greeting},
        ]
    )

    vad_analyzer = SileroVADAnalyzer(
        sample_rate=PIPELINE_INPUT_SAMPLE_RATE,
        params=VADParams(
            confidence=0.65,
            start_secs=VAD_START_SECS,
            stop_secs=VAD_STOP_SECS,
            min_volume=VAD_MIN_VOLUME,
        ),
    )

    # Half-duplex laptop mode: disable barge-in interruptions to pair cleanly with EchoGate
    user_aggregator_params = LLMUserAggregatorParams(
        vad_analyzer=vad_analyzer,
        user_turn_strategies=UserTurnStrategies(
            start=[VADUserTurnStartStrategy(enable_interruptions=False)],
        ),
    )

    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=user_aggregator_params,
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            transcript_controller,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=PIPELINE_INPUT_SAMPLE_RATE,
            audio_out_sample_rate=PIPELINE_OUTPUT_SAMPLE_RATE,
            enable_metrics=False,
        ),
        idle_timeout_secs=300,
    )

    @worker.event_handler("on_pipeline_started")
    async def on_pipeline_started(_worker: PipelineWorker, _frame: StartFrame) -> None:
        print("\n🎧 Live voice conversation started! Say 'stop' or 'exit' (or press Ctrl+C) to quit.")
        print("-" * 60, flush=True)
        print(f"🤖 Agent: {persona.opening_greeting}", flush=True)

        if recorder is not None:
            recorder.record_turn(
                "assistant",
                persona.opening_greeting,
                turn_type="opening_greeting",
            )
            await recorder.save_async()

        if prewarmed_pcm:
            # Lock gate immediately before queuing pre-warmed opening audio
            echo_gate.set_speaking(True)
            chunk_bytes = int(prewarmed_sr * 0.04) * 2
            greeting_frames: list[Frame] = [TTSStartedFrame()]
            for offset in range(0, len(prewarmed_pcm), chunk_bytes):
                greeting_frames.append(
                    TTSAudioRawFrame(
                        audio=prewarmed_pcm[offset : offset + chunk_bytes],
                        sample_rate=prewarmed_sr,
                        num_channels=1,
                    )
                )
            greeting_frames.append(TTSStoppedFrame())
            await worker.queue_frames(greeting_frames)

    runner = WorkerRunner(handle_sigint=True)
    await runner.add_workers(worker)
    try:
        await runner.run()
        if recorder is not None and getattr(runner, "_sig_task", None) is not None:
            recorder.set_status("interrupted")
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user. Shutting down cleanly...")
        if recorder is not None:
            recorder.set_status("interrupted")
    finally:
        if recorder is not None:
            saved_path = recorder.finalize(default_status="ended")
            print(f"\n💾 Conversation saved to: {saved_path}")
        print("👋 Voice agent session ended.")

    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-cost, ultra-low-latency Local Voice AI Agent (STT -> LLM -> TTS)"
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task or role description for the agent (prompted interactively if omitted).",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=None,
        help=f"Edge TTS voice name (e.g., {DEFAULT_ENGLISH_VOICE} or {DEFAULT_HINDI_VOICE}).",
    )
    parser.add_argument(
        "--language",
        choices=("en", "hi"),
        default=None,
        help="Force Whisper STT language (defaults to matching the selected voice).",
    )
    parser.add_argument(
        "--input-device",
        type=int,
        default=None,
        help="Optional sounddevice input device index (defaults to Windows default device=None).",
    )
    parser.add_argument(
        "--output-device",
        type=int,
        default=None,
        help="Optional sounddevice output device index (defaults to Windows default device=None).",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List all available audio input/output devices and exit.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run audio device, Silero VAD, in-memory Edge TTS, and EchoGate self-tests and exit.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help=(
            "File path or directory to save the conversation JSON "
            "(defaults to ./conversations/conversation_<timestamp>.json)."
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving the conversation to JSON.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose Pipecat debug logging.",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    configure_windows_console(debug=args.debug)

    if args.list_devices:
        list_audio_devices()
        return 0

    if args.check:
        voice = args.voice or DEFAULT_ENGLISH_VOICE
        return asyncio.run(run_self_check(args.input_device, args.output_device, voice))

    return asyncio.run(run_voice_agent(args))


if __name__ == "__main__":
    raise SystemExit(main())
