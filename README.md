# Voice Agent (Ana Voice Studio)

A local AI voice calling assistant powered by **Ollama (`llama3.2:3b`)**, **Faster-Whisper (STT)**, and **Edge Neural TTS / Windows SAPI5**, with both a CLI script and a customizable localhost Web Studio UI.

## Features

- **Customizable Persona (`Ana` by default)**: Set the agent name, where she is speaking from (e.g., IIST), her main task/goal, talking points, first greeting, tone, and extra rules.
- **English & Hinglish Support**: Supports `Auto (Mix)`, `Hinglish`, and `English` conversation modes with automatic Indian neural voice selection (`hi-IN-SwaraNeural` / `en-IN-NeerjaNeural`) and offline SAPI5 fallback.
- **Live Voice & Text Chat**: Browser microphone capture (16 kHz WAV) with auto-stop silence detection, hands-free loop mode, audio playback controls, and text chat.
- **CLI Mode Included**: Original `voice_agent.py` terminal voice loop is preserved.

## Prerequisites

1. Python 3.10+
2. [Ollama](https://ollama.com/) running locally (`http://localhost:11434`) with a chat model pulled (default: `llama3.2:3b`):
   ```bash
   ollama pull llama3.2:3b
   ```

## Setup & Run

```bash
pip install -r requirements.txt
python web_app.py
```

Then open **http://127.0.0.1:8000/** in your browser (or double-click `start_web.bat` on Windows).

To run the standalone CLI assistant:
```bash
python voice_agent.py
```

---

## Ultra-Low-Latency Pipecat + Groq Voice Agent (`local_voice_agent.py`)

A standalone, zero-cost real-time **STT → LLM → TTS** pipeline built with **Pipecat**, **Silero VAD**, **Groq** (`whisper-large-v3-turbo` + `openai/gpt-oss-20b`), **Edge TTS** (`en-IN-NeerjaNeural` / `hi-IN-SwaraNeural`), and a Python 3.14-compatible **`SoundDeviceTransport`** (no `PyAudio` build required on Windows).

### Highlights

- **Dynamic Persona & Checklist Setup**: Enter any task/role description at startup to generate a custom voice-optimized system instruction, pre-warmed opening greeting, and background checklist.
- **Streaming In-Memory TTS**: `EdgeTTSProcessor` synthesizes sentence-by-sentence directly in RAM (`io.BytesIO` + `soundfile`) with zero temporary `.wav`/`.mp3` files written to disk.
- **Half-Duplex Anti-Echo Gate**: Mutes microphone capture during speaker playback plus a 200ms cooldown to prevent laptop loudspeaker self-triggering.
- **JSON Conversation Export**: Automatically saves session metadata, chronological turns, and per-turn latency metrics (`STT`, `LLM 1st-sentence`, `TTS`, `Total E2E`) to `conversations/conversation_<timestamp>.json` (customizable via `--save-json` or disabled via `--no-save`).

### Setup & Run (`local_voice_agent.py`)

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\pip install -r requirements-local.txt
   pip install -r requirements-local.txt
   ```
2. Copy `.env.example` to `.env` and add your free Groq API key from https://console.groq.com/keys:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
3. Run hardware & pipeline self-checks or launch the agent:
   ```bash
   python local_voice_agent.py --check
   python local_voice_agent.py
   ```
