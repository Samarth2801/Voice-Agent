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
