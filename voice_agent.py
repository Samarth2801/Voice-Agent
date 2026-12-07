import subprocess
import base64
import speech_recognition as sr
from faster_whisper import WhisperModel
import pyttsx3
import requests
import tempfile
import os
import time

# -------------------------------
# 1. SPEECH RECOGNITION
# -------------------------------

print("Loading Whisper model...")

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

recognizer = sr.Recognizer()
recognizer.pause_threshold = 0.8
recognizer.dynamic_energy_threshold = True


# -------------------------------
# 2. TEXT TO SPEECH
# -------------------------------

tts = pyttsx3.init()

tts.setProperty("rate", 165)
tts.setProperty("volume", 1.0)

# Find a female voice if installed
voices = tts.getProperty("voices")

print("\nAvailable voices:")

for i, voice in enumerate(voices):
    print(i, voice.name)

female_voice_found = False

for voice in voices:
    voice_info = (voice.name + " " + voice.id).lower()

    if any(name in voice_info for name in ["zira", "female", "woman"]):
        tts.setProperty("voice", voice.id)
        print("Female voice selected:", voice.name)
        female_voice_found = True
        break

if not female_voice_found:
    print("Female voice not found. Using default voice.")


# -------------------------------
# 3. OLLAMA CONFIGURATION
# -------------------------------

OLLAMA_URL = "http://localhost:11434/api/chat"

OLLAMA_MODEL = "llama3.2:3b"

messages = [
    {
        "role": "system",
        "content": """
        Your name is Ana.
        You are a friendly female AI voice assistant.

        You are developed by an engineering student at IIST.

        Speak naturally and politely.
        Keep your answers short and conversational.
        Answer according to the user's previous conversation.
        Do not use unnecessary markdown or complicated formatting.
        """
    }
]


# -------------------------------
# 4. SPEAK FUNCTION
# -------------------------------


def speak(text):
    print("Ana:", text)

    encoded_text = base64.b64encode(
        text.encode("utf-16le")
    ).decode("ascii")

    ps_script = f"""
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Speech

    $text = [Text.Encoding]::Unicode.GetString(
        [Convert]::FromBase64String('{encoded_text}')
    )

    $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $speaker.Volume = 100
    $speaker.Rate = 0

    $voices = $speaker.GetInstalledVoices() |
        Where-Object {{ $_.Enabled }}

    $voice = $voices |
        Where-Object {{ $_.VoiceInfo.Gender.ToString() -eq 'Female' }} |
        Select-Object -First 1

    if (-not $voice) {{
        $voice = $voices |
            Where-Object {{ $_.VoiceInfo.Name -match 'Zira|Aria|Jenny' }} |
            Select-Object -First 1
    }}

    if (-not $voice) {{
        throw 'No female voice installed on this computer.'
    }}

    $speaker.SelectVoice($voice.VoiceInfo.Name)
    Write-Output ('Using voice: ' + $voice.VoiceInfo.Name)
    $speaker.Speak($text)
    $speaker.Dispose()
    """

    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=180
    )

    if result.returncode != 0:
        print("TTS Error:", result.stderr)
    else:
        print(result.stdout)

# -------------------------------
# 5. LISTEN FUNCTION
# -------------------------------

def listen():

    with sr.Microphone() as source:

        print("\nListening...")

        audio = recognizer.listen(
            source,
            timeout=8,
            phrase_time_limit=20
        )

    temp_file = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as f:

            f.write(audio.get_wav_data())
            temp_file = f.name

        print("Recognizing speech...")

        segments, info = model.transcribe(
            temp_file,
            beam_size=5
        )

        text = " ".join(
            segment.text for segment in segments
        ).strip()

        print("You:", text)

        return text

    except Exception as e:

        print("STT ERROR:", repr(e))
        return ""

    finally:

        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


# -------------------------------
# 6. ASK OLLAMA
# -------------------------------

def ask_llm(user_text):

    messages.append({
        "role": "user",
        "content": user_text
    })

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        data = response.json()

        answer = data["message"]["content"].strip()

        messages.append({
            "role": "assistant",
            "content": answer
        })

        return answer

    except requests.exceptions.RequestException as e:

        print("OLLAMA ERROR:", repr(e))
        messages.pop()
        return "Sorry, I am unable to connect to my language model right now."

    except (KeyError, ValueError) as e:

        print("RESPONSE ERROR:", repr(e))
        messages.pop()
        return "Sorry, I could not understand the response."


# -------------------------------
# 7. MAIN CONVERSATION LOOP
# -------------------------------

def main():

    print("\nStarting Ana...")

    try:

        # Calibrate microphone once
        with sr.Microphone() as source:

            print("Adjusting microphone...")
            recognizer.adjust_for_ambient_noise(
                source,
                duration=1
            )

        print("Microphone ready!")

        # Initial greeting
        speak("Hello! I am Ana, an AI voice assistant from IIST. "
                "Dear parents, this is to inform you that your child "
                "has low attendance in college. "
                "May I speak with you regarding this?")

        while True:

            try:

                # Listen to user
                user_text = listen()

                if not user_text:
                    continue

                # Exit commands
                if user_text.lower() in [
                    "tata",
                    "goodbye",
                    "bye"
                ]:

                    speak("Goodbye! Have a nice day.")
                    break

                # Get response from Ollama
                print("\nThinking...")

                answer = ask_llm(user_text)

                # IMPORTANT: Speak every LLM response
                if answer:
                    speak(answer)

            except sr.WaitTimeoutError:

                print("No speech detected. Listening again...")
                continue

            except KeyboardInterrupt:

                print("\nStopping Ana...")
                break

            except Exception as e:

                print("MAIN LOOP ERROR:", repr(e))
                continue

    finally:

        tts.stop()
        print("Ana stopped.")


# -------------------------------
# 8. RUN PROGRAM
# -------------------------------

if __name__ == "__main__":
    main()
