const PRESETS = {
  iist: {
    agent_name: "Ana",
    speaking_from: "IIST",
    language: "auto",
    task_purpose:
      "Inform parents about their child's low attendance in college and speak with them politely regarding this.",
    talking_points: [
      "Inform parents that the student has low attendance in college",
      "Ask if they are available to discuss attendance and next steps",
      "Listen carefully and answer parents' questions politely",
    ],
    opening_line:
      "Hello! I am Ana, an AI voice assistant from IIST. Dear parents, this is to inform you that your child has low attendance in college. May I speak with you regarding this?",
    tone: "Friendly, polite, natural, and conversational",
    extra_instructions:
      "Keep your answers short and conversational. Do not use markdown, bullet points, or complicated formatting. Never repeat the initial greeting unnecessarily.",
  },
  custom: {
    agent_name: "Ana",
    speaking_from: "",
    language: "auto",
    task_purpose: "",
    talking_points: [],
    opening_line: "",
    tone: "Friendly, polite, natural, and conversational",
    extra_instructions:
      "Keep your answers short and conversational. Do not use unnecessary markdown or formatting.",
  },
};

const els = {
  ollamaBadge: document.getElementById("ollamaBadge"),
  whisperBadge: document.getElementById("whisperBadge"),
  voiceBadge: document.getElementById("voiceBadge"),
  heroRolePill: document.getElementById("heroRolePill"),
  heroNameDisplay: document.getElementById("heroNameDisplay"),
  heroBioDisplay: document.getElementById("heroBioDisplay"),
  quickMicHeroBtn: document.getElementById("quickMicHeroBtn"),
  configForm: document.getElementById("configForm"),
  agentName: document.getElementById("agentName"),
  resetNameBtn: document.getElementById("resetNameBtn"),
  speakingFrom: document.getElementById("speakingFrom"),
  languageSelect: document.getElementById("languageSelect"),
  segBtns: document.querySelectorAll(".seg-btn"),
  taskPurpose: document.getElementById("taskPurpose"),
  newPointInput: document.getElementById("newPointInput"),
  addPointBtn: document.getElementById("addPointBtn"),
  talkingPointsList: document.getElementById("talkingPointsList"),
  openingLine: document.getElementById("openingLine"),
  autoGreetingBtn: document.getElementById("autoGreetingBtn"),
  extraInstructions: document.getElementById("extraInstructions"),
  toneSelect: document.getElementById("toneSelect"),
  modelSelect: document.getElementById("modelSelect"),
  ttsVoiceSelect: document.getElementById("ttsVoiceSelect"),
  ttsRate: document.getElementById("ttsRate"),
  ttsRateValue: document.getElementById("ttsRateValue"),
  audioEnabledToggle: document.getElementById("audioEnabledToggle"),
  systemPromptPreview: document.getElementById("systemPromptPreview"),
  saveConfigBtn: document.getElementById("saveConfigBtn"),
  applyAndStartBtn: document.getElementById("applyAndStartBtn"),
  startBtnName: document.getElementById("startBtnName"),
  anaAvatar: document.getElementById("anaAvatar"),
  avatarLetter: document.getElementById("avatarLetter"),
  activePersonaTitle: document.getElementById("activePersonaTitle"),
  activePersonaSub: document.getElementById("activePersonaSub"),
  liveStageChip: document.getElementById("liveStageChip"),
  eqBars: document.getElementById("eqBars"),
  stopAudioBtn: document.getElementById("stopAudioBtn"),
  resetChatBtn: document.getElementById("resetChatBtn"),
  callStateDot: document.getElementById("callStateDot"),
  callStateText: document.getElementById("callStateText"),
  handsFreeToggle: document.getElementById("handsFreeToggle"),
  autoStopToggle: document.getElementById("autoStopToggle"),
  chatMessages: document.getElementById("chatMessages"),
  emptyState: document.getElementById("emptyState"),
  micLevelFill: document.getElementById("micLevelFill"),
  recordingTimer: document.getElementById("recordingTimer"),
  micBtn: document.getElementById("micBtn"),
  micBtnLabel: document.getElementById("micBtnLabel"),
  textChatForm: document.getElementById("textChatForm"),
  textMessageInput: document.getElementById("textMessageInput"),
  sendTextBtn: document.getElementById("sendTextBtn"),
  audioPlayer: document.getElementById("anaAudioPlayer"),
  toast: document.getElementById("toast"),
};

let talkingPoints = [];
let busy = false;
let callEnded = false;
let toastTimer = null;
let activeAudioCleanup = null;

// Mic / recording state
let isRecording = false;
let mediaStream = null;
let audioCtx = null;
let processorNode = null;
let sourceNode = null;
let recordedChunks = [];
let inputSampleRate = 48000;
let recordingStartTime = 0;
let lastSpeechTime = 0;
let speechDetected = false;
let timerInterval = null;

function showToast(msg, duration = 2600) {
  els.toast.textContent = msg;
  els.toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.add("hidden"), duration);
}

function getAgentName() {
  return els.agentName.value.trim() || "Ana";
}

function setLanguageValue(lang) {
  const valid = ["auto", "hinglish", "en"].includes(lang) ? lang : "auto";
  els.languageSelect.value = valid;
  els.segBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.lang === valid);
  });
}

function setCallState(mode, label) {
  els.callStateDot.className = "state-dot";
  els.anaAvatar.classList.remove("speaking", "listening");
  els.eqBars.classList.remove("speaking", "listening");
  els.liveStageChip.className = "live-chip";

  if (mode) {
    els.callStateDot.classList.add(mode);
    els.liveStageChip.classList.add(mode);
    if (mode === "speaking" || mode === "listening") {
      els.anaAvatar.classList.add(mode);
      els.eqBars.classList.add(mode);
    }
    els.liveStageChip.textContent = mode.toUpperCase();
  } else {
    els.liveStageChip.textContent = callEnded ? "ENDED" : "READY";
  }
  els.callStateText.textContent = label;
}

function collectConfig() {
  return {
    agent_name: getAgentName(),
    speaking_from: els.speakingFrom.value.trim(),
    language: els.languageSelect.value || "auto",
    task_purpose: els.taskPurpose.value.trim(),
    talking_points: talkingPoints.map((p) => p.trim()).filter(Boolean),
    opening_line: els.openingLine.value.trim(),
    tone: els.toneSelect.value,
    extra_instructions: els.extraInstructions.value.trim(),
    model: els.modelSelect.value || "llama3.2:3b",
    tts_voice: els.ttsVoiceSelect.value || "auto",
    tts_rate: Number(els.ttsRate.value || 0),
  };
}

function getLanguageRule(lang) {
  if (lang === "hinglish" || lang === "hi") {
    return "Language: Reply in casual, friendly Hinglish (easy Hindi + English mix, avoiding heavy formal Hindi).";
  }
  if (lang === "en") {
    return "Language: Reply ONLY in natural conversational English.";
  }
  return "Language: Bilingual (English + Hinglish) — automatically match the caller: reply in friendly Hinglish if they speak Hindi/Hinglish, or English if they speak English.";
}

function buildLocalPromptPreview() {
  const cfg = collectConfig();
  const lines = [`Your name is ${cfg.agent_name}.`];
  if (cfg.speaking_from) {
    lines.push(`You are speaking from ${cfg.speaking_from}.`);
  }
  lines.push("You are an AI voice assistant speaking on a live call.");
  lines.push(getLanguageRule(cfg.language));

  if (cfg.task_purpose) {
    lines.push("", "Your main task and goal:", cfg.task_purpose);
  }
  if (cfg.talking_points.length) {
    lines.push("", "Key topics and talking points you should cover:");
    cfg.talking_points.forEach((pt, idx) => lines.push(`${idx + 1}. ${pt}`));
  }
  if (cfg.extra_instructions) {
    lines.push("", "Additional user instructions and context:", cfg.extra_instructions);
  }
  lines.push(
    "",
    "Voice conversation rules:",
    `- Tone: ${cfg.tone}.`,
    "- Speak naturally and politely.",
    "- Keep your answers short, clear, and conversational for spoken playback."
  );

  els.systemPromptPreview.textContent = lines.join("\n");
  updatePersonaHeader();
}

function updatePersonaHeader() {
  const name = getAgentName();
  const from = els.speakingFrom.value.trim();
  const task = els.taskPurpose.value.trim();
  const langLabel =
    els.languageSelect.value === "hinglish" || els.languageSelect.value === "hi"
      ? "Hinglish"
      : els.languageSelect.value === "en"
      ? "English"
      : "Eng + Hinglish";

  els.startBtnName.textContent = name;
  const initial = name.charAt(0).toUpperCase();
  els.avatarLetter.textContent = initial;
  els.activePersonaTitle.textContent = from
    ? `${name} • ${from} (${langLabel})`
    : `${name} (${langLabel})`;
  els.activePersonaSub.textContent =
    task || "Add what Ana should do on the left, then start the call.";

  if (els.heroNameDisplay) {
    els.heroNameDisplay.textContent = name.toUpperCase();
  }
  if (els.heroRolePill) {
    els.heroRolePill.textContent = from
      ? `AI VOICE ASSISTANT • ${from.toUpperCase()} • ${langLabel.toUpperCase()}`
      : `AI VOICE ASSISTANT • ${langLabel.toUpperCase()}`;
  }
  if (els.heroBioDisplay) {
    const placePart = from ? `Speaking from ${from} — ` : "";
    els.heroBioDisplay.textContent = task
      ? `${placePart}${task}`
      : `${placePart}Configure my role, talking points, and greeting below to start a live Hinglish or English voice call.`;
  }
}

function renderTalkingPoints() {
  els.talkingPointsList.innerHTML = "";
  talkingPoints.forEach((point, idx) => {
    const li = document.createElement("li");
    li.className = "point-item";

    const num = document.createElement("span");
    num.className = "point-num";
    num.textContent = `${idx + 1}.`;

    const input = document.createElement("input");
    input.type = "text";
    input.id = `talkingPoint_${idx}`;
    input.name = `talkingPoint_${idx}`;
    input.setAttribute("aria-label", `Talking point ${idx + 1}`);
    input.className = "point-input";
    input.value = point;
    input.placeholder = "Talking point...";
    input.addEventListener("input", () => {
      talkingPoints[idx] = input.value;
      buildLocalPromptPreview();
    });

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "point-remove";
    removeBtn.title = "Remove point";
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", () => {
      talkingPoints.splice(idx, 1);
      renderTalkingPoints();
      buildLocalPromptPreview();
    });

    li.append(num, input, removeBtn);
    els.talkingPointsList.appendChild(li);
  });
}

function addTalkingPoint() {
  const val = els.newPointInput.value.trim();
  if (!val) return;
  talkingPoints.push(val);
  els.newPointInput.value = "";
  renderTalkingPoints();
  buildLocalPromptPreview();
}

function generateOpeningLine() {
  const name = getAgentName();
  const from = els.speakingFrom.value.trim();
  const task = els.taskPurpose.value.trim();
  const lang = els.languageSelect.value;

  if (lang === "hinglish" || lang === "hi") {
    let intro = `Hello! Main ${name} bol rahi hoon`;
    if (from) intro += ` ${from} se`;
    intro += ".";
    if (task) {
      els.openingLine.value = `${intro} ${task} Kya abhi baat karne ka sahi time hai?`;
    } else {
      els.openingLine.value = `${intro} Bataiye, main aapki kya help kar sakti hoon?`;
    }
  } else {
    let intro = `Hello! I am ${name}, an AI voice assistant`;
    if (from) intro += ` from ${from}`;
    intro += ".";
    if (task) {
      els.openingLine.value = `${intro} ${task} May I speak with you regarding this?`;
    } else {
      els.openingLine.value = `${intro} How can I help you today?`;
    }
  }
  buildLocalPromptPreview();
}

function applyConfigToForm(cfg) {
  els.agentName.value = cfg.agent_name || "Ana";
  els.speakingFrom.value = cfg.speaking_from || "";
  setLanguageValue(cfg.language === "hi" ? "hinglish" : cfg.language || "auto");
  els.taskPurpose.value = cfg.task_purpose || "";
  talkingPoints = Array.isArray(cfg.talking_points) ? [...cfg.talking_points] : [];
  els.openingLine.value = cfg.opening_line || "";
  els.extraInstructions.value = cfg.extra_instructions || "";
  if (cfg.tone) els.toneSelect.value = cfg.tone;
  if (cfg.model && [...els.modelSelect.options].some((o) => o.value === cfg.model)) {
    els.modelSelect.value = cfg.model;
  }
  if (
    cfg.tts_voice &&
    [...els.ttsVoiceSelect.options].some((o) => o.value === cfg.tts_voice)
  ) {
    els.ttsVoiceSelect.value = cfg.tts_voice;
  }
  if (cfg.tts_rate !== undefined) {
    els.ttsRate.value = cfg.tts_rate;
    els.ttsRateValue.textContent = String(cfg.tts_rate);
  }
  renderTalkingPoints();
  buildLocalPromptPreview();
}

function formatTimeNow() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function appendMessage(role, text, audioUrl = null) {
  if (els.emptyState) {
    els.emptyState.classList.add("hidden");
  }
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;

  const meta = document.createElement("div");
  meta.className = "msg-meta";

  const avatar = document.createElement("span");
  avatar.className = "msg-avatar";
  avatar.textContent = role === "user" ? "U" : getAgentName().charAt(0).toUpperCase();

  const label = document.createElement("span");
  label.textContent = role === "user" ? "You" : getAgentName();

  const timeSpan = document.createElement("span");
  timeSpan.className = "msg-time";
  timeSpan.textContent = formatTimeNow();

  meta.append(avatar, label, timeSpan);

  if (role === "assistant") {
    const replayBtn = document.createElement("button");
    replayBtn.type = "button";
    replayBtn.className = "replay-btn";
    replayBtn.textContent = "🔊 Play";
    replayBtn.addEventListener("click", () => playMessageAudio(text, audioUrl, false));
    meta.appendChild(replayBtn);
  }

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = text;

  wrapper.append(meta, bubble);
  els.chatMessages.appendChild(wrapper);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

function stopAudioPlayback() {
  if (activeAudioCleanup) {
    activeAudioCleanup(false);
    activeAudioCleanup = null;
  }
  els.audioPlayer.pause();
  els.audioPlayer.currentTime = 0;
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  els.stopAudioBtn.classList.add("hidden");
  if (!isRecording && !busy) {
    setCallState("", callEnded ? "Call ended" : "Idle — Ready for your reply");
  }
}

function speakWithBrowserFallback(text, allowHandsFreeNext = false) {
  if (!("speechSynthesis" in window)) {
    if (allowHandsFreeNext && els.handsFreeToggle.checked && !callEnded) {
      startRecording();
    }
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const hasHindi = /[\u0900-\u097F]/.test(text);
    utter.lang =
      hasHindi || els.languageSelect.value === "hinglish" ? "hi-IN" : "en-IN";
    els.stopAudioBtn.classList.remove("hidden");
    setCallState("speaking", `${getAgentName()} is speaking...`);

    const finish = (triggerNext = true) => {
      utter.onend = null;
      utter.onerror = null;
      activeAudioCleanup = null;
      els.stopAudioBtn.classList.add("hidden");
      if (!isRecording && !busy) {
        setCallState("", callEnded ? "Call ended" : "Idle — Your turn to speak");
      }
      resolve();
      if (triggerNext && allowHandsFreeNext && els.handsFreeToggle.checked && !callEnded) {
        setTimeout(() => {
          if (!isRecording && !busy && !callEnded) {
            startRecording();
          }
        }, 350);
      }
    };

    activeAudioCleanup = finish;
    utter.onend = () => finish(true);
    utter.onerror = () => finish(true);
    window.speechSynthesis.speak(utter);
  });
}

async function playMessageAudio(text, existingUrl = null, allowHandsFreeNext = false) {
  if (activeAudioCleanup) {
    activeAudioCleanup(false);
    activeAudioCleanup = null;
  }
  els.audioPlayer.pause();

  if (!els.audioEnabledToggle.checked) {
    if (allowHandsFreeNext && els.handsFreeToggle.checked && !callEnded) {
      startRecording();
    }
    return;
  }

  let url = existingUrl;
  if (!url) {
    try {
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (res.ok) {
        const data = await res.json();
        url = data.audio_url;
      }
    } catch {
      url = null;
    }
  }

  if (!url) {
    await speakWithBrowserFallback(text, allowHandsFreeNext);
    return;
  }

  return new Promise((resolve) => {
    const audio = els.audioPlayer;
    audio.src = url;
    els.stopAudioBtn.classList.remove("hidden");
    setCallState("speaking", `${getAgentName()} is speaking...`);

    const finish = (triggerNext = true) => {
      audio.onended = null;
      audio.onerror = null;
      activeAudioCleanup = null;
      els.stopAudioBtn.classList.add("hidden");
      if (!isRecording && !busy) {
        setCallState("", callEnded ? "Call ended" : "Idle — Your turn to speak");
      }
      resolve();
      if (triggerNext && allowHandsFreeNext && els.handsFreeToggle.checked && !callEnded) {
        setTimeout(() => {
          if (!isRecording && !busy && !callEnded) {
            startRecording();
          }
        }, 350);
      }
    };

    activeAudioCleanup = finish;
    audio.onended = () => finish(true);
    audio.onerror = () => finish(true);
    audio.play().catch(() => finish(true));
  });
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();

    if (data.ollama_connected) {
      els.ollamaBadge.className = "pill ok";
      els.ollamaBadge.innerHTML = `<span class="dot"></span> Ollama: Connected`;
      if (Array.isArray(data.ollama_models) && data.ollama_models.length) {
        const current = els.modelSelect.value;
        els.modelSelect.innerHTML = "";
        data.ollama_models.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          els.modelSelect.appendChild(opt);
        });
        if ([...els.modelSelect.options].some((o) => o.value === current)) {
          els.modelSelect.value = current;
        }
      }
    } else {
      els.ollamaBadge.className = "pill err";
      els.ollamaBadge.innerHTML = `<span class="dot"></span> Ollama: Offline`;
    }

    if (data.whisper_status === "ready") {
      els.whisperBadge.className = "pill ok";
      els.whisperBadge.innerHTML = `<span class="dot"></span> Whisper STT: Ready`;
    } else if (data.whisper_status === "error") {
      els.whisperBadge.className = "pill err";
      els.whisperBadge.innerHTML = `<span class="dot"></span> Whisper STT: Error`;
    } else {
      els.whisperBadge.className = "pill";
      els.whisperBadge.innerHTML = `<span class="dot"></span> Whisper STT: Loading...`;
      setTimeout(loadHealth, 2500);
    }

    if (Array.isArray(data.tts_voices) && data.tts_voices.length) {
      const currentVoice = els.ttsVoiceSelect.value;
      els.ttsVoiceSelect.innerHTML =
        '<option value="auto">Auto (Swara Hinglish / Neerja Eng)</option>';
      data.tts_voices.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.name;
        opt.textContent = v.label || `${v.name} (${v.gender})`;
        els.ttsVoiceSelect.appendChild(opt);
      });
      if ([...els.ttsVoiceSelect.options].some((o) => o.value === currentVoice)) {
        els.ttsVoiceSelect.value = currentVoice;
      }
      els.voiceBadge.className = "pill ok";
      els.voiceBadge.innerHTML = `<span class="dot"></span> Voice: Hinglish + Eng Ready`;
    } else {
      els.voiceBadge.className = "pill err";
      els.voiceBadge.innerHTML = `<span class="dot"></span> Voice: Not Found`;
    }
  } catch {
    els.ollamaBadge.className = "pill err";
  }
}

async function loadInitialConfig() {
  const res = await fetch("/api/config");
  const data = await res.json();
  applyConfigToForm(data.config);
  els.systemPromptPreview.textContent = data.system_prompt;

  if (Array.isArray(data.messages) && data.messages.length) {
    els.chatMessages.innerHTML = "";
    data.messages.forEach((m) => appendMessage(m.role, m.content));
  }
}

async function saveConfigOnly(e) {
  e.preventDefault();
  const cfg = collectConfig();
  if (!els.agentName.value.trim()) {
    els.agentName.value = "Ana";
  }
  const res = await fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  const data = await res.json();
  els.systemPromptPreview.textContent = data.system_prompt;
  updatePersonaHeader();
  showToast("Settings saved!");
}

async function startNewCall() {
  if (busy) return;
  stopAudioPlayback();
  if (isRecording) stopRecording(true);

  if (!els.agentName.value.trim()) {
    els.agentName.value = "Ana";
  }
  const cfg = collectConfig();

  busy = true;
  els.applyAndStartBtn.disabled = true;
  setCallState("thinking", `Starting call as ${cfg.agent_name}...`);

  let greetingText = "";
  let audioUrl = null;

  try {
    const res = await fetch("/api/session/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    });
    if (!res.ok) {
      throw new Error("Failed to start session");
    }
    const data = await res.json();
    callEnded = false;
    els.systemPromptPreview.textContent = data.system_prompt;
    updatePersonaHeader();

    els.chatMessages.innerHTML = "";
    greetingText = data.greeting_text;
    audioUrl = data.audio_url;
    appendMessage("assistant", greetingText, audioUrl);
    showToast(`${cfg.agent_name} is live!`);
  } catch (err) {
    showToast(`Error: ${err.message}`);
    setCallState("", "Error starting session");
  } finally {
    busy = false;
    els.applyAndStartBtn.disabled = false;
  }

  if (greetingText) {
    playMessageAudio(greetingText, audioUrl, true);
  }
}

async function sendTextMessage(text) {
  const cleaned = text.trim();
  if (!cleaned || busy) return false;
  stopAudioPlayback();
  if (isRecording) stopRecording(true);

  busy = true;
  els.sendTextBtn.disabled = true;
  els.micBtn.disabled = true;
  appendMessage("user", cleaned);
  setCallState("thinking", `${getAgentName()} is thinking...`);

  let replyText = "";
  let audioUrl = null;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: cleaned,
        speak: els.audioEnabledToggle.checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Chat error");
    }
    callEnded = Boolean(data.ended);
    replyText = data.assistant_text;
    audioUrl = data.audio_url;
    appendMessage("assistant", replyText, audioUrl);
  } catch (err) {
    showToast(err.message);
    setCallState("", "Connection error — check Ollama");
  } finally {
    busy = false;
    els.sendTextBtn.disabled = false;
    els.micBtn.disabled = false;
  }

  if (replyText) {
    playMessageAudio(replyText, audioUrl, !callEnded);
  }
  return true;
}

// ---------------------------
// WAV ENCODING & MIC CAPTURE
// ---------------------------

function downsampleTo16k(float32Buffer, sourceRate) {
  if (sourceRate === 16000) return float32Buffer;
  const ratio = sourceRate / 16000;
  const newLength = Math.round(float32Buffer.length / ratio);
  const result = new Float32Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < float32Buffer.length; i++) {
      accum += float32Buffer[i];
      count++;
    }
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

function encodeWav16k(chunks, sourceRate) {
  let totalLength = 0;
  for (const c of chunks) totalLength += c.length;
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }

  const samples = downsampleTo16k(merged, sourceRate);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeStr = (pos, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(pos + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 16000 * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let idx = 44;
  for (let i = 0; i < samples.length; i++, idx += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function startRecording() {
  if (isRecording || busy) return;
  stopAudioPlayback();

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    showToast("Microphone permission denied or unavailable.");
    return;
  }

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  inputSampleRate = audioCtx.sampleRate;
  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  processorNode = audioCtx.createScriptProcessor(4096, 1, 1);

  recordedChunks = [];
  isRecording = true;
  recordingStartTime = Date.now();
  lastSpeechTime = Date.now();
  speechDetected = false;

  els.micBtn.classList.add("recording");
  els.micBtnLabel.textContent = "Stop";
  setCallState("listening", "Listening to your microphone...");

  processorNode.onaudioprocess = (event) => {
    if (!isRecording) return;
    const channelData = event.inputBuffer.getChannelData(0);
    recordedChunks.push(new Float32Array(channelData));

    let sumSq = 0;
    for (let i = 0; i < channelData.length; i++) {
      sumSq += channelData[i] * channelData[i];
    }
    const rms = Math.sqrt(sumSq / channelData.length);
    const pct = Math.min(100, Math.round(rms * 420));
    els.micLevelFill.style.width = `${pct}%`;

    const now = Date.now();
    if (rms > 0.018) {
      speechDetected = true;
      lastSpeechTime = now;
    }

    const elapsed = now - recordingStartTime;
    if (els.autoStopToggle.checked && speechDetected && now - lastSpeechTime > 1500) {
      stopRecording(false);
    } else if (elapsed > 20000) {
      stopRecording(false);
    }
  };

  sourceNode.connect(processorNode);
  processorNode.connect(audioCtx.destination);

  clearInterval(timerInterval);
  timerInterval = setInterval(() => {
    const secs = ((Date.now() - recordingStartTime) / 1000).toFixed(1);
    els.recordingTimer.textContent = `Listening ${secs}s`;
  }, 150);
}

async function stopRecording(discard = false) {
  if (!isRecording) return;
  isRecording = false;
  clearInterval(timerInterval);

  els.micBtn.classList.remove("recording");
  els.micBtnLabel.textContent = "Speak";
  els.micLevelFill.style.width = "0%";
  els.recordingTimer.textContent = "Mic idle";

  if (processorNode) {
    processorNode.disconnect();
    processorNode.onaudioprocess = null;
  }
  if (sourceNode) sourceNode.disconnect();
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
  }
  if (audioCtx) {
    await audioCtx.close().catch(() => {});
  }

  const chunks = recordedChunks;
  recordedChunks = [];

  if (discard || !chunks.length) {
    setCallState("", "Idle");
    return;
  }

  const wavBlob = encodeWav16k(chunks, inputSampleRate);
  await sendVoiceTurn(wavBlob);
}

async function sendVoiceTurn(wavBlob) {
  busy = true;
  els.micBtn.disabled = true;
  els.sendTextBtn.disabled = true;
  setCallState("thinking", "Transcribing with Whisper & thinking...");

  let replyText = "";
  let audioUrl = null;
  let emptySpeech = false;

  try {
    const formData = new FormData();
    formData.append("audio", wavBlob, "recording.wav");
    const speakFlag = els.audioEnabledToggle.checked ? "true" : "false";
    const res = await fetch(`/api/voice-turn?speak=${speakFlag}`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Voice processing failed");
    }

    if (!data.user_text) {
      emptySpeech = true;
      setCallState("", "No speech detected — try speaking again");
    } else {
      callEnded = Boolean(data.ended);
      replyText = data.assistant_text;
      audioUrl = data.audio_url;
      appendMessage("user", data.user_text);
      appendMessage("assistant", replyText, audioUrl);
    }
  } catch (err) {
    showToast(err.message);
    setCallState("", "Voice turn error");
  } finally {
    busy = false;
    els.micBtn.disabled = false;
    els.sendTextBtn.disabled = false;
  }

  if (emptySpeech && els.handsFreeToggle.checked && !callEnded) {
    setTimeout(() => startRecording(), 350);
  } else if (replyText) {
    playMessageAudio(replyText, audioUrl, !callEnded);
  }
}

// ---------------------------
// EVENT LISTENERS
// ---------------------------

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const preset = PRESETS[btn.dataset.preset];
    if (!preset) return;
    applyConfigToForm({ ...collectConfig(), ...preset });
    showToast(`Loaded "${btn.textContent}" template`);
  });
});

els.segBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    setLanguageValue(btn.dataset.lang);
    buildLocalPromptPreview();
  });
});

els.resetNameBtn.addEventListener("click", () => {
  els.agentName.value = "Ana";
  buildLocalPromptPreview();
});

[
  els.agentName,
  els.speakingFrom,
  els.languageSelect,
  els.taskPurpose,
  els.openingLine,
  els.extraInstructions,
  els.toneSelect,
].forEach((el) => {
  el.addEventListener("input", buildLocalPromptPreview);
  el.addEventListener("change", buildLocalPromptPreview);
});

els.ttsRate.addEventListener("input", () => {
  els.ttsRateValue.textContent = els.ttsRate.value;
});

els.addPointBtn.addEventListener("click", addTalkingPoint);
els.newPointInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    addTalkingPoint();
  }
});

els.autoGreetingBtn.addEventListener("click", generateOpeningLine);
els.configForm.addEventListener("submit", saveConfigOnly);
els.applyAndStartBtn.addEventListener("click", startNewCall);
els.stopAudioBtn.addEventListener("click", stopAudioPlayback);

els.resetChatBtn.addEventListener("click", async () => {
  stopAudioPlayback();
  if (isRecording) stopRecording(true);
  await fetch("/api/session/reset", { method: "POST" });
  callEnded = false;
  els.chatMessages.innerHTML = "";
  els.chatMessages.appendChild(els.emptyState);
  els.emptyState.classList.remove("hidden");
  setCallState("", "Chat cleared");
});

els.micBtn.addEventListener("click", () => {
  if (isRecording) {
    stopRecording(false);
  } else {
    startRecording();
  }
});

if (els.quickMicHeroBtn) {
  els.quickMicHeroBtn.addEventListener("click", () => {
    els.micBtn.click();
  });
}

els.textChatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (busy) return;
  const txt = els.textMessageInput.value;
  if (!txt.trim()) return;
  els.textMessageInput.value = "";
  await sendTextMessage(txt);
});

// Initialize
(async function init() {
  await loadHealth();
  await loadInitialConfig();
})();
