const PRESETS = {
  formbharo: {
    agent_name: "Ana",
    speaking_from: "ARMMAN Maternal Health",
    preset: "formbharo",
    mode: "formbharo",
    language: "hinglish",
    task_purpose:
      "FormBharo: Conduct a friendly Hindi/Hinglish voice call to fill the 12-field ARMMAN maternal and child health enrollment form one question at a time.",
    talking_points: [
      "Full Name & Anganwadi / Clinic Name",
      "District (Kamrup Metropolitan, Gaya, Leh, Mayurbhanj, Dakshina Kannada)",
      "Pregnancy Status -> Gestational Age OR Child's Name & Date of Birth",
      "Clinic Phone & WhatsApp Number + Aadhaar Last 4 Digits (optional)",
    ],
    opening_line:
      "Namaste! Yeh ek muft maatru aur shishu swasthya seva ki automated call hai. Aapki di gayi saari jaankari surakshit rahegi. Kripya apna poora naam batayein.",
    tone: "Friendly, polite, natural, and conversational",
    extra_instructions:
      "Ask one clear question at a time. Never use markdown, bullet points, or emojis.",
  },
  iist: {
    agent_name: "Ana",
    speaking_from: "IIST",
    preset: "iist",
    mode: "chat",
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
    preset: "custom",
    mode: "auto",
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
  llmEngineBadge: document.getElementById("llmEngineBadge"),
  whisperBadge: document.getElementById("whisperBadge"),
  voiceBadge: document.getElementById("voiceBadge"),
  heroRolePill: document.getElementById("heroRolePill"),
  heroProgressBadge: document.getElementById("heroProgressBadge"),
  heroNameDisplay: document.getElementById("heroNameDisplay"),
  heroBioDisplay: document.getElementById("heroBioDisplay"),
  quickMicHeroBtn: document.getElementById("quickMicHeroBtn"),
  scaleBtns: document.querySelectorAll(".scale-btn"),
  configForm: document.getElementById("configForm"),
  agentName: document.getElementById("agentName"),
  resetNameBtn: document.getElementById("resetNameBtn"),
  speakingFrom: document.getElementById("speakingFrom"),
  modeSelect: document.getElementById("modeSelect"),
  providerSelect: document.getElementById("providerSelect"),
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
  // FormBharo progress panel elements
  fbTaskTitle: document.getElementById("fbTaskTitle"),
  fbPipelineSub: document.getElementById("fbPipelineSub"),
  fbPercentBig: document.getElementById("fbPercentBig"),
  fbProgressBar: document.getElementById("fbProgressBar"),
  fbCapturedCount: document.getElementById("fbCapturedCount"),
  fbRemainingCount: document.getElementById("fbRemainingCount"),
  fbSkippedCount: document.getElementById("fbSkippedCount"),
  fbRetriesCount: document.getElementById("fbRetriesCount"),
  fbActiveBanner: document.getElementById("fbActiveBanner"),
  fbActiveFieldLabel: document.getElementById("fbActiveFieldLabel"),
  fbTurnsCount: document.getElementById("fbTurnsCount"),
  fbFieldsList: document.getElementById("fbFieldsList"),
  fbLatencyRow: document.getElementById("fbLatencyRow"),
  fbJsonPath: document.getElementById("fbJsonPath"),
};

let talkingPoints = [];
let activePreset = "formbharo";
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

function applyUiScale(scale) {
  const valid = scale === "xl" ? "xl" : "lg";
  document.documentElement.setAttribute("data-ui-scale", valid);
  localStorage.setItem("voice_studio_ui_scale", valid);
  els.scaleBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.scale === valid);
  });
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
    preset: activePreset,
    mode: els.modeSelect.value || "auto",
    provider: els.providerSelect.value || "auto",
    language: els.languageSelect.value || "auto",
    task_purpose: els.taskPurpose.value.trim(),
    talking_points: talkingPoints.map((p) => p.trim()).filter(Boolean),
    opening_line: els.openingLine.value.trim(),
    tone: els.toneSelect.value,
    extra_instructions: els.extraInstructions.value.trim(),
    model: els.modelSelect.value || "openai/gpt-oss-20b",
    tts_voice: els.ttsVoiceSelect.value || "auto",
    tts_rate: Number(els.ttsRate.value || 0),
  };
}

function getLanguageRule(lang) {
  if (lang === "hinglish" || lang === "hi") {
    return "Language: Reply in casual, friendly Hinglish / Hindi.";
  }
  if (lang === "en") {
    return "Language: Reply ONLY in natural conversational English.";
  }
  return "Language: Match caller automatically (English or Hinglish).";
}

function buildLocalPromptPreview() {
  const cfg = collectConfig();
  const lines = [`Your name is ${cfg.agent_name}.`];
  if (cfg.speaking_from) lines.push(`Speaking from: ${cfg.speaking_from}.`);
  lines.push(`Mode: ${cfg.mode.toUpperCase()} | Engine: ${cfg.provider.toUpperCase()}`);
  lines.push(getLanguageRule(cfg.language));
  if (cfg.task_purpose) lines.push("", "Task:", cfg.task_purpose);
  if (cfg.talking_points.length) {
    lines.push("", "Fields / Talking Points:");
    cfg.talking_points.forEach((pt, idx) => lines.push(`${idx + 1}. ${pt}`));
  }
  if (cfg.extra_instructions) lines.push("", "Extra instructions:", cfg.extra_instructions);

  els.systemPromptPreview.textContent = lines.join("\n");
  updatePersonaHeader();
}

function updatePersonaHeader() {
  const name = getAgentName();
  const from = els.speakingFrom.value.trim();
  const task = els.taskPurpose.value.trim();
  const mode = els.modeSelect.value;
  const langLabel =
    els.languageSelect.value === "hinglish" || els.languageSelect.value === "hi"
      ? "Hinglish"
      : els.languageSelect.value === "en"
      ? "English"
      : "Eng + Hinglish";

  els.startBtnName.textContent = name;
  els.avatarLetter.textContent = name.charAt(0).toUpperCase();
  els.activePersonaTitle.textContent = from
    ? `${name} • ${from} (${langLabel})`
    : `${name} (${langLabel})`;
  els.activePersonaSub.textContent =
    task || "Configure task on the left, then start the call.";

  if (els.heroNameDisplay) els.heroNameDisplay.textContent = name.toUpperCase();
  if (els.heroRolePill) {
    const modeTag = mode === "formbharo" ? "FORMBHARO" : mode === "form" ? "FORM AGENT" : "VOICE AGENT";
    els.heroRolePill.textContent = from
      ? `${modeTag} • ${from.toUpperCase()} • ${langLabel.toUpperCase()}`
      : `${modeTag} • ${langLabel.toUpperCase()}`;
  }
  if (els.heroBioDisplay) {
    const placePart = from ? `Speaking from ${from} — ` : "";
    els.heroBioDisplay.textContent = task
      ? `${placePart}${task}`
      : `${placePart}Configure your task, language, and greeting below to start a live voice session.`;
  }
}

function formatFieldStatusLabel(status) {
  switch (status) {
    case "captured":
      return { text: "Captured", cls: "captured" };
    case "active":
      return { text: "Asking Now", cls: "active" };
    case "skipped_inactive":
      return { text: "Branch Skipped", cls: "skipped" };
    case "skipped_by_user":
      return { text: "User Skipped", cls: "skipped" };
    case "skipped_max_retries":
      return { text: "Max Retries", cls: "skipped" };
    default:
      return { text: "Pending", cls: "" };
  }
}

function renderFormProgress(progress, jsonPath, lastMetrics) {
  if (!progress) return;

  els.fbTurnsCount.textContent = `${progress.turns_count || 0} turns`;

  if (jsonPath) {
    const parts = jsonPath.split(/[\\/]/);
    els.fbJsonPath.textContent = parts.slice(-2).join("/");
    els.fbJsonPath.title = jsonPath;
  } else {
    els.fbJsonPath.textContent = "Ready (saves automatically on start)";
  }

  if (lastMetrics && Object.keys(lastMetrics).length) {
    const segs = [];
    if (lastMetrics.stt !== undefined) segs.push(`STT ${Math.round(lastMetrics.stt)}ms`);
    if (lastMetrics.llm !== undefined) segs.push(`LLM ${Math.round(lastMetrics.llm)}ms`);
    if (lastMetrics.tts !== undefined) segs.push(`TTS ${Math.round(lastMetrics.tts)}ms`);
    if (lastMetrics.total_e2e !== undefined) segs.push(`E2E ${Math.round(lastMetrics.total_e2e)}ms`);
    const evtText = progress.last_events && progress.last_events.length
      ? ` | ${progress.last_events[0]}`
      : "";
    els.fbLatencyRow.textContent = `${segs.join(" • ")}${evtText}`;
  } else {
    els.fbLatencyRow.textContent = "Latency: waiting for turn";
  }

  if (!progress.enabled) {
    els.fbTaskTitle.textContent = "Conversational Voice Mode";
    els.fbPipelineSub.textContent = "Free-form conversational agent (JSON transcript saved)";
    els.fbPercentBig.textContent = `${progress.turns_count || 0}t`;
    els.fbProgressBar.style.width = progress.turns_count ? "100%" : "0%";
    els.fbCapturedCount.textContent = `${progress.turns_count || 0}`;
    els.fbRemainingCount.textContent = "Open";
    els.fbSkippedCount.textContent = "0";
    els.fbRetriesCount.textContent = "0";
    els.fbActiveFieldLabel.textContent = "Open Conversation (switch to FormBharo preset for 12-field tracking)";
    els.heroProgressBadge.textContent = `Chat Mode • ${progress.turns_count || 0} Turns • JSON Saved`;
    els.fbFieldsList.innerHTML = "";
    const info = document.createElement("div");
    info.className = "fb-field-card";
    info.innerHTML =
      '<div class="fb-field-title">Conversational Task Active</div><div class="fb-field-hint">Select <strong>FormBharo (12-Field ARMMAN)</strong> or choose <strong>Custom Structured Form</strong> mode to track exact field-by-field completion %.</div>';
    els.fbFieldsList.appendChild(info);
    return;
  }

  const pct = Number(progress.percent || 0);
  const doneCount = (progress.captured_count || 0) + (progress.skipped_user_count || 0);
  const totalActive = progress.active_total || progress.total_schema_fields || 0;

  els.fbTaskTitle.textContent = progress.title || "FormBharo Enrollment";
  els.fbPipelineSub.textContent = "EXTRACT LLM → Rule-Based Validator → REPLY LLM";
  els.fbPercentBig.textContent = `${pct}%`;
  els.fbProgressBar.style.width = `${pct}%`;
  els.fbCapturedCount.textContent = `${progress.captured_count} / ${totalActive}`;
  els.fbRemainingCount.textContent = String(progress.remaining_count ?? 0);
  els.fbSkippedCount.textContent = String(
    (progress.skipped_user_count || 0) + (progress.skipped_inactive_count || 0)
  );
  els.fbRetriesCount.textContent = String(progress.retries_total ?? 0);

  if (progress.outcome === "completed") {
    els.fbActiveFieldLabel.textContent = "All required fields captured — Completed!";
    els.heroProgressBadge.textContent = `100% Complete • ${progress.captured_count}/${totalActive} Fields`;
  } else if (progress.outcome === "incomplete") {
    els.fbActiveFieldLabel.textContent = "Ended (retry limit reached on required field)";
    els.heroProgressBadge.textContent = `${pct}% • Incomplete (${doneCount}/${totalActive})`;
  } else {
    els.fbActiveFieldLabel.textContent = progress.active_field_label || "Waiting to start";
    els.heroProgressBadge.textContent = `${pct}% Complete • ${progress.captured_count} / ${totalActive} Fields (${progress.remaining_count} left)`;
  }

  els.fbFieldsList.innerHTML = "";
  (progress.fields || []).forEach((f) => {
    const card = document.createElement("div");
    card.className = `fb-field-card status-${f.status}`;

    const top = document.createElement("div");
    top.className = "fb-field-top";

    const left = document.createElement("div");
    const title = document.createElement("span");
    title.className = "fb-field-title";
    title.textContent = `${f.index}. ${f.label} `;
    const ftype = document.createElement("span");
    ftype.className = "fb-field-type";
    ftype.textContent = `(${f.field_type})`;
    left.append(title, ftype);

    const badgeInfo = formatFieldStatusLabel(f.status);
    const pill = document.createElement("span");
    pill.className = `fb-status-pill ${badgeInfo.cls}`;
    pill.textContent = badgeInfo.text;

    top.append(left, pill);
    card.appendChild(top);

    if (f.value !== null && f.value !== undefined && f.value !== "") {
      const valDiv = document.createElement("div");
      valDiv.className = "fb-field-val";
      valDiv.textContent = `✓ ${String(f.value)}`;
      card.appendChild(valDiv);
    } else if (f.status === "active") {
      const hint = document.createElement("div");
      hint.className = "fb-field-hint";
      hint.textContent = f.question_prompt;
      card.appendChild(hint);
    } else if (f.condition && f.status === "skipped_inactive") {
      const hint = document.createElement("div");
      hint.className = "fb-field-hint";
      hint.textContent = `Inactive branch (${f.condition.field} = ${f.condition.equals})`;
      card.appendChild(hint);
    }

    if (f.retries > 0 && f.status !== "captured") {
      const retryNote = document.createElement("div");
      retryNote.className = "fb-field-hint";
      retryNote.textContent = `Retries: ${f.retries} / ${f.max_retries} (on fail: ${f.on_fail})`;
      card.appendChild(retryNote);
    }

    els.fbFieldsList.appendChild(card);
  });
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
    els.openingLine.value = task
      ? `${intro} ${task} Kya abhi baat karne ka sahi time hai?`
      : `${intro} Bataiye, main aapki kya help kar sakti hoon?`;
  } else {
    let intro = `Hello! I am ${name}, an AI voice assistant`;
    if (from) intro += ` from ${from}`;
    intro += ".";
    els.openingLine.value = task
      ? `${intro} ${task} May I speak with you regarding this?`
      : `${intro} How can I help you today?`;
  }
  buildLocalPromptPreview();
}

function applyConfigToForm(cfg) {
  els.agentName.value = cfg.agent_name || "Ana";
  els.speakingFrom.value = cfg.speaking_from || "";
  if (cfg.preset) activePreset = cfg.preset;
  if (cfg.mode && [...els.modeSelect.options].some((o) => o.value === cfg.mode)) {
    els.modeSelect.value = cfg.mode;
  }
  if (cfg.provider && [...els.providerSelect.options].some((o) => o.value === cfg.provider)) {
    els.providerSelect.value = cfg.provider;
  }
  setLanguageValue(cfg.language === "hi" ? "hinglish" : cfg.language || "auto");
  els.taskPurpose.value = cfg.task_purpose || "";
  talkingPoints = Array.isArray(cfg.talking_points) ? [...cfg.talking_points] : [];
  els.openingLine.value = cfg.opening_line || "";
  els.extraInstructions.value = cfg.extra_instructions || "";
  if (cfg.tone) els.toneSelect.value = cfg.tone;
  if (cfg.model && [...els.modelSelect.options].some((o) => o.value === cfg.model)) {
    els.modelSelect.value = cfg.model;
  }
  if (cfg.tts_voice && [...els.ttsVoiceSelect.options].some((o) => o.value === cfg.tts_voice)) {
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
    utter.lang = hasHindi || els.languageSelect.value === "hinglish" ? "hi-IN" : "en-IN";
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
          if (!isRecording && !busy && !callEnded) startRecording();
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
          if (!isRecording && !busy && !callEnded) startRecording();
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

    const allModels = [
      ...(Array.isArray(data.groq_models) ? data.groq_models : []),
      ...(Array.isArray(data.ollama_models) ? data.ollama_models : []),
    ];
    if (allModels.length) {
      const current = els.modelSelect.value;
      els.modelSelect.innerHTML = "";
      allModels.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        els.modelSelect.appendChild(opt);
      });
      if ([...els.modelSelect.options].some((o) => o.value === current)) {
        els.modelSelect.value = current;
      }
    }

    if (data.groq_connected) {
      els.llmEngineBadge.className = "pill ok";
      els.llmEngineBadge.innerHTML = `<span class="dot"></span> LLM: Groq Ready`;
    } else if (data.ollama_connected) {
      els.llmEngineBadge.className = "pill ok";
      els.llmEngineBadge.innerHTML = `<span class="dot"></span> LLM: Ollama Ready`;
    } else {
      els.llmEngineBadge.className = "pill err";
      els.llmEngineBadge.innerHTML = `<span class="dot"></span> LLM: Offline`;
    }

    if (data.whisper_status === "groq-ready") {
      els.whisperBadge.className = "pill ok";
      els.whisperBadge.innerHTML = `<span class="dot"></span> STT: Groq Whisper Turbo`;
    } else if (data.whisper_status === "ready") {
      els.whisperBadge.className = "pill ok";
      els.whisperBadge.innerHTML = `<span class="dot"></span> STT: Faster-Whisper`;
    } else {
      els.whisperBadge.className = "pill";
      els.whisperBadge.innerHTML = `<span class="dot"></span> STT: ${data.whisper_status}`;
    }

    if (Array.isArray(data.tts_voices) && data.tts_voices.length) {
      const currentVoice = els.ttsVoiceSelect.value;
      els.ttsVoiceSelect.innerHTML = '<option value="auto">Auto (Swara / Neerja)</option>';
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
      els.voiceBadge.innerHTML = `<span class="dot"></span> TTS: RAM Edge Voices Ready`;
    }
  } catch {
    els.llmEngineBadge.className = "pill err";
  }
}

async function loadInitialConfig() {
  const res = await fetch("/api/config");
  const data = await res.json();
  applyConfigToForm(data.config);
  els.systemPromptPreview.textContent = data.system_prompt;
  callEnded = Boolean(data.ended);

  if (Array.isArray(data.messages) && data.messages.length) {
    els.chatMessages.innerHTML = "";
    data.messages.forEach((m) => appendMessage(m.role, m.content));
  }
  renderFormProgress(data.form_progress, data.json_path, data.last_metrics);
}

async function saveConfigOnly(e) {
  e.preventDefault();
  const cfg = collectConfig();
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

  if (!els.agentName.value.trim()) els.agentName.value = "Ana";
  const cfg = collectConfig();

  busy = true;
  els.applyAndStartBtn.disabled = true;
  setCallState("thinking", `Starting ${cfg.mode.toUpperCase()} call as ${cfg.agent_name}...`);

  let greetingText = "";
  let audioUrl = null;

  try {
    const res = await fetch("/api/session/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    });
    if (!res.ok) throw new Error("Failed to start session");
    const data = await res.json();
    callEnded = false;
    els.systemPromptPreview.textContent = data.system_prompt;
    updatePersonaHeader();

    els.chatMessages.innerHTML = "";
    greetingText = data.greeting_text;
    audioUrl = data.audio_url;
    appendMessage("assistant", greetingText, audioUrl);
    renderFormProgress(data.form_progress, data.json_path, data.last_metrics);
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
    if (!res.ok) throw new Error(data.detail || "Chat error");
    callEnded = Boolean(data.ended);
    replyText = data.assistant_text;
    audioUrl = data.audio_url;
    appendMessage("assistant", replyText, audioUrl);
    renderFormProgress(data.form_progress, data.json_path, data.last_metrics);
  } catch (err) {
    showToast(err.message);
    setCallState("", "Connection error");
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
    for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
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
  } catch {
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
    for (let i = 0; i < channelData.length; i++) sumSq += channelData[i] * channelData[i];
    const rms = Math.sqrt(sumSq / channelData.length);
    const pct = Math.min(100, Math.round(rms * 420));
    els.micLevelFill.style.width = `${pct}%`;

    const now = Date.now();
    if (rms > 0.018) {
      speechDetected = true;
      lastSpeechTime = now;
    }

    const elapsed = now - recordingStartTime;
    if (els.autoStopToggle.checked && speechDetected && now - lastSpeechTime > 1200) {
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
  if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
  if (audioCtx) await audioCtx.close().catch(() => {});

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
  setCallState("thinking", "Transcribing & running FormBharo EXTRACT/REPLY...");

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
    if (!res.ok) throw new Error(data.detail || "Voice processing failed");

    if (!data.user_text) {
      emptySpeech = true;
      setCallState("", "No speech detected — try speaking again");
    } else {
      callEnded = Boolean(data.ended);
      replyText = data.assistant_text;
      audioUrl = data.audio_url;
      appendMessage("user", data.user_text);
      appendMessage("assistant", replyText, audioUrl);
      renderFormProgress(data.form_progress, data.json_path, data.last_metrics);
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

els.scaleBtns.forEach((btn) => {
  btn.addEventListener("click", () => applyUiScale(btn.dataset.scale));
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const presetKey = btn.dataset.preset;
    const preset = PRESETS[presetKey];
    if (!preset) return;
    activePreset = presetKey;
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("highlight-chip"));
    btn.classList.add("highlight-chip");
    applyConfigToForm({ ...collectConfig(), ...preset });
    showToast(`Loaded "${btn.textContent}" — click Apply & Start Call`);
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
  els.modeSelect,
  els.providerSelect,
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
  const res = await fetch("/api/session/reset", { method: "POST" });
  const data = await res.json();
  callEnded = false;
  els.chatMessages.innerHTML = "";
  els.chatMessages.appendChild(els.emptyState);
  els.emptyState.classList.remove("hidden");
  renderFormProgress(data.form_progress, data.json_path, data.last_metrics);
  setCallState("", "Chat cleared");
});

els.micBtn.addEventListener("click", () => {
  if (isRecording) stopRecording(false);
  else startRecording();
});

if (els.quickMicHeroBtn) {
  els.quickMicHeroBtn.addEventListener("click", () => els.micBtn.click());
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
  applyUiScale(localStorage.getItem("voice_studio_ui_scale") || "lg");
  await loadHealth();
  await loadInitialConfig();
})();
