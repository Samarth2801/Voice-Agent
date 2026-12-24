# FormBharo Research Paper Summary & Architecture Mapping

**Paper:** *FormBharo: Designing and Evaluating a Voice Agent for Conversational Form Filling in Rural India*
**Authors:** Aman Dalmia, Sanskriti Midha, Jigar Doshi (ARTPARK, Indian Institute of Science, Bengaluru, India)
**Identifier:** [arXiv:2608.06027v1](https://arxiv.org/abs/2608.06027v1) (6 Aug 2026)

---

## 1. Problem & Motivation

In India, access to social and maternal-health benefits typically starts with a structured enrollment form, creating a steep barrier for low-literacy callers who often rely on frontline health workers to fill forms one conversation at a time. **FormBharo** (*"fill the form"* in Hindi) enables low-literate beneficiaries to enroll via a natural spoken conversation in their own language while meeting strict cost and latency constraints.

---

## 2. Hybrid Architecture (`EXTRACT -> Rule-Based Control -> REPLY`)

FormBharo keeps LLMs strictly focused on language understanding and natural phrasing while delegating state integrity, validation, and branching to deterministic code:

1. **VAD + STT:** Detects end-of-turn silence and transcribes caller speech.
2. **`EXTRACT` LLM:** Reads the latest transcript alongside conversation history, extracts **all** form fields answered in that turn (returning integer indices for categorical options and skip flags when the caller declines/doesn't know an optional field), and emits a brief spoken acknowledgement (e.g., *"Theek hai."*) to mask downstream latency.
3. **Rule-Based Validation & Flow Control:**
   - Validates and normalizes extracted values against deterministic field guards (e.g., minimum string length, string-to-integer coercion, 10-digit phone numbers, 4-digit Aadhaar suffix, past-only dates, categorical option indices).
   - Tracks per-field retry budgets (`max_retries`) and `on_fail` behavior (`skip` vs `end`).
   - Evaluates conditional branches (e.g., `Pregnant? -> Gestational age` vs `Child's name + Child's DOB`) and selects the exact next pending question or call termination action.
4. **`REPLY` LLM + Streaming TTS:** Receives only the rule-based decision and phrases **one concise question** in the target language without duplicating acknowledgements or echoing back captured values.

---

## 3. ARMMAN Maternal & Child Health Form Schema (Table 1 & Figure 3)

The paper evaluates FormBharo on a 12-field Hindi enrollment form piloted with **ARMMAN**:

| # | Field | Type | Condition | `on_fail` |
|---|---|---|---|---|
| 1 | Name | Free text | Always | `skip` |
| 2 | District | Categorical (5 options) | Always | `end` |
| 3 | Clinic / Anganwadi name | Free text | Always | `skip` |
| 4 | Pregnant? | Boolean (`yes` / `no`) | Always | `end` |
| 5 | Gestational age | Integer (months) | If `Pregnant? == yes` | `end` |
| 6 | Child's name | Free text | If `Pregnant? == no` | `end` |
| 7 | Child's DOB | Date (must be past) | If `Pregnant? == no` | `end` |
| 8 | Phone linked to clinic? | Boolean | Always | `skip` |
| 9 | Number linked to clinic | 10-digit phone | If `Phone linked == no` | `skip` |
| 10 | Phone linked to WhatsApp? | Boolean | Always | `skip` |
| 11 | WhatsApp number | 10-digit phone | If `WhatsApp == no` | `skip` |
| 12 | Aadhaar last 4 digits | 4 digits | Always | `skip` |

---

## 4. Key Findings from `FormVoiceAgentBench`

The authors released **FormVoiceAgentBench** (380 human-recorded Hindi clips across 4 acoustic variations, 960 simulated calls, 3,760 unit tests):

- **Real-speech noise causes steep end-to-end drops:** Form completion drops by up to ~41 percentage points when LLMs receive noisy STT transcripts instead of reference transcripts (median drop of 7.38–13.56 pp vs 0.42–3.14 pp for turn-level extraction).
- **Rule-based validation recovers model errors:** Normalizing type mismatches (e.g., `"3"` to `3`) lets smaller/cheaper LLMs match or outperform larger models end-to-end.
- **Component accuracy ≠ End-to-end accuracy:** Models that top single-turn extraction on clean transcripts do not automatically win full-call form completion; Pareto scalarization across accuracy, p95 latency, and cost is needed for model selection.

---

## 5. How It Is Implemented in `local_voice_agent.py`

- **Pipecat Pipeline + In-Memory TTS (Zero `.mp3` Files):** `EdgeTTSProcessor` synthesizes `EXTRACT`'s short acknowledgement and `REPLY`'s streamed question strictly in RAM (`io.BytesIO` + `soundfile`).
- **Built-in Preset & Custom Forms:**
  - `python local_voice_agent.py --preset formbharo` runs the 12-field ARMMAN Hindi enrollment workflow.
  - `python local_voice_agent.py --form schema.json` loads custom form schemas.
  - `python local_voice_agent.py --task "..."` automatically generates a structured form schema when your task asks to collect details (`--mode form` / `--mode auto`).
- **JSON-Only Persistence:** `ConversationRecorder` saves the live validated `form_state` alongside turn-by-turn transcripts and latency metrics into `conversations/conversation_<timestamp>.json` without storing any audio files.
