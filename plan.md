# PRISM Enhancement Plan: OpenRouter, Evaluation, Observability, Orchestration, Automation, and Governance

This document outlines the roadmap for extending PRISM with an optional OpenRouter reasoning layer (modeled on the policy-guarded integration in `niyashroffport`) while integrating LLM evaluation frameworks, agent observability, multi-agent orchestration, AI workflow automation, and AI governance.

---

## 1. OpenRouter Integration (System 1 Local + System 2 Cloud)

PRISM's core strength is its fast, local-first, calibrated multimodal stack (`OpenCLIP ViT-B-32`, `CLAP`, `ResidualDecisionEngine` with WiSE-FT, `LayaTextEngine`, `LayaVisionEngine`, and deterministic pixel/audio analyzers). OpenRouter should augment—not replace—this core as an optional **System 2 reasoning and critique layer** with graceful local fallback.

### Reference Pattern from `niyashroffport`
In `niyashroffport`:
- Server-side proxy (`frontend/vite.config.ts`) keeps `OPENROUTER_API_KEY` out of the browser.
- `frontend/shared/chatPolicy.js` enforces request validation (`validateChatRequest`, `MAX_BODY_BYTES`, `isAllowedOrigin`, `checkRateLimit`), model allowlists (`DEFAULT_MODEL = 'openrouter/free'`), and upstream timeouts (`https://openrouter.ai/api/v1/chat/completions`).
- `frontend/src/components/Chatbot.tsx` falls back cleanly to `generateLocalReply` when the upstream call fails.

### PRISM Implementation Design
Since PRISM already runs a FastAPI backend (`backend/main.py` wrapping `prism/studio/api.py`), implement the OpenRouter integration in Python:

1. **Client & Policy Module (`prism/decision/openrouter_client.py`):**
   - Read `OPENROUTER_API_KEY` from `prism/.env`.
   - Enforce an approved model allowlist (defaulting to `openrouter/free`), request/response size limits, per-minute/per-day rate and budget caps, and request timeouts.
   - Return structured responses with latency, token usage, model ID, and fallback status.
2. **Local-First Integration Points:**
   - **Brief Expansion / Query Rewriting:** Optionally expand vague user briefs submitted to `/api/curate` or `/api/moodboard` into structured visual and acoustic descriptors before `ClipEmbedder.encode_text()`, falling back to the raw brief if offline or rate-limited.
   - **Grounded `VisualArtDirector` Critique:** In `prism/agents/photography.py`, allow `VisualArtDirector` to synthesize human-readable curation rationales from verified specialist opinions and deterministic `ObjectiveAnalyzer` metrics, strictly forbidding ungrounded claims.
   - **Abstention Escalation:** Route only low-margin/ambiguous cases (`abstain=True` from `MoodSpecialist`, `SubjectSpecialist`, or `ResidualDecisionEngine`) to OpenRouter, keeping normal inference at ~1.8 ms/image.

---

## 2. LLM Evaluation Frameworks

Extend `prism/evaluation/research_suite.py` and `prism/evaluation/benchmark.py` (which currently evaluate Architectures A-F on Accuracy, ECE, Brier Score, Latency, and Peak RAM):

- **Add "Arch G (Hybrid Local + OpenRouter)" to `research_suite.py`:**
  - Compare local-only (`OpenCLIP` / `WiSE-FT` / `Laya`) against OpenRouter-assisted pipelines on the `data/photos_labels.csv` splits.
  - Track additional dimensions: **cost per 1k images**, **abstention rate**, **fallback rate**, and **schema/JSON adherence rate**.
- **LLM-as-a-Judge for Narrative Groundedness:**
  - Score `VisualArtDirector` rationales and moodboard explanations against deterministic rubrics (verifying that every cited attribute matches `ObjectiveAnalyzer` and specialist outputs without hallucinated claims).
- **Automated Regression Gate:**
  - Add lightweight eval assertions (custom pytest evals or integration with frameworks like `deepeval` / `promptfoo`) to `make test` to catch prompt or routing regressions before merging changes.

---

## 3. Agent Observability

Build on `HarnessOrchestrator` (`prism/orchestrator/pipeline.py`), which already logs `plan`, `late_checks`, `execute`, `verify`, and `recover` steps into `data/prism.db`:

- **Structured Trace Spans (OpenTelemetry / Langfuse / Arize Phoenix compatible):**
  - Emit a trace per `run_id` with child spans for `run_specialists_parallel`, `rank_for_brief`, `_verify`, recovery reruns, and any OpenRouter API call (capturing model ID, prompt/completion tokens, latency, and fallback events).
- **Calibration & Abstention Telemetry:**
  - Track calibration drift over time: percentage of assets triggering `abstain=True`, `max_similarity` distributions in `_verify`, and how often Step 5 (`recover`) is invoked.
- **Studio Trace Inspector UI:**
  - Expose run traces via FastAPI and render per-run execution timelines, specialist latencies, and OpenRouter token/cost breakdowns in the PRISM Studio frontend.

---

## 4. Multi-Agent Orchestration

Evolve `run_specialists_parallel` (`prism/agents/photography.py`) and `HarnessOrchestrator` (`prism/orchestrator/pipeline.py`) from static parallel execution to adaptive, routed orchestration:

- **Confidence-Routed Escalation (System 1 -> System 2):**
  - Use `LayaTextEngine` (~69 ms) or `OpenCLIP` as the fast System 1 router. Resolve high-confidence inputs locally; escalate only `abstain=True` assets or complex multi-constraint briefs to OpenRouter specialists.
- **Critic / Verifier Agent Loop:**
  - Pair `VisualArtDirector` with a deterministic + LLM Factuality Checker that rejects rationales contradicting `ObjectiveAnalyzer` or `LightingSpecialist` scores (e.g., claiming "bright daylight" on a `low-key` image).
- **Cross-Modal Moodboard Negotiation:**
  - In `prism/orchestrator/moodboard.py`, allow the visual curator and `ClapAudioEmbedder` to exchange structured mood/energy constraints iteratively rather than matching independently.

---

## 5. AI Workflow Automation

Turn PRISM's manual CLI/API flows into repeatable, event-driven or scheduled pipelines:

- **Watch-Folder Auto-Ingest:**
  - Monitor `data/photos/` and `data/audio/` for new assets, automatically running `inspect_image` / `inspect_wav`, embedding generation (`ClipEmbedder` / `ClapAudioEmbedder`), `run_clip_specialists`, and `prism.db` updates.
- **Automated `laya_distill.py` Retraining Loop:**
  - Trigger `export_feedback_jsonl` / `export_arch_e_gold_jsonl`, `laya-train`, and `positive_control.py` automatically when `data/prism.db` accumulates N new human `accept`/`reject` feedback events, promoting new weights only if Accuracy and ECE improve over the active snapshot.
- **Declarative Curation Pipelines:**
  - Support YAML/JSON workflow definitions (e.g., "Weekly Portfolio Drop": ingest -> MMR deduplicate -> generate grounded OpenRouter captions -> export moodboard bundle).

---

## 6. AI Governance & Evaluation

Strengthen PRISM's existing epistemic safeguards (objective/subjective separation, abstention on low margin, deterministic `_verify`, and versioned preference rollback):

- **Data Privacy & Egress Policy (Local-First Gate):**
  - Enforce a pre-egress filter before any OpenRouter call: strip EXIF GPS/device metadata and block raw private images from leaving the local machine unless explicitly opted in (defaulting to sending only anonymized specialist summaries and objective metrics to OpenRouter text models).
  - Log every external payload and response metadata for auditability.
- **Model, Prompt, & Budget Governance:**
  - Maintain a centralized, versioned registry of approved OpenRouter models and system prompts, paired with hard per-run and daily token/spend caps.
- **Human-in-the-Loop & Rollback Audits:**
  - Record audit trails whenever a preference vector (`prism/memory/preferences.py`) or distilled model snapshot is promoted or rolled back, and require deterministic `_verify` checks to pass before any automated workflow publishes or exports curated results.

---

## 7. Suggested Implementation Order

1. **Step 1 — OpenRouter Client & Policy Layer:** Implement `prism/decision/openrouter_client.py` with `OPENROUTER_API_KEY` loading, `openrouter/free` default, model allowlist, rate/budget caps, and local fallback.
2. **Step 2 — Observability Hooks:** Instrument `HarnessOrchestrator` and `openrouter_client.py` to record structured spans (latency, tokens, abstentions, fallbacks) to SQLite / OpenTelemetry.
3. **Step 3 — Hybrid Evaluation:** Add Arch G (Hybrid Local + OpenRouter) and groundedness checks to `prism/evaluation/research_suite.py`.
4. **Step 4 — Governance & Automation:** Add the EXIF/privacy egress guard, automated `laya_distill.py` retraining triggers, and watch-folder ingestion.
