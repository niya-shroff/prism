# PRISM — Creative Intelligence & Multi-Agent Orchestration Platform

**Project Directory:** `/Users/niyas/Desktop/Niya's Desktop/The Future/Coding Core/Projects/prism`  
**Hardware Target:** Apple M4 Pro, 24 GB Unified Memory, macOS (`arm64`), `uv` package manager  
**Reference Repositories (Untouched):**
- `/Users/niyas/.gemini/antigravity/scratch/gemma4-decision-head`
- `/Users/niyas/.gemini/antigravity/scratch/gemma-harness`
- `/Users/niyas/.gemini/antigravity/scratch/laya`

---

## 1. Project Vision & Research Question

PRISM is a local-first creative intelligence studio and experimental AI architecture for perceiving, organizing, evaluating, and connecting creative assets across photography, music, and creative briefs.

**Central Research Question:**  
Can a hybrid architecture combining small specialized decision models (encoders, frozen-backbone decision heads, deterministic analyzers) with larger generative agents produce better, faster, and more calibrated creative decisions than a single large LLM working alone?

**Core Epistemic Principle:**  
PRISM strictly separates **objective analysis** (e.g., orientation, EXIF metadata, presence of a person, estimated BPM) from **subjective artistic judgment** (e.g., "cinematic", "melancholic", "visually coherent"). Subjective outputs are always represented as distributions, uncertainty, or user-calibrated preferences—never as objective truth.

---

## 2. Phase 0: Technical Audit of Cloned Repositories

All findings below are verified directly against the source code in the untouched reference repositories.

### 2.1 `gemma4-decision-head`
- **License:** MIT (`Copyright (c) 2026 Simon Gu`).
- **Dependencies:** `mlx>=0.32`, `mlx-vlm>=0.7.2`, `numpy>=2.0` (`requirements.txt`).
- **Backbone & Runtime:** Loads `mlx-community/gemma-4-e4b-it-4bit` (~5.3 GB RAM) via `mlx_vlm`.
- **Actual Architecture (`decision/`):**
  - `backbone.py` (`GemmaBackbone`): Extracts `net.language_model.model` (the text decoder only—vision and audio towers are never touched). Exposes `prefill(ids)` for KV prefix caching, `encode(ids, prefix=...)` returning `(last, mean)` hidden states, `unembed(token_ids)`, and `final_logit_softcapping` (`30.0` for Gemma 4).
  - `head.py` (`Head`): Zero-data logits equal Gemma's own next-token logits restricted to single-token option handles: `softcap(U[handle_k] · h)`. Applies blank-input prior subtraction (`ALPHA = 0.7` on `"N/A"`), order averaging (listed + reversed for `choice`), bias `b`, and temperature `T`.
  - **3-Rung Training:** Rung 0 (zero-data) -> Rung 1 (`b`, `log_t`) -> Rung 2 (`b`, `log_t`, plus per-option `delta` over unit-normalized `h_hat = h / |h|`, trained 400 Adam steps with a 20% holdout quiz guard).
  - `serve.py`: Stdlib `ThreadingHTTPServer` exposing `/health` and `POST /v1/systemone` with a `threading.Lock` (one GPU forward pass at a time).
- **Strengths:** Zero-shot capable on day one; eliminates JSON decode failures; calibrated probabilities + `abstain` (`margin < 0.10`); fast KV prefix caching (`520 ms -> 187 ms` on routing); few-shot training in seconds on cached hidden states.
- **Limitations:**
  - **Text-only as written:** Vision/audio towers of `gemma-4-e4b-it-4bit` are bypassed.
  - **Linear scaling with questions:** Each question runs its own forward pass (or two with order averaging).
  - **Blank-input prior caveat:** Subtracting the `"N/A"` prior hurts tasks where `"not mentioned"` / negative class is the natural default (documented in `poc/search/README.md`).
  - **No multi-step reasoning:** Single forward pass cannot do arithmetic or cross-asset comparison.

### 2.2 `gemma-harness`
- **License:** No `LICENSE` file present in repository root (treat as all-rights-reserved reference unless clarified).
- **Dependencies:** Pure Python 3.11+ standard library (`urllib.request`, `sqlite3`, `json`, `subprocess`). Requires external `ollama` daemon (`http://localhost:11434/api/chat`) with `gemma4:12b-mlx`.
- **Actual Architecture (`harness/`):**
  - `store.py`: SQLite persistence for runs, steps, facts, events, and cross-run memory.
  - `runner.py`: State machine (`Plan -> Late checks -> Execute -> Verify -> Recover -> Goal check -> Remember`).
  - `checker.py` & `checks.py`: Rewrites step checks just before execution (`late checks`), snapshots workspace before/after, and runs deterministic checks (`file_exists`, `file_contains`, `file_lacks`, `command_succeeds`, `sources_cited`).
  - `verifier.py`: Clean-context read-only inspector for step verification and end-of-run goal check.
- **Strengths:** Clean, dependency-free pattern for preventing small local LLMs from hallucinating completion; independent verification; macOS `sandbox-exec` isolation for shell commands.
- **Limitations:**
  - Coupled to Ollama's `/api/chat` (and Ollama's MLX backend does not support structured JSON output, requiring prompt-based JSON).
  - `gemma4:12b-mlx` requires ~8–9 GB+ RAM and has `940–1,561 ms` latency per call.

### 2.3 `laya` (Classic Encoders + `vegaml` Engine)
- **License:** `laya` is **Apache 2.0**. However, optional continuous learning (`laya.Learner`, `laya.Escalator` via `vegaml-learn`) is **PolyForm Noncommercial 1.0.0**.
- **Dependencies:** `torch>=2.0.0`, `transformers>=4.48.0`, `safetensors>=0.4.0`, `huggingface_hub>=0.20.0`, `numpy>=1.20.0`, `vegaml>=0.18.0`, `cryptography>=41`. Extras: `serve`, `mcp`, `vision` (`pillow`, `torchvision`), `audio` (`soundfile`), `onnx`, `langchain`, `structured`. Python `3.10–3.13` supported in `pyproject.toml`.
- **Actual Architecture (`laya/`):**
  - **Classic Encoders (`agent.py`, `router.py`):** ModernBERT-large (421M, English, 512 tokens), mmBERT-base (322M, 100+ languages, up to 8,192 tokens), and `laya-typed-decisions` (421M). `Router` inspects script/language and routes to the right encoder.
  - **`vegaml` Engine (`vega.py`, default in `laya.Agent()` since 0.5.0):** Frozen 0.8B / 4B / 27B decoder reader (e.g., Qwen3.5, Gemma-3-1B) + physics-inspired decision head ("valleys"). Supports up to **73,728 tokens**, `image=`, `audio=`, `video=`, conformal `prediction_set`, `abstain`, `unbound`, `route` (`"auto"` vs `"review"`), and `agent.fit()` (logistic head over frozen features + temperature + conformal quantile + 95% Wilson precision band).
- **Strengths:** Native multimodal (`image=`, `audio=`, `video=`) via `vegaml`; Apache 2.0 core; fastest local inference on classic encoders (`33–75 ms`); `route` gating avoids brittle raw-confidence thresholds.
- **Limitations:**
  - Classic encoders are weak zero-shot on novel schemas (`26.4%` on Simon's payments POC) and degrade above ~20 options at default `head_max_len` (`256`).
  - `unbound` OOD flag had high false-positive rates (`71%` on `banking77`) and no longer gates `route`.
  - `agent.fit()` requires at least 35 rows (`5` per option + calibration split), and ~50+ calibration rows to certify a 95% precision band.

---

## 3. Comparison: Gemma Decision Head vs. Laya Classic vs. Laya `vegaml` vs. Jev

| Dimension | `gemma4-decision-head` | `laya` (Classic Encoders) | `laya` (`vegaml=True`) | `Jev` (TypeSafe API) |
|---|---|---|---|---|
| **Backbone** | Gemma 4 E4B 4-bit (MLX) | ModernBERT (421M) / mmBERT (322M) | Qwen3.5 (0.8B/4B/27B) or Gemma-3-1B | Proprietary hosted |
| **Deployment & Cost** | Local Apple Silicon, \$0 | Local PyTorch (CPU/MPS/CUDA), \$0 | Local PyTorch (CPU/MPS/CUDA), \$0 | Closed cloud API, \$0.042/1M tok |
| **License** | MIT | Apache 2.0 | Apache 2.0 (`vegaml-learn` noncommercial) | Commercial SaaS |
| **Zero-Shot Quality** | Strong (57%–90% depending on task) | Weak on novel schemas (26%–36%) | Good (84.7% on 14 templates) | Strongest day-one (89.5%–98.5%) |
| **Trained / Adapted Quality** | Ties Jev (91.7% payments; +2.5–18.9 pts CLINC) | Ties Jev (91.7% payments; 76.6% typed-decisions) | Strong (87.5% banking77 stream; 96% w/ Learner) | 91.7% payments; 72.7% typed-decisions |
| **Latency (local / API)** | 187–436 ms (M4/M5 MLX) | **33–75 ms** | ~72 ms+ (0.8B on T4; higher on 4B) | 137–276 ms (incl. network) |
| **Modalities** | Text only (as implemented) | Text only | Text, Image, Audio, Video | Text |
| **Max Context** | Gemma 4 window (prefix-cached) | 512 (EN) / 1,024–8,192 (Multi) | 73,728 tokens | Hosted limit |
| **High Cardinality (>20 opts)** | Good up to handle count (~16–28) | Degrades unless `head_max_len` raised or tournament used | Good with `fit()` / shortlist | Up to 255 options |
| **Uncertainty / Routing** | `confidence`, `abstain` (margin < 0.10) | `confidence`, temperature scaling | `prediction_set`, `abstain`, `unbound`, `route` | `confidence`, refusal |

---

## 4. Corrections to Initial Assumptions & Technical Gotchas

1. **System Python vs. `uv` Python:** Your machine's default `python3` is `3.14`, while `laya` targets `3.10–3.13` and MLX/PyTorch ecosystems have the smoothest wheel support on `3.12`. Always create PRISM environments with `uv venv --python 3.12`.
2. **`gemma4-decision-head` is not multimodal yet:** Although it loads `gemma-4-e4b-it-4bit` via `mlx_vlm`, `GemmaBackbone` strips out the language model and ignores the vision/audio towers. To classify photographs with it, we must either feed structured captions/metadata into it (Phase 2/3) or extend `backbone.py` to pass vision embeddings.
3. **24 GB Unified Memory Concurrency Limit:** You cannot keep `gemma4:12b-mlx` (~8–9 GB), `gemma-4-e4b-it-4bit` (~5.3 GB), `laya` (`vegaml` 0.8B/4B), and CLIP/CLAP all resident at the same time alongside macOS. PRISM must use **lazy loading and explicit model eviction** (only one heavy backbone in memory at a time, or lightweight CLIP + small classifier together).
4. **Single-pass heads cannot compare across a collection:** A decision head evaluates one asset at a time. Tasks like *"pick 10 coherent photos that progress emotionally"* require **Layer E (Aggregator)** doing ranking/diversity/pairwise scoring over embeddings and per-asset scores, not a single-asset classifier.
5. **`gemma-harness` has no `LICENSE` file and requires Ollama:** Use `gemma-harness` for architectural inspiration (SQLite state machine, pre/post deterministic checks, clean-context verification) rather than blind code copy-paste, and only install Ollama when we reach generative planning/explanation (Phase 4+).

---

## 5. Hardware & Dependency Compatibility (Apple M4 Pro, 24 GB)

| Component | Backend | Est. Memory | M4 Pro Status | Notes |
|---|---|---|---|---|
| **OpenCLIP (`ViT-B-32` / `ViT-L-14`)** | PyTorch MPS / CPU | 0.6 – 1.7 GB | Compatible | Fast image embeddings & zero-shot text-image similarity |
| **`laya` Classic (ModernBERT / mmBERT)** | PyTorch MPS / CPU | 1.0 – 1.6 GB | Compatible | Fast text classification over image captions/metadata |
| **`laya` (`vegaml=True`, 0.8B)** | PyTorch MPS / CPU | 2.0 – 4.0 GB | Compatible | Native `image=` support; test MPS speed in Phase 1 |
| **`gemma4-decision-head` (E4B 4-bit)** | MLX (native Metal) | ~5.3 GB | Compatible | Ideal for Apple Silicon; text-only unless vision extended |
| **`CLAP` (Audio embeddings)** | PyTorch MPS / CPU | ~0.8 – 1.5 GB | Compatible | Deferred to Phase 6 (Music Intelligence) |
| **`gemma4:12b-mlx` (via Ollama)** | MLX via Ollama | ~8.5 – 10 GB | Compatible | Must run solo or with light embeddings; install in Phase 4 |

---

## 6. Proposed PRISM Architecture

PRISM is built as a **modular monolith** in Python 3.12 with SQLite persistence and strict Pydantic schemas between layers.

```mermaid
flowchart TD
    User["User / PRISM Studio (FastAPI + Web UI)"] --> Orch["Layer D: PRISM Orchestrator (Deterministic -> Planner)"]
    Orch --> Perc["Layer A: PRISM Perception (EXIF, Color/Sharpness, CLIP, Captions)"]
    Perc --> Mem["Layer G: PRISM Memory (SQLite: Assets, Embeddings, Feedback, Versions)"]
    Orch --> Agents["Layer C: PRISM Agents (Deterministic, Classifiers, VLM/LLM)"]
    Agents --> Dec["Layer B: PRISM Decision (Swappable: DecisionHead, Laya, Generative)"]
    Dec --> Agg["Layer E: PRISM Aggregator (Calibration, Disagreement, Ranking, Diversity)"]
    Agg --> Resp["Layer F: PRISM Response Generator (Grounded Explanations + Evidence)"]
    Resp --> User
    User -- "Accept / Reject / Re-rank / Correct" --> Mem
    Mem -- "Versioned Retraining / Calibration" --> Dec
```

### Conceptual Modules (Inside `prism/` Modular Monolith)
- **`prism.core`**: Config, Pydantic schemas (`Asset`, `DecisionRequest`, `DecisionResult`, `SpecialistOpinion`, `Brief`), model lifecycle/memory manager (load/evict).
- **`prism.perception`**: Image loader, EXIF/orientation/resolution extractor, deterministic color/lighting/sharpness metrics, CLIP embedding extractor, optional VLM captioner. (Audio/CLAP added in Phase 6).
- **`prism.decision`**: Unified `DecisionEngine` protocol with swappable adapters:
  - `EmbeddingSimilarityEngine` (CLIP zero-shot baseline)
  - `GemmaDecisionHeadEngine` (MLX)
  - `LayaEngine` (classic & `vegaml`)
  - `GenerativeLLMEngine` (Ollama / MLX)
- **`prism.agents`**: Specialist wrappers (deterministic functions, classifiers, and selective LLM tools) returning `SpecialistOpinion` with explicit `objective` vs `subjective` tags and confidence.
- **`prism.orchestrator`**: Deterministic pipeline first (Phase 2–3), then DAG/parallel execution and LLM-assisted planning + verification inspired by `gemma-harness` (Phase 4+).
- **`prism.aggregator`**: Score normalization, calibration mapping, disagreement detection, diversity-aware ranking (MMR / coherence), and abstention/escalation.
- **`prism.memory`**: SQLite store for assets, derived features (kept separate from originals), user feedback events, and versioned head/calibration artifacts.
- **`prism.evaluation`**: Reproducible benchmark runner comparing Architectures A–F on accuracy, ECE, Brier, ranking (nDCG), latency, and peak RAM.
- **`prism.studio`**: FastAPI backend + lightweight HTML/JS studio UI.

---

## 7. Minimal Photography MVP Specification (Phase 2 Target)

**Goal:** Import 50–100 local photographs, analyze them locally, rank/curate them for a creative brief (e.g., *"Find 10 photographs that feel cinematic, atmospheric and melancholic. Prioritize interesting lighting, strong composition and visual coherence."*), show transparent specialist opinions, and record user feedback.

1. **Ingestion (`prism.perception`):**
   - Scan a local folder of 50–100 photos (JPEG/PNG/HEIC/WebP), compute SHA-256 content hash, never modify originals.
   - Extract **Objective** metadata: dimensions, aspect ratio, orientation, EXIF (focal length, aperture, ISO, shutter speed, timestamp), luminance histogram, contrast, color temperature, and Laplacian sharpness.
   - Compute **CLIP embeddings** (stored in SQLite / `.npy` index) for semantic search and similarity.
   - Generate a concise objective+visual text description (for text-based decision engines).
2. **Classification & Scoring (`prism.decision` + `prism.agents`):**
   - **Composition & Lighting Specialist** (deterministic metrics + CLIP probes).
   - **Mood & Genre Classifier** (swappable between CLIP zero-shot, `laya`, and `gemma4-decision-head` over descriptions).
   - Distinguish raw score vs. normalized probability vs. calibrated confidence + `abstain` flag.
3. **Curation & Ranking (`prism.aggregator`):**
   - Given a natural-language brief, combine semantic match, mood/genre probabilities, technical quality, and visual diversity/coherence to return top-N selections with per-specialist breakdowns.
4. **Feedback & Studio UI (`prism.memory` + `prism.studio`):**
   - Local FastAPI + simple web gallery showing selected photos, scores, specialist disagreements, and Accept / Reject / Override controls saved to SQLite.

---

## 8. Recommended Project Directory Structure

```text
/Users/niyas/Desktop/Niya's Desktop/The Future/Coding Core/Projects/prism/
├── project.md
├── pyproject.toml
├── README.md
├── prism/
│   ├── __init__.py
│   ├── core/
│   │   ├── schemas.py        # Asset, DecisionResult, SpecialistOpinion, FeedbackEvent
│   │   ├── config.py
│   │   └── lifecycle.py      # Model loading & 24 GB memory guard
│   ├── perception/
│   │   ├── images.py         # EXIF, objective metrics, hashing
│   │   └── embeddings.py     # OpenCLIP wrapper
│   ├── decision/
│   │   ├── base.py           # DecisionEngine interface
│   │   ├── gemma_head.py     # Adapter for Gemma 4 decision head
│   │   ├── laya_engine.py    # Adapter for laya (classic & vegaml)
│   │   └── calibration.py    # Temperature scaling, ECE, Brier
│   ├── agents/
│   │   └── photography.py    # Initial photography specialists
│   ├── orchestrator/
│   │   └── pipeline.py       # Deterministic runner (Phase 2) -> Planner (Phase 4)
│   ├── aggregator/
│   │   └── ranker.py         # Normalization, disagreement, diversity ranking
│   ├── memory/
│   │   └── store.py          # SQLite persistence
│   ├── evaluation/
│   │   └── benchmark.py      # Reproducible Architecture A-F experiments
│   └── studio/
│       ├── api.py            # FastAPI app
│       └── static/           # Lightweight web UI
├── experiments/              # Phase 1 & Phase 3 experiment scripts + logs
├── data/                     # Derived SQLite DB & cached embeddings (gitignored)
└── tests/
```

---

## 9. First Three Experiments (Phase 1)

Before building the full PRISM application, run baseline experiments in `experiments/` using `uv` (`Python 3.12`) and log latency, peak RSS memory, and accuracy/ECE:

1. **Experiment 1 — `laya` (`vegaml=True`, `laya[vision]`) Multimodal Photo Baseline on M4 Pro:**
   - Dataset: 80 real photographs copied from `niyashroffport` into `data/photos/` (`abstract`, `animals`, `cities`, `nature`, `people`), indexed in `data/photos_labels.csv` with a stratified `train`/`test` split.
   - Run `laya.Agent(vegaml=True)` directly on `image=` for `category` (`choice`), `has_person` (`noul`), and `lighting_mood` (`choice`) on a stratified sample (and then full set).
   - Measure: PyTorch MPS vs. CPU behavior, model load time, peak RSS memory, ms/image, zero-shot accuracy, `abstain` rate, and `route` (`auto` vs `review`).
2. **Experiment 2 — `laya.Agent(vegaml=True).fit()` Few-Shot Adaptation on Photos:**
   - Fit on the `train` split of `data/photos_labels.csv` and evaluate on held-out `test` photos.
   - Measure: fit time, held-out accuracy gain, ECE/calibration change, and `route` precision band behavior.
3. **Experiment 3 — `gemma4-decision-head` Text Baseline & Hybrid Comparison:**
   - Run `gemma4-decision-head` on its text suites (`cases/`) and on structured image captions/metadata for the same `test` photos.
   - Compare: latency, peak RAM, accuracy, and calibration against `laya` (`vegaml=True`) and OpenCLIP zero-shot.

---

## 10. Staged Implementation Plan

- **Phase 0 (Done):** Repository audit, compatibility assessment, architecture design, `project.md`.
- **Phase 1 (Local Experimentation):** Set up `prism` `uv` environment (`Python 3.12`), run Experiments 1–3, record numbers in `experiments/log.md`.
- **Phase 2 (Photography MVP):** Build `prism.core`, `prism.perception` (EXIF + OpenCLIP), `prism.memory` (SQLite), basic `prism.aggregator`, and `prism.studio` gallery UI for 50–100 photos.
- **Phase 3 (Decision Engine Benchmarking):** Implement the unified `DecisionEngine` interface and run reproducible comparisons (Experiments A–C) on the labeled photo dataset.
- **Phase 4 (Multi-Agent Orchestration):** Add `prism.agents` (Composition, Lighting, Mood, Visual Art Director), parallel execution, SQLite task state + verification (inspired by `gemma-harness`), and a generative response layer (`prism.studio` explanations).
- **Phase 5 (Personal Preference Learning):** Capture Accept/Reject/Override events in SQLite; train versioned decision heads / preference rankers with rollback support; measure improvement on held-out photos.
- **Phase 6 (Music Intelligence):** Add audio ingestion (metadata, tempo/energy), CLAP embeddings, music classifiers, and cross-modal image-music moodboard matching.
- **Phase 7 (Autonomous Creative Studio):** Multi-step creative briefs, subagent delegation, task recovery, and full Architecture A–F research evaluation.
