# PRISM: Creative Intelligence & Multi-Agent Curation Studio

PRISM is a local-first creative intelligence studio for organizing, analyzing, and curating photography and music.

Instead of relying on a single slow, text-only Large Language Model (LLM) to guess what a photo looks like, PRISM uses **Vision-Language Models (VLMs)**, **Audio-Language Models**, **lightweight decision heads**, and **deterministic pixel/audio analyzers** working together as a transparent creative crew.

Everything runs locally on Apple Silicon using Python, `uv`, FastAPI (`backend/`), and React + Vite (`frontend/`).

See [`explained_like_im_16.md`](explained_like_im_16.md) for a plain-English walkthrough, [`workflows.md`](workflows.md) for step-by-step usage, [`agents.md`](agents.md) for engineering rules, and [`project.md`](project.md) for the full technical audit.

<img width="2998" height="1720" alt="image" src="https://github.com/user-attachments/assets/1c3de0c0-3dc5-4401-a196-bbbabca761fb" />

---

## What Models Does PRISM Use? (VLM vs. LLM vs. Decision Heads)

A common question is: *"Is this just an LLM?"* **No.** Standard LLMs only read text and often hallucinate confidence. PRISM combines four specialized layers:

| Layer | Model / Engine | What It Actually Does |
| :--- | :--- | :--- |
| **Vision-Language Model (VLM)** | `OpenCLIP ViT-B-32` | Maps both photographs and natural-language creative briefs into the same 512-dimensional embedding space so PRISM can actually "see" lighting, mood, and subject matter. |
| **Audio-Language Model** | `CLAP` (`laion/clap-htsat-unfused`) | Listens to WAV/MP3/FLAC audio tracks and aligns acoustic mood and energy with your visual moodboard. |
| **Lightweight Decision Heads** | `WiSE-FT Residual Head`, `Laya` (`vegaml` / ModernBERT) | Instead of asking a chatbot to output fragile JSON, small calibrated classifier heads sit on top of pretrained VLM/encoder embeddings to output calibrated probabilities and **abstain** when uncertain. |
| **Deterministic Analyzers** | `OpenCV / NumPy / PIL / Wave` | Computes exact math directly from pixels and waveforms: resolution, EXIF orientation, Laplacian focus sharpness, luminance contrast, warmth, and audio RMS/peak amplitude. |
| **Optional System 2 Reasoning** | `OpenRouterClient` (`openrouter/free` default) | Policy-guarded cloud reasoning layer for brief expansion, grounded `VisualArtDirector` critiques, and `abstain=True` escalations — with EXIF/PII egress filtering, budget caps, and automatic local fallback. |

---

## Architecture Evolution (Arch A through Arch F) — Simple Visual Guide

PRISM benchmarks six progressively smarter architectures on the same dataset so anyone can see *why* each layer exists (source: [`docs/diagrams/arch_evolution.d2`](docs/diagrams/arch_evolution.d2), auto-compiled to light/dark SVGs via GitHub Actions):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/diagrams/arch_evolution.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./docs/diagrams/arch_evolution.light.svg">
  <img alt="Architecture Evolution A through F" src="./docs/diagrams/arch_evolution.light.svg" width="55%">
</picture>

### How to Read Architectures A through F (In Plain English)

1. **Arch A — Deterministic Baseline (37.5% accuracy):**
   * *What it is:* Pure math on pixels (brightness, warmth, sharpness, aspect ratio).
   * *Why it is not enough:* It knows a photo is bright and sharp, but it has no idea whether the photo shows a waterfall or a person.
2. **Arch B — Zero-Shot VLM: OpenCLIP ViT-B-32 (78.1% accuracy):**
   * *What it is:* A pretrained Vision-Language Model that compares your photo directly against text descriptions out of the box.
   * *Why it helps:* Understands concepts immediately with zero training data.
3. **Arch C — Standard Linear Probe (71.9% accuracy):**
   * *What it is:* Freezing the backbone and training a brand-new classifier from scratch on your small personal dataset.
   * *The catch:* On small datasets, a standalone linear probe overfits and forgets general visual knowledge (drops from 78.1% to 71.9%).
4. **Arch D — WiSE-FT Residual Decision Head (81.2% accuracy):**
   * *What it is:* Builds on the `laya` and `gemma4-decision-head` approach. Instead of throwing away the zero-shot VLM weights, we keep the pretrained zero-shot anchor and only learn a small residual adjustment (`W_combined = W_zero_shot + W_delta`).
   * *Why it wins:* Adapts to your specific collection without forgetting what the VLM already knows.
5. **Arch E — Multi-Agent Specialist Ensemble (78.1% accuracy, lowest calibration error 0.1596 ECE):**
   * *What it is:* Splits evaluation into separate specialists (Lighting, Composition, Mood, Subject, Objective Analyzer) plus an Art Director.
   * *Why it matters:* Gives you transparent reasons and admits uncertainty (`abstain`) instead of faking confidence.
6. **Arch F — Full PRISM Hybrid (81.2% accuracy, 1.81 ms/image):**
   * *What it is:* Combines the **VLM Specialist Crew** + **WiSE-FT Residual Head** + **Temperature Calibration** + **MMR Diversity** + **Personal Taste Vector** + **Deterministic Harness Verification**.
   * *Note on `laya` and `gemma4-decision-head`:* In [`project.md`](project.md), PRISM also evaluates `laya` (ModernBERT / `vegaml`) and `gemma4-decision-head` (a text-only decision head on Gemma 4). OpenCLIP + WiSE-FT serves as PRISM's default vision core because it natively handles images and text together.
7. **Arch G — Hybrid Local + OpenRouter (System 1 + System 2):**
   * *What it is:* Resolves high-confidence assets locally via Arch F and routes only low-margin abstentions (`abstain=True`) to `OpenRouterClient` (`openrouter/free` default), tracking cost per 1k images, abstention rate, fallback rate, schema adherence, and `VisualArtDirector` groundedness.

| Architecture | Model Description | Accuracy | ECE (Calib Error) | Brier Score | Latency/Image | Peak RAM |
| --- | --- | --- | --- | --- | --- | --- |
| Arch A | Deterministic baseline (EXIF + pixel stats only) | 37.5% | 0.3918 | 0.9984 | 2.06 ms | 1369.3 MB |
| Arch B | OpenCLIP ViT-B-32 zero-shot (VLM) | 78.1% | 0.1722 | 0.3199 | 0.81 ms | 1369.3 MB |
| Arch C | Standard linear probe | 71.9% | 0.2559 | 0.4431 | 2.51 ms | 1369.3 MB |
| Arch D | WiSE-FT residual head (anchor + delta) | 81.2% | 0.1875 | 0.3630 | 2.24 ms | 1369.3 MB |
| Arch E | Multi-agent specialist ensemble | 78.1% | 0.1596 | 0.3014 | 0.00 ms | 1369.3 MB |
| Arch F | Full PRISM hybrid (Multi-agent + WiSE-FT + Calibrated + Harness) | 81.2% | 0.1997 | 0.3792 | 1.81 ms | 1369.3 MB |

---

## Project Structure

| Path | Description |
| --- | --- |
| `frontend/` | React + Vite + Tailwind CSS UI (`src/`, `dist/`), Crew Mode (EL16), Math & Principles modal, and drag-and-drop uploads. |
| `backend/` | FastAPI entry point (`main.py`) with CORS, static asset serving, and REST endpoints. |
| `prism/core/` | Pydantic schemas separating objective measurements from subjective creative judgments. |
| `prism/perception/` | Deterministic image/EXIF/WAV analyzers, OpenCLIP VLM embedder, and CLAP audio embedder. |
| `prism/decision/` | Pluggable decision engines (`ClipDecisionEngine`, `ResidualDecisionEngine`, `LayaVisionEngine`, `LayaTextEngine`, `laya_distill`), plus `openrouter_client.py` and `governance.py`. |
| `prism/agents/` | Photography specialists (Lighting, Composition, Mood, Subject, Objective, VisualArtDirector), deterministic factuality critic, and System 2 abstention escalation. |
| `prism/aggregator/` | Confidence-tiered MMR diversity ranker with personal taste vector projection. |
| `prism/orchestrator/` | `HarnessOrchestrator` (with trace spans), cross-modal moodboard negotiation, and `automation.py` (watch-folder ingest, retraining loop, declarative pipelines). |
| `prism/memory/` | SQLite persistence (`data/prism.db` with `trace_spans`, `egress_audit_log`, `governance_audit_log`) and versioned margin-ranking taste profile with rollback. |
| `prism/evaluation/` | Benchmarking suite across Architectures A-G (Accuracy, ECE, Brier, Latency, Cost/1k, Groundedness). |
| `Makefile` | One-command launch (`make start_app`), frontend build (`make build_frontend`), and test runner (`make test`). |
| `agents.md` | Multi-agent roster, epistemic rules, and engineering best practices. |
| `workflows.md` | Step-by-step guide for all Studio workflows. |
| `explained_like_im_16.md` | Plain-English conceptual guide to PRISM. |

---

## Getting Started

PRISM uses `uv` to manage its Python environment and `make` to launch both servers together.

### 1. Create the environment and install the project

```bash
uv venv --python 3.12
uv pip install -e .
```

### 2. Run the automated test suite

```bash
make test
```

### 3. Launch PRISM Studio (Frontend + Backend)

```bash
make start_app
```

This builds the React/Vite bundle and launches both services concurrently:
* **Production UI & FastAPI Backend:** <http://127.0.0.1:8000>
* **Vite Dev UI (Hot Reloading):** <http://localhost:5173>

---

## Laya Text Engine & Small-Dataset Distillation

PRISM pairs `LayaVisionEngine` (`vegaml` 0.8B for images) with `LayaTextEngine` (`convaiinnovations/laya-typed-decisions` in [laya_engine.py](prism/decision/laya_engine.py)) for single-pass text-only System 1 creative brief triage (`intent` `choice`, `strictness` `score`, `safety_flag` `noul` at ~69 ms/question):

- **Small-Dataset Fine-Tuning & `Arch E` Distillation ([laya_distill.py](prism/decision/laya_distill.py)):** Exports `data/prism.db` personal curation labels (`export_feedback_jsonl`) or `Arch E` specialist ensemble probability distributions under `"gold"` (`export_arch_e_gold_jsonl`) for `laya-train --loss rlcd`, using `small_dataset_train_config` (`micro_batch=4`, `grad_accum=4`, `epochs=12`, and `calib_frac=0.0` under 100 rows).
- **Positive-Control Sanity Check ([positive_control.py](prism/evaluation/positive_control.py)):** Evaluates `label=<class>; ` synthetic rows (`run_positive_control_check`) to separate optimizer/learning-rate issues from data signal issues.

![PRISM Studio (Headless Capture)](docs/screenshots/prism-studio.png)
