# PRISM — Creative Intelligence & Multi-Agent Orchestration Platform

PRISM is a local-first creative intelligence platform for perceiving, organizing, evaluating, and curating creative assets across photography and music. It is designed to run on Apple Silicon (`uv` + Python 3.12) and compare hybrid decision architectures (OpenCLIP, `laya`, frozen-backbone decision heads, and generative LLMs).

See [project.md](project.md) for the full architecture, Phase 0 repository audit, hardware assessment, and phased roadmap.

## Project Structure

- `prism/core/` — Pydantic schemas separating objective measurements from subjective judgments
- `prism/perception/` — Deterministic image/EXIF/pixel metrics, OpenCLIP embedder, and WAV audio inspection
- `prism/decision/` — Swappable `DecisionEngine` adapters (`ClipDecisionEngine`, `LayaVisionEngine`)
- `prism/agents/` — Parallel photography specialists (`LightingSpecialist`, `CompositionSpecialist`, `MoodSpecialist`)
- `prism/aggregator/` — Multi-signal ranker with Maximal Marginal Relevance (MMR) diversity and taste profile weighting
- `prism/orchestrator/` — Ingestion, specialist execution, and brief curation pipeline
- `prism/memory/` — SQLite persistence (`prism.db`) and versioned personal preference learning with rollback
- `prism/evaluation/` — Accuracy, Expected Calibration Error (ECE), Brier score, and class-balanced probe benchmarks
- `prism/studio/` — FastAPI backend and multi-tabbed web UI (`Curate Brief`, `Collection`, `Preferences`, `Benchmarks`)
- `experiments/` — Reproducible Phase 1 baseline scripts and [experiments/log.md](experiments/log.md)

## Quick Start (with `uv`)

```bash
uv venv --python 3.12
uv pip install -e .
```

Place your photographs in `data/photos/` (and optional labels in `data/photos_labels.csv`), then run the smoke test or launch PRISM Studio:

```bash
uv run tests/test_mvp_smoke.py
uv run tests/test_phases_3_to_6.py
uv run uvicorn prism.studio.api:app --host 127.0.0.1 --port 8095
```

Open `http://127.0.0.1:8095` in your browser.
