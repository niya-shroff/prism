# PRISM: Creative Intelligence & Multi-Agent Curation Platform

PRISM is a local-first platform for organizing, analyzing, and curating creative work across photography and music.

The idea behind PRISM is to make it easier to work with large collections of creative assets. Instead of manually reviewing hundreds or thousands of photos or audio files, users can use PRISM to analyze their collections, compare creative qualities, and find the work that best fits a particular goal or personal style.

PRISM combines several approaches to creative evaluation, including OpenCLIP, laya, frozen-backbone decision heads, and generative LLMs. These approaches can be tested against each other to understand where each performs best and how they can work together.

The platform is designed to run locally on Apple Silicon using Python 3.12 and [uv](https://github.com/astral-sh/uv). Keeping processing local gives users more control over their creative work, while the modular architecture makes it easier to experiment with different models and evaluation methods.

See [`project.md`](project.md) for the full architecture, initial repository audit, hardware assessment, and development roadmap.

<img width="2998" height="1720" alt="image" src="https://github.com/user-attachments/assets/1c3de0c0-3dc5-4401-a196-bbbabca761fb" />

## Why PRISM?

Creative professionals often spend a significant amount of time sorting through their work, comparing similar assets, and deciding what is worth keeping, sharing, or publishing. Existing tools are generally good at storing and organizing files, but they offer less help when it comes to evaluating creative quality or making selections based on personal taste.

PRISM aims to address that gap by combining automated analysis with customizable preferences and multiple specialized evaluation agents.

The goal is not to replace creative judgment. It is to make the decision-making process faster, more consistent, and easier to manage.

| Architecture | Model Description | Accuracy | ECE (Calib Error) | Brier Score | Latency/Image | Peak RAM |
| --- | --- | --- | --- | --- | --- | --- |
| Arch A | Deterministic baseline (EXIF + pixel stats only) | 37.5% | 0.3918 | 0.9984 | 2.06 ms | 1369.3 MB |
| Arch B | OpenCLIP ViT-B-32 zero-shot | 78.1% | 0.1722 | 0.3199 | 0.81 ms | 1369.3 MB |
| Arch C | Standard linear probe | 71.9% | 0.2559 | 0.4431 | 2.51 ms | 1369.3 MB |
| Arch D | WiSE-FT residual head (anchor + delta) | 81.2% | 0.1875 | 0.3630 | 2.24 ms | 1369.3 MB |
| Arch E | Multi-agent specialist ensemble | 78.1% | 0.1596 | 0.3014 | 0.00 ms | 1369.3 MB |
| Arch F | Full PRISM hybrid (Multi-agent + WiSE-FT + Calibrated + Harness) | 81.2% | 0.1997 | 0.3792 | 1.81 ms | 1369.3 MB |

## Business and User Value

### For individual users and creative professionals

- Spend less time manually reviewing large photo and audio collections.
- Find stronger images and recordings more quickly.
- Build selections based on personal taste, project requirements, or a specific creative direction.
- Discover overlooked work that might otherwise get lost in a large collection.
- Keep creative assets and processing local rather than relying on external cloud services.
- Improve recommendations over time as personal preferences are learned.

### For businesses and creative teams

- Reduce the time spent reviewing and shortlisting large volumes of creative assets.
- Make creative selection workflows more consistent across teams.
- Help photographers, studios, agencies, and content teams manage growing asset libraries.
- Create a more structured way to evaluate and compare creative work.
- Support faster content selection for campaigns, portfolios, publishing, and client deliverables.
- Provide a foundation for future integrations with existing creative workflows and asset management systems.

From a business perspective, PRISM has the potential to reduce manual review time and make creative workflows more efficient. Its local-first approach could also make it useful for teams working with private client material or commercially sensitive assets.

## Project Structure

| Path | Description |
| --- | --- |
| `prism/core/` | Pydantic models that keep objective measurements separate from subjective creative judgments. |
| `prism/perception/` | Tools for extracting image, EXIF, and pixel-level information, generating OpenCLIP embeddings, and inspecting WAV audio files. |
| `prism/decision/` | Pluggable decision engines, including `ClipDecisionEngine` and `LayaVisionEngine`. |
| `prism/agents/` | Photography specialists that evaluate different aspects of an image, including lighting, composition, and mood. |
| `prism/aggregator/` | Combines specialist evaluations and other signals to rank creative assets. Uses Maximal Marginal Relevance (MMR) to avoid selecting too many similar images, along with personal taste preferences. |
| `prism/orchestrator/` | Handles the overall workflow, from importing assets to running evaluations and building curated selections. |
| `prism/memory/` | SQLite-based storage using `prism.db`, with versioned preference learning and the ability to roll back changes. |
| `prism/evaluation/` | Benchmarking tools for accuracy, Expected Calibration Error (ECE), Brier scores, and class-balanced probes. |
| `prism/studio/` | FastAPI backend and web interface with separate tabs for Curate Brief, Collection, Preferences, and Benchmarks. |
| `experiments/` | Scripts for reproducing Phase 1 baseline results and tracking experiments in `experiments/log.md`. |

## Getting Started

PRISM uses `uv` to manage its Python environment and dependencies.

### 1. Create the environment and install the project

```bash
uv venv --python 3.12
uv pip install -e .
```

### 2. Add your data

Add your photographs to `data/photos/`. If you have labels for your images, you can also add them in `data/photos_labels.csv`.

### 3. Run the tests

Make sure everything is working:

```bash
uv run tests/test_mvp_smoke.py
uv run tests/test_phases_3_to_6.py
```

### 4. Launch PRISM Studio

```bash
uv run uvicorn prism.studio.api:app --host 127.0.0.1 --port 8095
```

Then open <http://127.0.0.1:8095> in your browser.
