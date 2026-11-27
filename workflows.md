# PRISM Studio: Operational Workflows Guide

PRISM is a local-first creative intelligence studio that pairs specialized perception agents, deterministic analyzers, calibrated residual decision heads, and margin-ranking preference learning for visual and audio assets.

The application is structured into two dedicated directories:
* frontend: Modern React single-page application built with Vite, Tailwind CSS, Lucide icons, and custom micro-interactions.
* backend: High-performance FastAPI server exposing REST endpoints, streaming uploads, SQLite persistence, and static asset distribution.

---

## 1. Quickstart & Server Operations

### One-Command Launch (Recommended)
To automatically build the frontend bundle and concurrently start both the FastAPI backend (port 8000) and the Vite frontend dev server (port 5173):
```bash
cd "/Users/niyas/Desktop/Niya's Desktop/The Future/Coding Core/Projects/prism"
make start_app
```
* Backend API & Production UI: `http://127.0.0.1:8000`
* Frontend Dev UI (Hot Reloading): `http://localhost:5173`
* Press `Ctrl+C` to gracefully terminate both services together.

### Individual Commands via Makefile
```bash
make build_frontend   # Compile React bundle to frontend/dist
make start_backend    # Launch only the FastAPI backend server
make start_frontend   # Launch only the Vite development server
make test             # Run all automated tests via uv
make clean            # Clean temporary build and python caches
```

### Manual Server Operations
To start the unified server on port 8000:
```bash
cd "/Users/niyas/Desktop/Niya's Desktop/The Future/Coding Core/Projects/prism"
uv run --no-sync uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open your browser and navigate to:
`http://127.0.0.1:8000`

### Running the Frontend in Vite Development Mode
If you are developing or modifying UI components in real time:
```bash
cd "/Users/niyas/Desktop/Niya's Desktop/The Future/Coding Core/Projects/prism/frontend"
./node_modules/.bin/vite --host
```
Open `http://localhost:5173`. All requests to `/api`, `/photos`, and `/audio` are automatically proxied to the backend running at port 8000.

### Rebuilding the Frontend Production Bundle
Whenever you make changes to files inside `frontend/src/`:
```bash
cd "/Users/niyas/Desktop/Niya's Desktop/The Future/Coding Core/Projects/prism/frontend"
./node_modules/.bin/vite build
```
This generates compiled JavaScript and CSS in `frontend/dist/`, which the backend automatically serves.

---

## 2. Core User Workflows

### Workflow 1: Drag-and-Drop Ingestion (Photos & Audio)
1. Locate the interactive drop zone at the top of the studio interface.
2. Drag and drop any image files (.jpg, .jpeg, .png) or audio files (.wav, .mp3, etc.) directly into the box, or click the box to open your system file picker.
3. The client streams each file via `POST /api/upload?filename=...`.
4. The backend computes an SHA-256 hash, moves the file into `data/photos` or `data/audio`, extracts technical metadata, and embeds the asset using OpenCLIP ViT-B-32 or CLAP.
5. A live progress bar displays processing status, and a toast notification confirms indexing upon completion.

### Workflow 2: Curating Photographic Collections by Creative Brief
1. Navigate to the **Curate Brief** tab.
2. Enter a natural language creative brief (for example: *"Find 10 photographs that feel cinematic, atmospheric and melancholic. Prioritize interesting lighting and strong composition."*).
3. Adjust the curation controls:
   * **Count (Top-K):** Number of candidate photos to retrieve (1 to 30).
   * **MMR Diversity Slider (0.4 to 1.0):** Balances pure brief relevance against visual diversity to eliminate redundant duplicates.
   * **Apply Active Taste Vector:** Toggle whether your trained personal preference profile influences candidate ranking.
4. Click **Curate Collection**.
5. PRISM runs parallel specialist agents and displays ranked cards with quality scores and grounded evidence.

### Workflow 3: Providing Feedback (Accept / Reject)
1. On any photo card in the **Curate Brief** or **Photos Collection** tab:
   * Click **Accept**: The card illuminates with an emerald green glowing border, an "Accepted" badge animates onto the top right, and the Accept button locks into active state.
   * Click **Reject**: The card transitions into a muted ruby red glow, a "Rejected" badge appears, and the Reject button locks into active state.
2. Each click optimistically updates local UI state and immediately posts an event to `POST /api/feedback`.
3. A floating glass toast notification confirms the saved feedback event.

### Workflow 4: Training & Versioning Your Personal Taste Profile
1. Click the **Taste Profile** tab in the navigation bar.
2. Review your total logged feedback events (Accepts vs. Rejects).
3. Click **Train Taste Profile**.
4. The backend runs margin ranking optimization over historical pair preferences, computing a new taste residual vector.
5. Review the version history table showing:
   * Preference Version number.
   * Number of accept and reject training samples.
   * Pairwise ranking accuracy score.
   * Active status badge.
6. Click **Rollback** on any previous version row to restore an earlier taste state instantly.

### Workflow 5: Generating Synced Audiovisual Moodboards
1. Navigate to the **Moodboard** tab.
2. Enter a theme (for example: *"Tranquil forest waterfalls and atmospheric moody nature"*).
3. Click **Generate Moodboard**.
4. PRISM executes a dual curation pipeline:
   * Curates a harmonious visual sequence of photos.
   * Uses CLAP audio-language embeddings to find the most emotionally aligned soundtrack in `data/audio/`.
   * Synthesizes an art director's narrative connecting the visual sequence and acoustic atmosphere.
5. Use the integrated custom audio player with dancing waveform equalizer bars to play, pause, and scrub through the soundtrack while reviewing the gallery.

### Workflow 6: Inspecting Transparent Specialist Opinions
1. On any photo card, click the **eye icon** in the bottom-right corner.
2. An expandable panel unfolds revealing grounded evidence:
   * **ObjectiveAnalyzer:** Aspect ratio, orientation, luminance, warmth.
   * **CompositionSpecialist:** Framing category and focus sharpness.
   * **LightingSpecialist:** Exposure classification (low-key, balanced, high-key) and color tone.
   * **MoodSpecialist:** Calibrated probability distribution across aesthetic categories.
   * **SubjectSpecialist:** Primary subject tag with confidence rating.
   * **VisualArtDirector:** Comprehensive synthesis combining all specialist signals.
3. If an agent detected ambiguity, an amber **Specialist Uncertainty** warning badge appears on the card.

### Workflow 7: Exploring the Audio Library
1. Navigate to the **Audio** tab.
2. Browse all indexed WAV audio files stored in `data/audio/`.
3. Review technical audio metrics: duration, sample rate, peak amplitude, and dynamic range.
4. Inspect predicted CLAP mood classifications (for example: ambient atmospheric, cinematic orchestral, upbeat acoustic).
5. Listen to any track using the built-in custom playback controls.

### Workflow 8: Running Empirical Benchmarks (Architectures A through F)
1. Navigate to the **Benchmarks** tab.
2. Click **Run Architecture Benchmark**.
3. PRISM evaluates six distinct decision architectures on holdout splits:
   * Architecture A: Zero-Shot CLIP
   * Architecture B: Balanced Linear Probe
   * Architecture C: Specialist Ensemble
   * Architecture D: WiSE-FT Residual Decision Head
   * Architecture E: Temperature-Calibrated Residual Head
   * Architecture F: Abstention-Aware Decision Head
4. Inspect the comparative table displaying Accuracy, Expected Calibration Error (ECE), Brier Score, and Inference Latency.

### Workflow 9: Verifying Deterministic Harness Runs
1. Navigate to the **Harness** tab.
2. View execution logs from the multi-agent state machine.
3. Inspect contract check statuses:
   * Minimum count verification.
   * Bounded diversity verification.
   * Output format schema compliance.

---

## 3. Automated Testing Workflows

Run the complete test suite locally to verify pipeline integrity:

```bash
cd "/Users/niyas/Desktop/Niya's Desktop/The Future/Coding Core/Projects/prism"

# Run MVP smoke test
uv run --no-sync python tests/test_mvp_smoke.py

# Run Phases 3 through 6 regression test
uv run --no-sync python tests/test_phases_3_to_6.py

# Run audio residual head training verification
uv run --no-sync python experiments/train_audio_models.py
```
