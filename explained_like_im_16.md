# PRISM Explained Like You Are 16 Years Old

Welcome to PRISM. If you have ever tried to organize hundreds of photos for a video project, a streetwear brand drop, an Instagram aesthetic, or an art portfolio, you know how painful it is. You spend hours clicking through blurry shots, duplicates, and photos with weird lighting trying to find the images that fit the vibe in your head.

PRISM solves that by giving you an entire creative agency running locally on your computer.

---

## 1. Wait: Is This Just ChatGPT / An LLM?

**No.** A normal Large Language Model (LLM) only reads text—it is blind unless you convert everything into words, and it often makes up confident-sounding nonsense.

PRISM uses a **multimodal team of specialized models**:

* **A Vision-Language Model (VLM) — `OpenCLIP ViT-B-32`:** This model actually *sees* pixels and understands English at the same time. It turns both your photos and your search prompt into coordinates on the same 512-dimensional map so it can measure how closely a photo matches your vibe.
* **An Audio-Language Model — `CLAP`:** This model *listens* to your `.wav` / `.mp3` / `.flac` tracks and maps soundwaves onto an emotional mood map so PRISM can match music to your photos.
* **Lightweight Decision Heads (`WiSE-FT`, `laya`):** Instead of asking a giant chatbot to write a long paragraph and hoping it formats JSON properly, PRISM attaches tiny, super-fast classifier heads onto pretrained vision models. They output clean, calibrated probabilities and can say **"I am not sure"** (`abstain`) instead of guessing.
* **Deterministic Math Analyzers:** Plain computer-vision math (no AI guessing) that measures exact resolution, aspect ratio, sharpness (Laplacian variance), brightness, warmth, and audio loudness.

---

## 2. How the Creative Crew Works Together (Visual Flow)

Source: [`docs/diagrams/prism_crew_flow.d2`](docs/diagrams/prism_crew_flow.d2)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/diagrams/prism_crew_flow.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./docs/diagrams/prism_crew_flow.light.svg">
  <img alt="PRISM Creative Crew Visual Flow" src="./docs/diagrams/prism_crew_flow.light.svg">
</picture>

<details>
<summary>Interactive Mermaid diagram (fallback)</summary>

```mermaid
flowchart TD
    U["You Type a Brief or Drop Files"] --> P["Perception Layer"]
    P --> VLM["VLM: OpenCLIP ViT-B-32\nSees Visual Concepts"]
    P --> AUD["Audio Model: CLAP\nListens to Soundtracks"]
    P --> DET["Deterministic Math\nSharpness, Contrast, Warmth"]

    VLM --> CREW["The 5-Specialist Crew"]
    DET --> CREW

    CREW --> L["Lighting Geek\nShadows & Warmth"]
    CREW --> F["Framing Director\nOrientation & Focus"]
    CREW --> M["Vibe Checker\nMood + Abstain Flag"]
    CREW --> S["Subject Scout\nPeople, Nature, Cities"]
    CREW --> D["Creative Director\nBuilds Evidence Receipt"]

    L & F & M & S & D --> RANK["Smart Ranker + MMR Diversity\nBlends Brief Match + Quality + Your Taste"]
    RANK --> T1["Tier 1: Verified Matches\nScore >= 0.80"]
    RANK --> T2["Tier 2: Potential Matches\nScore < 0.80"]
```

</details>

---

## 3. Why PRISM Is Different: No AI Slop

A lot of modern AI tools suffer from "AI slop"—generic, over-edited, over-confident junk where the model pretends it knows everything. PRISM prevents that with three rules:

1. **Honest Uncertainty (Abstention):** If a specialist looks at an image and the top two moods are basically a tie, it does not fake confidence. You will see an amber badge that says **"Specialist Uncertainty."** Admitting doubt is a feature, not a bug.
2. **Diversity Guarantee (MMR):** If you search for *"waterfalls"*, a basic search engine will give you 10 photos of the exact same rock from slightly different angles. PRISM uses **Maximal Marginal Relevance (MMR)** to penalize near-duplicates so your curated set has real variety.
3. **Transparent Receipts:** Every photo card shows a **Real-Time Decision Weights** bar (Brief Match vs. Technical Quality vs. Your Taste Boost) and an eye icon that opens the exact evidence receipt from every specialist.

---

## 4. Architectures A through F: How the Brain Got Smarter

In the **Benchmarks** tab, PRISM tests six versions of its decision brain side by side so you can see why each upgrade matters (source: [`docs/diagrams/arch_evolution.d2`](docs/diagrams/arch_evolution.d2)):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/diagrams/arch_evolution.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./docs/diagrams/arch_evolution.light.svg">
  <img alt="Architecture Evolution A through F" src="./docs/diagrams/arch_evolution.light.svg">
</picture>

<details>
<summary>Interactive Mermaid diagram (fallback)</summary>

```mermaid
flowchart LR
    A["Arch A: Pixel Math Only\n37.5% Acc"] --> B["Arch B: Zero-Shot VLM\nOpenCLIP\n78.1% Acc"]
    B --> C["Arch C: Linear Probe\nOverfits Small Data\n71.9% Acc"]
    B --> D["Arch D: WiSE-FT Decision Head\nAnchor + Small Delta\n81.2% Acc"]
    D --> E["Arch E: 5-Specialist Crew\nBest Calibration\n0.1596 ECE"]
    E --> F["Arch F: Full PRISM Hybrid\nVLM + WiSE-FT + MMR + Harness\n81.2% Acc"]
```

</details>

* **Arch A (Pixel Math Only):** Knows if a photo is bright or sharp, but cannot tell a cat from a skyscraper.
* **Arch B (Zero-Shot VLM):** Uses OpenCLIP to understand concepts immediately with zero training.
* **Arch C (Standard Linear Probe):** Trains a new classifier on your small dataset, which actually *hurts* accuracy (71.9%) because it forgets its general knowledge.
* **Arch D (WiSE-FT Decision Head):** Builds on ideas from `laya` and `gemma4-decision-head`. Keeps the pretrained zero-shot anchor and only learns a small adjustment (`delta`). Accuracy jumps to **81.2%**.
* **Arch E (Multi-Agent Crew):** Splits the job across specialists so confidence scores are honest and calibrated.
* **Arch F (Full PRISM Hybrid):** Combines the VLM Crew, WiSE-FT decision head, MMR diversity, personal taste vector, and deterministic verification harness in ~1.8 ms per image.

---

## 5. How Your Personal Taste Loop Works (Accept / Reject)

Source: [`docs/diagrams/taste_loop.d2`](docs/diagrams/taste_loop.d2)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/diagrams/taste_loop.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./docs/diagrams/taste_loop.light.svg">
  <img alt="PRISM Personal Taste Loop" src="./docs/diagrams/taste_loop.light.svg">
</picture>

<details>
<summary>Interactive Mermaid diagram (fallback)</summary>

```mermaid
flowchart LR
    C["Curated Photo Cards"] -->|Click Accept| DB["SQLite Memory\ndata/prism.db"]
    C -->|Click Reject| DB
    DB -->|Train Taste Profile| OPT["Margin Ranking Optimizer\nLearns Your Style Vector"]
    OPT -->|v1, v2, v3...| VEC["Active Taste Vector\nBoosts Future Searches by 15%"]
    VEC -->|Rollback Anytime| DB
```

</details>

* Clicking **Accept** lights the card up with a green border glow and stamps an **Accepted** badge.
* Clicking **Reject** dims the card with a red border glow and stamps a **Rejected** badge.
* When you go to **Taste Profile** and click **Train Taste Vector from Feedback**, PRISM optimizes a mathematical preference vector so accepted styles score higher than rejected styles.
* Next time you search, you will see a **`+Taste Boost`** badge on photos that match your personal aesthetic—and you can roll back to any older version with one click.

---

## 6. How the Frontend and Backend Talk

PRISM is split into two clean folders:

```text
prism/
├── frontend/   (React + Vite + Tailwind UI you see and click)
└── backend/    (FastAPI server running VLM, CLAP, and SQLite)
```

1. **Frontend (`frontend/`):** React + Vite interface with Crew Mode (`EL16` vs. `Pro`), the **Math & Principles** formula guide, animated waveform audio bars, and instant optimistic Accept/Reject feedback.
2. **Backend (`backend/`):** FastAPI server in Python running OpenCLIP (VLM), CLAP (Audio), PyTorch decision heads, and SQLite (`data/prism.db`) completely locally on your machine.

---

## 7. Your First 5 Minutes: Step-by-Step Walkthrough

1. **Step 1: Start and Open the App**
   In your terminal inside `prism/`, run:
   ```bash
   make start_app
   ```
   Open `http://127.0.0.1:8000` (or `http://localhost:5173`) in your browser.
2. **Step 2: Drag and Drop Files**
   Drop photos or audio files into the top drop zone. The VLM and CLAP models automatically index and tag them.
3. **Step 3: Curate a Brief**
   In **Curate Brief**, type what you are looking for and click **Curate Collection**. Results are automatically split into **Verified Matches (>= 0.80)** and **Potential Matches (< 0.80)**—no arbitrary count limit needed.
4. **Step 4: Teach It Your Taste**
   Click **Accept** on shots you love and **Reject** on shots you do not.
5. **Step 5: Train Your Profile**
   Open **Taste Profile** and click **Train Taste Vector from Feedback** to see your learned aesthetic dimensions and version history.
6. **Step 6: Make an Audiovisual Moodboard**
   Open **Moodboard**, enter a theme, and generate a curated photo sequence synced with a matching CLAP soundtrack and live waveform visualizer.
