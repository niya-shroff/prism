# PRISM Explained Like You Are 16 Years Old

Welcome to PRISM. If you have ever tried to organize hundreds of photos for a video project, a streetwear brand drop, an Instagram aesthetic, or an art portfolio, you know how painful it is. You spend hours clicking through blurry shots, duplicates, and photos with weird lighting trying to find ten images that fit the vibe in your head.

PRISM solves that by giving you an entire creative agency running locally on your computer.

---

## 1. The Core Concept: The Creative Crew

Instead of relying on one single AI that hallucinates or acts like an overconfident know-it-all, PRISM works like a team of creative friends collaborating on a project:

* **The Lighting Geek (Lighting Specialist):** This agent examines shadows, highlights, and color temperatures. It can tell you immediately if a photo is dark and moody (low-key), sunny and crisp (high-key), warm like golden hour, or cold like winter twilight.
* **The Framing Director (Composition Specialist):** This agent looks at how the photo is framed. Is the horizon straight? Does it follow the rule of thirds? Is it vertically oriented for phone screens or wide for a cinema aspect ratio? Is the subject in sharp focus or blurry?
* **The Vibe Checker (Mood Specialist):** This agent uses neural vision models to ask: "What feeling does this photo evoke?" Is it nostalgic? Melancholic? Joyful? Vibrant? Atmospheric?
* **The Sound Producer (Audio Engine):** When you want background music for a visual sequence, this agent listens to audio tracks using contrastive audio models. It measures tempo, energy, and emotional resonance so the music actually fits the visual atmosphere.
* **The Creative Director (Orchestrator):** The director gathers input from all the specialists, weights their opinions, eliminates redundant photos, and picks the final selection that answers your brief.

---

## 2. Why PRISM is Different: No AI Slop

A lot of modern AI tools suffer from what people call "AI slop" — generic, over-edited, over-confident junk where the model pretends it knows everything.

PRISM is built on three core engineering rules that prevent that:

1. **Honest Uncertainty (Abstention):** If an agent looks at an image and is not sure about the lighting or mood, it does not guess. It flags an uncertainty warning. You will see an amber badge that says "Specialist Uncertainty." In PRISM, admitting doubt is a feature, not a bug.
2. **Diversity Guarantee (Maximal Marginal Relevance):** If you ask for 10 photos of a waterfall, a naive AI search will return ten photos of the exact same rock from slightly different angles. PRISM balances relevance against diversity. It gives you different angles, different times of day, and varied subjects so your moodboard actually looks curated.
3. **Transparent Evidence:** Every decision has a receipt. When you click the eye icon on any photo card, PRISM shows you exactly what each specialist said and why it ranked the photo where it did.

---

## 3. How the Taste Engine Works (Accept / Reject)

Here is where PRISM becomes your personal studio tool:

* When you look at the curated photos, you have two buttons on every card: **Accept** and **Reject**.
* Clicking **Accept** turns the card border emerald green, stamps an "Accepted" badge on it, and sends positive feedback to the local database.
* Clicking **Reject** dims the card, glows ruby red, stamps a "Rejected" badge, and records negative feedback.
* When you head over to the **Taste Profile** tab and click **Train Taste Profile**, PRISM takes all your past accepts and rejects and trains a personalized "Taste Vector" using margin-ranking optimization.
* If you love high-contrast, moody architectural shots and hate bright, saturated landscape photos, PRISM learns your aesthetic preference.
* Next time you type a prompt, PRISM blends the creative brief with your personal taste vector to deliver recommendations custom-fit to you.
* Did your taste change, or did a friend mess with your ratings? You can roll back to any previous version with a single click.

---

## 4. How the Frontend and Backend Talk to Each Other

PRISM is split into two clean folders:

```text
prism/
├── frontend/   (The visual interface you see and click)
└── backend/    (The brain running calculations and saving data)
```

Here is what happens behind the scenes when you use the app:

1. **The Frontend (`frontend/`):**
   * Built with React and Vite for near-instant rendering.
   * Styled with Tailwind CSS for glassmorphism, responsive grids, and glowing badges.
   * Features custom animated waveform equalizer bars that dance when audio is playing.
   * Runs on port 5173 during development or is served directly by the backend at port 8000 in production.

2. **The Backend (`backend/`):**
   * Built with FastAPI in Python.
   * Handles file uploads, runs PyTorch computer vision models (OpenCLIP) and audio models (CLAP) entirely locally on your machine.
   * Stores all metadata, tags, and feedback in a local SQLite database (`data/prism.db`).
   * Exposes clean REST API endpoints for curation, feedback, moodboard generation, and preference training.

---

## 5. Your First 5 Minutes: Step-by-Step Walkthrough

If you just opened PRISM for the first time, here is the best way to test it out:

1. **Step 1: Start and Open the App**
   Open your terminal, navigate to the prism directory, and simply run:
   ```bash
   make start_app
   ```
   Both the backend and frontend fire up together. Open your browser to `http://127.0.0.1:8000` or `http://localhost:5173`. You will see the dark-themed PRISM Studio interface.

2. **Step 2: Drag and Drop Files**
   Grab a few photos or audio files from your computer and drop them into the top drop zone. Watch the progress bar index them into the local database.

3. **Step 3: Curate a Brief**
   Go to the **Curate Brief** tab. Enter a prompt like:
   `Find photographs that feel cinematic, atmospheric and melancholic with dramatic shadows.`
   Click **Curate Collection**. Within seconds, your ranked photo cards appear.

4. **Step 4: Teach It Your Taste**
   Click **Accept** on the 2 or 3 photos you like most. Click **Reject** on photos you would not have picked. Notice the immediate glowing borders and badges.

5. **Step 5: Train Your Profile**
   Switch to the **Taste Profile** tab. Click **Train Taste Profile**. You will see Version 1 created with a high pairwise accuracy score. Future curations will now be tailored to your style.

6. **Step 6: Make an Audiovisual Moodboard**
   Switch to the **Moodboard** tab. Type a mood prompt like `Tranquil forest waterfalls and atmospheric nature`. Click **Generate Moodboard**. You get a curated visual gallery paired with an acoustic soundtrack you can listen to right in the browser with animated audio waves.

That is PRISM in a nutshell: your local, privacy-first, multi-agent creative studio that gets smarter the more you use it.
