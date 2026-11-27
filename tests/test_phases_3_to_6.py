"""Verification tests for Phases 3-6 and PRISM Studio FastAPI routes."""

import math
import struct
import tempfile
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from prism.evaluation.benchmark import run_benchmark
from prism.memory.preferences import PreferenceManager
from prism.memory.store import PrismStore
from prism.perception.audio import inspect_wav
from prism.perception.embeddings import ClipEmbedder
from prism.studio.api import app

ROOT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = ROOT / "data" / "photos"
CSV_PATH = ROOT / "data" / "photos_labels.csv"
DB_PATH = ROOT / "data" / "prism.db"


def test_audio_wav() -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    sr = 16000
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / sr))) for i in range(1600))
        wf.writeframes(frames)
    metrics = inspect_wav(wav_path)
    wav_path.unlink(missing_ok=True)
    assert metrics.sample_rate == 16000
    assert abs(metrics.duration_s - 0.1) < 0.01
    assert metrics.rms_energy > 0.1


def main() -> None:
    test_audio_wav()
    print("Phase 6 audio WAV inspection PASSED.")

    store = PrismStore(DB_PATH)
    embedder = ClipEmbedder()
    bench = run_benchmark(store, embedder, CSV_PATH)
    print("Phase 3 benchmark:", bench)
    assert len(bench["models"]) >= 4

    pm = PreferenceManager(store)
    res = pm.train_from_feedback()
    assert res is not None and res["version"] >= 1
    assert pm.active_taste_vector() is not None
    print("Phase 5 preference training:", res)
    store.close()

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/assets?category=nature").json()["count"] == 19
    cur = client.post("/api/curate", json={"brief": "moody city architecture at dusk", "top_k": 5})
    assert cur.status_code == 200 and cur.json()["count"] == 5

    audio_res = client.get("/api/audio")
    assert audio_res.status_code == 200 and audio_res.json()["count"] >= 4

    mb_res = client.post("/api/moodboard", json={"brief": "cinematic moody rain", "top_k": 4})
    assert mb_res.status_code == 200
    mb_data = mb_res.json()
    assert mb_data["harmony_score"] > 0.0
    assert len(mb_data["curated_photos"]) == 4
    assert "rel_path" in mb_data["selected_audio"]

    runs_res = client.get("/api/runs")
    assert runs_res.status_code == 200 and runs_res.json()["count"] >= 1

    research_res = client.post("/api/research/evaluate")
    assert research_res.status_code == 200
    assert len(research_res.json()["architectures"]) == 6

    # Test file upload (photo and audio)
    sample_photo = next(PHOTOS_DIR.glob("**/*.JPG"))
    photo_bytes = sample_photo.read_bytes()
    up_photo = client.post("/api/upload?filename=drag_drop_sample.jpg", content=photo_bytes)
    assert up_photo.status_code == 200
    assert up_photo.json()["type"] == "photo"

    sample_audio = next(ROOT.glob("data/audio/*.wav"))
    audio_bytes = sample_audio.read_bytes()
    up_audio = client.post("/api/upload?filename=drag_drop_sample.wav", content=audio_bytes)
    assert up_audio.status_code == 200
    assert up_audio.json()["type"] == "audio"

    print("Studio FastAPI routes (including Audio, Moodboard, Runs, Architecture A-F Research, and Drag-and-Drop Uploads) PASSED.")


if __name__ == "__main__":
    main()
