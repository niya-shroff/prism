"""Phase 6 Cross-Modal Moodboard: Match visual photo collections with audio soundtracks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from prism.core.schemas import RankedAsset
from prism.memory.store import PrismStore
from prism.perception.audio import (
    AudioMetrics,
    ClapAudioEmbedder,
    estimate_audio_mood,
    inspect_wav,
    synthesize_canonical_wav,
)


class MultimodalMoodboard(BaseModel):
    brief: str
    harmony_score: float
    curated_photos: list[dict]
    selected_audio: dict
    visual_mood_distribution: dict[str, float]
    audio_mood_distribution: dict[str, float]
    narrative: str
    negotiation_rounds: int = 1


def ensure_demo_audio_library(store: PrismStore, audio_dir: Path) -> list[dict]:
    """Ensure standard demo soundtracks exist in data/audio and SQLite store."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    canonical_moods = {
        "cinematic_melancholic": "cinematic_strings.wav",
        "serene_minimal": "ambient_minimal_drone.wav",
        "joyful_vibrant": "bright_acoustic_pulse.wav",
        "dramatic_tense": "deep_cinematic_rumble.wav",
    }

    for mood, filename in canonical_moods.items():
        wav_path = audio_dir / filename
        if not wav_path.exists():
            synthesize_canonical_wav(wav_path, mood=mood, duration_s=4.0)

        # Ingest into store if missing
        with open(wav_path, "rb") as f:
            sha256 = hashlib.sha256(f.read()).hexdigest()
        metrics = inspect_wav(wav_path)
        audio_id = f"audio_{Path(filename).stem}"
        store.upsert_audio_asset(
            audio_id=audio_id,
            rel_path=f"audio/{filename}",
            sha256=sha256,
            metrics=metrics,
            mood_tag=mood,
        )

    return store.list_audio_assets()


def curate_multimodal_moodboard(
    store: PrismStore,
    ranked_photos: list[RankedAsset],
    brief: str,
    audio_dir: Path,
) -> MultimodalMoodboard:
    """Pair a curated visual photo sequence with the most harmonious soundtrack."""
    audio_tracks = ensure_demo_audio_library(store, audio_dir)

    # 1. Compute aggregate visual mood distribution
    all_moods = ["cinematic_melancholic", "joyful_vibrant", "serene_minimal", "dramatic_tense"]
    mood_weights = {m: 0.0 for m in all_moods}

    for r in ranked_photos:
        for op in r.opinions:
            if op.specialist_name == "MoodSpecialist" and op.decisions and "mood" in op.decisions:
                probs = op.decisions["mood"].probabilities
                for m in all_moods:
                    mood_weights[m] += probs.get(m, 0.0)

    total_w = sum(mood_weights.values())
    if total_w > 1e-6:
        visual_dist = {m: round(mood_weights[m] / total_w, 4) for m in all_moods}
    else:
        visual_dist = {m: 0.25 for m in all_moods}

    vis_vec = np.array([visual_dist[m] for m in all_moods], dtype=np.float32)

    # 2. Score candidate audio tracks against visual mood distribution
    clap = ClapAudioEmbedder()
    scored_tracks = []
    for track in audio_tracks:
        wav_path = audio_dir.parent / track["rel_path"]
        if clap.available and wav_path.exists():
            audio_dist = clap.predict_mood(wav_path)
        else:
            metrics = AudioMetrics(
                duration_s=track["duration_s"],
                sample_rate=track["sample_rate"],
                channels=track["channels"],
                rms_energy=track["rms_energy"],
                zero_crossing_rate=track["zero_crossing_rate"],
                spectral_centroid=500.0,
            )
            audio_dist = estimate_audio_mood(metrics)
        aud_vec = np.array([audio_dist[m] for m in all_moods], dtype=np.float32)

        # Cross-modal cosine alignment
        vis_norm = np.linalg.norm(vis_vec)
        aud_norm = np.linalg.norm(aud_vec)
        sim = float(np.dot(vis_vec, aud_vec) / max(vis_norm * aud_norm, 1e-8))

        # Energy alignment (visual contrast vs audio RMS)
        mean_vis_contrast = np.mean([
            r.asset.metrics.contrast_std if r.asset.metrics else 0.20 for r in ranked_photos
        ]) if ranked_photos else 0.20
        energy_match = 1.0 - min(1.0, abs(float(mean_vis_contrast) - float(track["rms_energy"])))

        harmony = round(0.70 * sim + 0.30 * energy_match, 4)
        scored_tracks.append((harmony, track, audio_dist))

    scored_tracks.sort(key=lambda x: x[0], reverse=True)
    best_harmony, best_track, best_aud_dist = scored_tracks[0]
    negotiation_rounds = 1

    # Iterative cross-modal negotiation: if harmony < 0.75 and we have > 2 photos,
    # re-rank photos by joint (relevance + audio mood/energy alignment) and re-evaluate.
    if best_harmony < 0.75 and len(ranked_photos) > 2:
        negotiation_rounds = 2
        target_audio_mood = max(best_aud_dist, key=best_aud_dist.get)
        target_rms = float(best_track["rms_energy"])

        def _joint_score(r: RankedAsset) -> float:
            mood_prob = 0.0
            for op in r.opinions:
                if op.specialist_name == "MoodSpecialist" and op.decisions and "mood" in op.decisions:
                    mood_prob = op.decisions["mood"].probabilities.get(target_audio_mood, 0.0)
            contrast = r.asset.metrics.contrast_std if r.asset.metrics else 0.20
            e_match = 1.0 - min(1.0, abs(float(contrast) - target_rms))
            return 0.65 * r.final_score + 0.25 * mood_prob + 0.10 * e_match

        negotiated_photos = sorted(ranked_photos, key=_joint_score, reverse=True)
        # Recompute visual distribution on top subset if > 3 photos
        subset = negotiated_photos[: max(2, len(negotiated_photos) - 1)]
        sub_weights = {m: 0.0 for m in all_moods}
        for r in subset:
            for op in r.opinions:
                if op.specialist_name == "MoodSpecialist" and op.decisions and "mood" in op.decisions:
                    for m in all_moods:
                        sub_weights[m] += op.decisions["mood"].probabilities.get(m, 0.0)
        sub_total = sum(sub_weights.values())
        if sub_total > 1e-6:
            sub_vis = {m: round(sub_weights[m] / sub_total, 4) for m in all_moods}
            sub_vec = np.array([sub_vis[m] for m in all_moods], dtype=np.float32)
            aud_vec = np.array([best_aud_dist[m] for m in all_moods], dtype=np.float32)
            sub_sim = float(np.dot(sub_vec, aud_vec) / max(np.linalg.norm(sub_vec) * np.linalg.norm(aud_vec), 1e-8))
            sub_contrast = float(np.mean([r.asset.metrics.contrast_std if r.asset.metrics else 0.20 for r in subset]))
            sub_e = 1.0 - min(1.0, abs(sub_contrast - target_rms))
            new_harmony = round(0.70 * sub_sim + 0.30 * sub_e, 4)
            if new_harmony > best_harmony:
                best_harmony = new_harmony
                visual_dist = sub_vis
                ranked_photos = negotiated_photos

    top_mood = max(visual_dist, key=visual_dist.get)
    narrative = (
        f"Moodboard established with a cross-modal harmony score of {best_harmony:.2f} "
        f"(after {negotiation_rounds} negotiation round{'s' if negotiation_rounds > 1 else ''}). "
        f"The visual sequence emphasizes a dominant '{top_mood}' aesthetic (weight {visual_dist[top_mood]:.2f}), "
        f"paired with soundtrack '{best_track['rel_path']}' providing balanced energy dynamics."
    )

    photo_summaries = [
        {
            "id": r.asset.id,
            "rel_path": r.asset.rel_path,
            "score": r.final_score,
            "explanation": r.explanation,
        }
        for r in ranked_photos
    ]

    return MultimodalMoodboard(
        brief=brief,
        harmony_score=best_harmony,
        curated_photos=photo_summaries,
        selected_audio=best_track,
        visual_mood_distribution=visual_dist,
        audio_mood_distribution=best_aud_dist,
        narrative=narrative,
        negotiation_rounds=negotiation_rounds,
    )
