"""Phase 1 Experiment 1: laya(vegaml=True) zero-shot vision baseline on M4 Pro."""

import argparse
import csv
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = ROOT / "data" / "photos"
CSV_PATH = ROOT / "data" / "photos_labels.csv"
OUT_JSON = ROOT / "experiments" / "exp01_results.json"

QUESTIONS = {
    "category": {
        "type": "choice",
        "instructions": "What is the primary subject category of this photograph?",
        "criteria": {
            "abstract": "abstract patterns, light trails, reflections, double exposures, art installations, or non-representational shapes",
            "animals": "wildlife, birds, pets, or animals as the main subject",
            "cities": "urban scenes, buildings, streets, bridges, monuments, skylines, or interiors in a city",
            "nature": "landscapes, mountains, waterfalls, forests, flowers, or natural scenery without buildings",
            "people": "portraits or candid shots where one or more people are the main subject",
        },
    },
    "has_person": {
        "type": "noul",
        "instructions": "Is there at least one clearly visible person in this photograph?",
    },
    "lighting_mood": {
        "type": "choice",
        "instructions": "What best describes the lighting and atmosphere of this photograph?",
        "criteria": {
            "warm_golden": "warm sunset, sunrise, golden hour, or warm amber tones",
            "bright_daylight": "clear, bright natural daylight or overcast even light",
            "moody_low_light": "dark, night, shadow-heavy, dim, or moody atmospheric lighting",
            "indoor_artificial": "indoor lighting, neon, stage, club, or artificial fixtures",
        },
    },
}


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def pick_sample(rows: list[dict], per_category: int) -> list[dict]:
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["split"] == "test":
            by_cat[r["category"]].append(r)
    sample = []
    for cat in sorted(by_cat):
        sample.extend(by_cat[cat][:per_category])
    return sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=3, help="test photos per category (0 = all test)")
    ap.add_argument("--vegaml", default="true", help="'true' (0.8B default) or '4b' or 'gemma-1b'")
    args = ap.parse_args()

    vegaml_arg = True if args.vegaml.lower() == "true" else args.vegaml

    with CSV_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if args.per_category > 0:
        sample = pick_sample(rows, args.per_category)
    else:
        sample = [r for r in rows if r["split"] == "test"]

    print(f"Environment: torch={torch.__version__}, mps_available={torch.backends.mps.is_available()}")
    mem_start = rss_mb()
    t0 = time.perf_counter()

    import laya

    agent = laya.Agent(vegaml=vegaml_arg)
    # Warm up on first image so load/compile cost is separated from per-image latency
    first_img = str(PHOTOS_DIR / sample[0]["rel_path"])
    t_load_start = time.perf_counter()
    _ = agent.predict(image=first_img, questions={"category": QUESTIONS["category"]})
    load_plus_first_s = time.perf_counter() - t0
    mem_loaded = rss_mb()

    print(f"laya={laya.__version__}, vegaml={args.vegaml}, load+warmup={load_plus_first_s:.2f}s, rss={mem_loaded:.1f} MB")

    records = []
    latencies_ms = []
    correct = 0
    abstain_count = 0
    auto_count = 0

    for idx, row in enumerate(sample, 1):
        img_path = str(PHOTOS_DIR / row["rel_path"])
        t_start = time.perf_counter()
        out = agent.predict(image=img_path, questions=QUESTIONS)
        ms = (time.perf_counter() - t_start) * 1000.0
        latencies_ms.append(ms)

        cat_ans = out["answers"]["category"]
        pred = cat_ans["choice"]
        is_ok = pred == row["category"]
        correct += int(is_ok)
        abstain_count += int(bool(cat_ans.get("abstain")))
        if cat_ans.get("route") == "auto":
            auto_count += 1

        rec = {
            "id": row["id"],
            "rel_path": row["rel_path"],
            "gold_category": row["category"],
            "pred_category": pred,
            "correct": is_ok,
            "confidence": round(float(cat_ans.get("answer_confidence", 0.0)), 4),
            "prediction_set": cat_ans.get("prediction_set"),
            "abstain": cat_ans.get("abstain"),
            "route": cat_ans.get("route"),
            "has_person_prob": round(float(out["answers"]["has_person"].get("noul", 0.0)), 4),
            "lighting_mood": out["answers"]["lighting_mood"].get("choice"),
            "ms": round(ms, 1),
        }
        records.append(rec)
        print(
            f"[{idx:02d}/{len(sample)}] gold={row['category']:8s} pred={pred:8s} "
            f"conf={rec['confidence']:.2f} route={rec['route']:6s} "
            f"person={rec['has_person_prob']:.2f} light={rec['lighting_mood']:17s} {ms:.0f}ms"
        )

    mem_peak = rss_mb()
    n = len(sample)
    summary = {
        "laya_version": laya.__version__,
        "vegaml": args.vegaml,
        "torch_version": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "n_images": n,
        "accuracy": round(correct / n, 4),
        "abstain_rate": round(abstain_count / n, 4),
        "auto_route_rate": round(auto_count / n, 4),
        "latency_p50_ms": round(statistics.median(latencies_ms), 1),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 1),
        "load_plus_warmup_s": round(load_plus_first_s, 2),
        "rss_start_mb": round(mem_start, 1),
        "rss_peak_mb": round(mem_peak, 1),
    }

    OUT_JSON.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
