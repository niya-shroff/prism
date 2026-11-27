"""Build data/photos_labels.csv from data/photos/ with a stratified train/test split."""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = ROOT / "data" / "photos"
OUT_CSV = ROOT / "data" / "photos_labels.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def main() -> None:
    rows = []
    for path in sorted(PHOTOS_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = path.relative_to(PHOTOS_DIR)
        parts = rel.parts
        if len(parts) < 3:
            continue
        category, camera = parts[0], parts[1]
        title = path.stem
        rows.append(
            {
                "id": f"photo_{len(rows) + 1:03d}",
                "rel_path": str(rel),
                "category": category,
                "camera": camera,
                "title": title,
                "has_person_hint": "yes" if category == "people" else "unknown",
            }
        )

    # Stratified split: ~60% train, ~40% test per category (deterministic order)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_cat[row["category"]].append(row)

    for cat, items in by_cat.items():
        n_train = max(1, round(len(items) * 0.6))
        for idx, item in enumerate(items):
            item["split"] = "train" if idx < n_train else "test"

    fieldnames = ["id", "rel_path", "category", "camera", "title", "has_person_hint", "split"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_CSV}")
    for cat, items in sorted(by_cat.items()):
        tr = sum(1 for x in items if x["split"] == "train")
        te = sum(1 for x in items if x["split"] == "test")
        print(f"  {cat:10s}: total={len(items):2d}  train={tr:2d}  test={te:2d}")


if __name__ == "__main__":
    main()
