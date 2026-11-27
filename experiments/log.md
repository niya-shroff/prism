# PRISM Experiment Log

## Experiment 1: `laya(vegaml=True)` Zero-Shot Vision Baseline
- **Date:** 2026-11-27
- **Script:** `experiments/exp01_laya_vision.py --per-category 3`
- **Results file:** `experiments/exp01_results.json`
- **Environment:** Apple M4 Pro (24 GB), Python 3.12.13 (`uv`), `laya==0.5.6`, `vegaml==0.20.1`, `torch==2.15.0`, `mps_available=True`
- **Dataset:** 14 held-out test photos from `data/photos_labels.csv` (3 `abstract`, 2 `animals`, 3 `cities`, 3 `nature`, 3 `people`; 3 questions per image: `category`, `has_person`, `lighting_mood`).

### Measured Results
- **Accuracy (`category`):** `0.500` (`7/14`)
- **Abstain rate:** `0.500` (`7/14`)
- **Auto-route rate:** `0.500` (`7/14`)
- **Latency:** `p50 = 1735.3 ms`, `mean = 1824.5 ms` per image (3 questions)
- **Peak RSS memory:** `1036.9 MB` (start `227.9 MB`)
- **Load + warmup (incl. initial HF download):** `55.60 s`

### Observations
1. **Strong `people` / `Yes` prior bias zero-shot:** The 0.8B `vegaml` reader predicted `people` for 7 of 14 images (misclassifying 1 `abstract`, 1 `animals`, 2 `cities`, and 3 `nature` photos) and predicted `has_person >= 0.87` on 13 of 14 images.
2. **Conformal `route` caught most uncertainty, but not all:** All 4 uncertain `abstract`/`animals`/`nature` misses were routed to `review`, though 3 false-confident misses (`abstract`, `cities`, `nature`) still routed to `auto` with confidence `0.60–0.81`.
3. **Reference kernel fallback:** `transformers` logged that `causal_conv1d` and `chunk_gated_delta_rule` fell back to reference PyTorch implementations, which explains the `~1.7 s` per-image latency.

### Next Hypothesis (Experiment 2)
Fitting `laya.Agent(vegaml=True).fit()` on the 47 `train` photos in `data/photos_labels.csv` should remove the `people` prior bias and significantly improve held-out `test` accuracy without touching the 0.8B backbone weights.

---

## Experiment 2: OpenCLIP `ViT-B-32` Zero-Shot & Linear Probe Baseline
- **Date:** 2026-11-27
- **Script:** `experiments/exp02_openclip_baseline.py`
- **Results file:** `experiments/exp02_openclip_results.json`
- **Model:** `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`) on `mps`

### Measured Results
- **Test Zero-Shot Accuracy (32 photos):** `78.12%` (`0.7812`)
- **Test Linear-Probe Accuracy (47 train / 32 test, 73.9 ms fit):** `71.88%` (`0.7188`)
- **On Exp 1's 14-photo balanced subset:** Zero-shot `64.29%`, Linear Probe `85.71%` (vs `laya(vegaml=True)` zero-shot `50.0%`)
- **Embed Latency:** `p50 = 17.8 ms`, `mean = 67.4 ms` per image (~97x faster than `laya(vegaml=True)` p50)
- **Peak RSS Memory:** `1,175.7 MB` (start `386.9 MB`)

### Observations
1. **Speed & embeddings:** OpenCLIP on MPS embeds an image in `17.8 ms` p50 and gives 512-d vectors usable for similarity search, clustering, and zero-shot text-image matching.
2. **Class-imbalance effect in unweighted linear probe:** Because `cities` had 20 training rows vs 11 for `nature` and 4 for `abstract`/`animals`, the unweighted probe dropped `nature` from `87.5%` to `37.5%` on the full 32-photo test set while boosting `abstract` (`33.3% -> 66.7%`) and `cities` (`85.7% -> 92.9%`). Future probes in PRISM should use class-balanced weighting (`weight` per class).

---

## Experiment 3: Hybrid Multimodal vs Text/Metadata Decision Comparison
- **Date:** 2026-11-27
- **Script:** `experiments/exp03_hybrid_comparison.py`
- **Results file:** `experiments/exp03_results.json`
- **Environment:** Apple M4 Pro (24 GB), Python 3.12 (`uv`), OpenCLIP ViT-B-32 on `mps`

### Measured Results
- **Architecture B (OpenCLIP Zero-Shot, Vision Only):** Accuracy = `78.12%`, ECE = `0.1722`, Brier = `0.3199`
- **Architecture A (Objective Metadata Classifier, EXIF/Pixels Only):** Accuracy = `21.88%`, ECE = `0.4468`, Brier = `1.0908`
- **Architecture C (Hybrid Fused Head, CLIP Vision + Metadata):** Accuracy = `65.62%`, ECE = `0.2012`, Brier = `0.4909`
- **Architecture D (WiSE-FT Residual Decision Head, Zero-Shot Prior + Adapted Delta):** Accuracy = `81.25%`, ECE = `0.1875`, Brier = `0.3630`
- **Peak RSS Memory:** `1,369.3 MB` (start `373.9 MB`)

### Observations
1. **WiSE-FT residual head surpasses zero-shot:** Retaining the zero-shot text projection matrix as an unpenalized anchor prior and training a residual delta head with L2 regularization elevates held-out accuracy from `78.12%` to `81.25%`.
2. **Pure objective metadata failure:** Deterministic pixel/EXIF metrics alone achieve only `21.88%` (near random chance), confirming the foundational epistemic principle of PRISM: objective low-level features alone cannot determine artistic/semantic categories without semantic visual embeddings.

