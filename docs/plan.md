# Planted — Offline Crop Disease & Pest ID (PWA)

## Context
Greenfield project in `D:\Dev Work\Planted` (empty). The goal is a phone app (PWA) that identifies **common food crops, their diseases, and insect pests** from a photo, and **works fully offline**. Users are both **home gardeners** and **farmers/growers** (often in fields with poor signal). The user is newer to ML and has handed all tool/data choices to Claude. After an ID, users get **treatment advice**, keep a **scan history/field log**, can **sign in and sync**, and can **confirm/correct results to improve the model**.

The app also gives **location-aware growing info** for the scanned crop: grow zone, planting windows, and what to do this month. It must work **worldwide**, with **The Bahamas as the first priority** (the user is there).

Success = a grower in a field with no signal photographs a sick tomato leaf and, in under a second, gets a correct answer in their top 3 plus what to do about it.

### Goals / non-goals / anti-goals
- **Goals (v1):** ~20–30 common food crops, their major diseases, ~20–40 common crop pests; on-device inference; offline-first app; offline planting calendar for any location.
  - Temperate staples: tomato, potato, pepper, corn, apple, grape, strawberry, squash, bean, cabbage, onion.
  - **Caribbean/tropical staples (Claude's call, given the Bahamas priority):** hot pepper, okra, sweet potato, cassava, pigeon pea, papaya, citrus, banana/plantain, mango, watermelon. Pests include whitefly, Asian citrus psyllid (citrus greening), pink hibiscus mealybug, fall armyworm.
- **Non-goals (v1):** identifying arbitrary plant species, ornamentals/houseplants, weeds, nutrient deficiency diagnosis, native mobile apps.
- **Anti-goals:** a confident wrong answer (always show confidence + top-3, and "not sure / not a supported crop"); unsafe chemical advice (no dosages; point to product label and local extension service); app that breaks without network.

## How we work: learn-by-building (user writes, Claude coaches)
The user wants to **learn computer vision and ML** through this project. They know some Python basics. For the ML parts, **the user writes the code**. Claude:
1. explains the concept first (short, plain language, a diagram or tiny example),
2. gives a small, scoped task with a clear "done when…" check,
3. reviews the user's code, asks guiding questions rather than handing over fixes, and only shows a solution if the user is stuck or asks,
4. ends each lesson with a short recap and "try changing X and see what happens" experiments.

Claude writes the plumbing (PWA, sync, backend, build config) but explains it as it goes. The user can take over any piece they want. Lesson notes live in `/learn/NN-topic.md` (concept notes, task, the user's reflections), so the project doubles as a course log.

**Learning path (mapped to the build):**
| # | Lesson | User builds |
|---|--------|-------------|
| 1 | Python for ML: NumPy arrays, images as arrays, Jupyter/Colab | Load a leaf photo, crop/resize/flip it by hand |
| 2 | Datasets & labels: train/val/test splits, class imbalance, data leakage | `data.py`: download PlantVillage/PlantDoc, build the label taxonomy, split |
| 3 | PyTorch basics: tensors, `Dataset`/`DataLoader`, GPU | Custom `Dataset` + augmentation pipeline; visualize a batch |
| 4 | How CNNs see: convolutions, feature maps | Train a tiny CNN from scratch on 5 classes (to feel why it's hard) |
| 5 | Transfer learning: pretrained backbones, fine-tuning, learning rate | Fine-tune MobileNetV3 with timm (`train.py`) |
| 6 | Evaluation: accuracy vs top-3, confusion matrix, overfitting, lab-vs-field gap | `eval.py`; discover the PlantVillage→field-photo drop |
| 7 | Fixing the data: augmentation, background randomization, mixing in field data | Improve field accuracy; log experiments |
| 8 | Honest confidence: softmax, calibration, temperature scaling, "unknown" class | Calibrate + pick the "not sure" threshold |
| 9 | Explainability: Grad-CAM heatmaps (is it looking at the leaf or the background?) | Grad-CAM on mistakes |
| 10 | Shipping models: ONNX export, quantization, speed vs accuracy | `export.py`; check parity with PyTorch |
| 11 | Running in the browser: preprocessing parity, ONNX Runtime Web | Write the TS preprocessing function (Claude scaffolds the app) |
| 12 | Improving with user data: active learning, retraining, versioning | `pull_feedback.py` + retrain |

Pace: one lesson at a time. The user decides when to move on. Experiments are logged in a simple `ml/experiments.md` table (later optionally Weights & Biases / TensorBoard, taught in lesson 7).

## Architecture (Claude's calls, all reversible)
Monorepo:
```
/ml        Python training pipeline (PyTorch + timm), runs on free Colab/Kaggle GPU
/app       PWA: Vite + React + TypeScript
/content   Disease/pest knowledge base (Markdown/JSON, versioned, human-reviewed)
/supabase  DB schema, RLS policies, storage buckets
```

### 1. Model (`/ml`)
- **Tropical-crop data:** add the cassava leaf disease dataset (Makerere/Kaggle), banana, mango-leaf, citrus, and papaya disease datasets, and iNaturalist Caribbean observations. Coverage for these is thinner, so they are flagged for extra field-photo collection (and the feedback loop helps here).
- **Data:** PlantVillage (lab photos, 38 crop×condition classes), **PlantDoc** (real field photos, critical for real-world accuracy), **IP102** filtered to food-crop pests, iNaturalist research-grade crop/pest photos to fill gaps, plus a "not supported" negative class (non-crop plants, random scenes). **Verify each dataset's license before shipping** (some are research-only).
- **Labels:** one flat classifier over `crop__condition` (e.g. `tomato__early_blight`, `tomato__healthy`) + `pest__<name>` + `unsupported`. A taxonomy file maps labels to crop / type / knowledge-base IDs.
- **Model:** fine-tune a pretrained **MobileNetV3-Large** (baseline) vs **EfficientNet-B0** in timm; pick the most accurate one under ~10 MB that runs in under 300 ms on a mid-range phone.
- **Domain gap fix:** heavy augmentation (random backgrounds, lighting, blur, crops); evaluate **only on field photos** (PlantDoc test split + held-out iNaturalist), not on PlantVillage.
- **Export:** ONNX → int8 quantized; also export `labels.json` + `model-manifest.json` (version, input size, normalization, thresholds).
- **Calibration:** temperature scaling so confidences are honest; tune the "not sure" threshold on validation data.
- Deliverables: `ml/notebooks/train.ipynb` (Colab), `ml/src/{data,train,eval,export}.py`, eval report with per-class accuracy and confusion matrix.

### 2. PWA (`/app`)
- Vite + React + TS, **vite-plugin-pwa (Workbox)**: precache app shell, model, labels, knowledge base, so everything works offline after first load. Model updates come through the manifest version.
- **Inference:** `onnxruntime-web`, WebGPU when available with WASM fallback, run in a **Web Worker** so the UI stays smooth.
- **Camera:** `getUserMedia` live view + file/gallery fallback; client-side resize/crop to model input.
- **Results screen:** top-3 with calibrated confidence, "not sure / unsupported crop" state, tips for retaking the photo, link to the knowledge-base entry.
- **Knowledge base:** from `/content`, bundled JSON. For each condition: description, symptoms, how it spreads, prevention, organic and conventional treatment (active-ingredient classes only, "follow the label", "contact your local extension service"), sources.
- **Local storage:** IndexedDB via **Dexie** for scans (thumbnail, result, date, optional GPS, notes) and an **outbox** queue for pending sync/feedback.
- **Field log:** list/filter scans by crop, condition, and date.

### 3. Grow zone & planting calendar (offline, worldwide)
**Key design point:** frost dates don't work in the tropics. The Bahamas is frost-free (USDA zones ~10b–12), so planting is driven by **heat and the wet/dry season**. For example, tomatoes are a cool, dry-season crop there (roughly Oct–Mar), not a summer crop. So the calendar is computed from **monthly climate normals**, not just frost dates.
- **Location:** GPS (works offline), or pick a country/island from a bundled list. The location stays on the device.
- **Climate data:** a downsampled global grid of monthly mean min/max temperature + rainfall (from WorldClim or CHELSA, ~0.5°, land only, quantized; target ≤3 MB, lazily cached). Plus a **curated table of Bahamas islands** (New Providence, Grand Bahama, Abaco, Eleuthera, Andros, Exumas, Long Island, …) from station normals, because a coarse grid misses small islands.
- **Zone:** USDA-style hardiness zone derived from the estimated annual extreme minimum (shown as "Zone 11a" worldwide), plus a plain-language climate label (tropical wet/dry, temperate, …).
- **Crop profiles** (`/content/crops/*.json`): germination and growth temperature ranges (min/optimal/max), heat and frost tolerance, rainfall/wet-season sensitivity, days to maturity, start-indoors/transplant offsets.
- **Calendar engine** (`app/src/calendar/`): for each month, check whether the crop's temperature window holds for the days to maturity → **planting windows**, expected harvest months, and "this month: plant / protect / harvest" tips. Frost-based offsets apply where frost exists. Pure TypeScript, unit tested.
- **UI:** the results screen and crop page show "Growing in *Nassau, Zone 11b*: best planting Oct–Feb; avoid Jun–Sep (heat + rain → blight risk)". Disease entries note seasonal risk for that location. Users can also browse crops without scanning.
- **Sanity check:** compare the Bahamas output against Bahamas Ministry of Agriculture / Caribbean extension planting guides, and the US output against published frost-date calendars.

### 4. Backend (`/supabase`), optional and online-only
- **Supabase**: Auth (email magic link + Google), Postgres tables `scans` and `feedback`, Storage bucket for consented photos, RLS so users only see their own data.
- **Sync:** the outbox flushes on the `online` event / Background Sync; last-write-wins per scan; the app stays fully usable signed out.
- **Feedback loop:** the user confirms or corrects a label → with explicit consent, the photo and label are uploaded → a periodic export script (`ml/src/pull_feedback.py`) feeds them into retraining → a new model version ships through the manifest.
- **Hosting:** static PWA on Vercel.

## Phases
0. **Model (lessons 1–10, user-built):** the user trains the baseline in Colab and measures field-photo accuracy. *Decision point:* if top-3 accuracy on field photos is below about 85%, fix the data before building UI.
1. **Offline scan MVP:** PWA + camera + on-device inference + results + knowledge base (first 5 crops' content).
2. **Field log:** Dexie history, filters, notes, GPS.
2b. **Grow zone & calendar:** climate grid + Bahamas island table, crop profiles, calendar engine, UI. Bahamas crops first.
3. **Accounts & sync:** Supabase auth, schema, RLS, outbox sync.
4. **Feedback & retrain:** consented uploads, retrain script, model versioning and rollout.
5. **Content and coverage:** expand the knowledge base to all classes; expert review of treatment text.

## Left to the builder
Exact crop/pest class list (driven by data availability), UI visual design, quantization settings, knowledge-base writing style.

## Verification
- **ML:** `eval.py` on the field-photo test set reports top-1/top-3 accuracy, per-class recall, calibration (ECE), and the unsupported-class false-accept rate. The ONNX output must match the PyTorch output on a sample batch.
- **App:** Vitest unit tests for preprocessing (pixels match the Python pipeline), the inference wrapper, and the outbox. Playwright e2e: load the app, go offline in DevTools, reload, scan a fixture image, and check the expected label and knowledge-base page.
- **Real-device:** install the PWA on Android Chrome and iOS Safari, turn on airplane mode, scan real plants, and check latency under 1 s.
- **Calendar:** Vitest fixtures check that Nassau tomato → Oct–Mar window, Ohio tomato → transplant mid-May, and Nairobi results are plausible. Run with GPS offline.
- **Lighthouse PWA audit** passes; the Supabase RLS test confirms user A can't read user B's scans.
