# Note 3 — How the Planted models are built

*What was built, and why. Read it or skip it; nothing here is homework.*

There are two models. The **fruit model** looks at a fruit photo and says which stage it is in (for example "papaya, full-size green"). The **disease model** looks at a leaf photo and says what is wrong with it (or that it's healthy). Both are built by the same code in `ml/`. Only the settings and the photos differ: `ml/configs/fruit.toml` and `ml/configs/disease.toml`.

## What a classifier is
A **classifier** is a function. A photo goes in. A list of scores comes out, one score per possible answer. Each possible answer is a **label**, like `papaya__full_size_green` or `tomato__early_blight`. The biggest score is the model's answer.

From lesson 1 you know a photo is just an array of numbers. A classifier turns those numbers into scores. It learns how by being shown thousands of photos with the right label attached. That's **training**.

The labels come from `content/crops/*.json` (fruit stages) and `ml/configs/disease_labels.toml` (diseases, pests, healthy). Every model also gets one extra label for "this isn't something I know". It is `not_a_supported_fruit` for fruit and `unsupported` for disease. It's built in [`taxonomy.py`](../ml/src/planted_ml/taxonomy.py).

**Try this:** open `content/crops/papaya.json` and count the entries under `fruitStages`. Each one becomes a fruit label such as `papaya__full_size_green`. Then open `ml/configs/disease_labels.toml` (it lists 84 disease, pest and healthy labels) and see which crop has the most.

## Where the photos come from
Every photo collection we use has an entry in `ml/sources/sources.toml`. For each one it records the web address, the license, a quote from the license, and the day we checked it. It also records one yes/no answer, `ship_ok`: *are we allowed to share a model trained on this?* Each source also has a **role**:

- `lab`: photos taken in a lab, one leaf on a plain background. Easy, but not like real life.
- `field`: leaves photographed outdoors. Much closer to what you'll take.
- `yard`: your own tracker photos from the Fruit tracker export.
- `negative`: photos of things that are *not* supported, so the model learns to say "no".

Code: [`sources.py`](../ml/src/planted_ml/sources.py) reads the list. [`fetch.py`](../ml/src/planted_ml/fetch.py) builds the download command. [`adapters.py`](../ml/src/planted_ml/adapters.py) turns each downloaded folder into one tidy list of photo + label. Folder names on the internet never match our labels, so each source points to a mapping file, looked up in `ml/sources/mappings/`. A folder with no mapping stops the run. We'd rather stop than guess.

Downloads go into a `.partial` folder first and are renamed only when they finish. So a dropped connection can't leave half a dataset that looks complete. Collections kept in a git repository can name one folder to fetch, like `git:https://github.com/spMohanty/PlantVillage-Dataset#raw/color`. Then only the colour photos download, not PlantVillage's grayscale and cut-out copies. The repository's history folder (`.git`) is deleted afterwards, since we only need the photos.

**Try this:** open `ml/sources/sources.toml` and find a source with `ship_ok = false`. Read its `license_quote` and decide if you agree.

## Why we start from a "pretrained backbone"
Teaching a network from zero to see edges, textures and shapes takes millions of photos. We don't have those. So we borrow a **backbone**: a network already trained on over a million everyday photos (ImageNet). It already knows what edges, spots, veins and curves look like.

We chop off its last layer, which answered "is this a goldfish?", and put on a fresh **head** with one score per Planted label. Then we **fine-tune**: train gently on our photos so the backbone adjusts a little and the head learns our labels.

We try two backbones, `mobilenetv3_large_100` and `efficientnet_b0`. Both are small enough to run on a phone. Code: [`model.py`](../ml/src/planted_ml/model.py) (it's 7 lines, using the **timm** library) and [`train.py`](../ml/src/planted_ml/train.py).

While training:
- **Augmentation** (lesson 1): each time a photo is shown, it's randomly cropped, flipped, brightened and sometimes blurred. See `train_transform` in [`preprocess.py`](../ml/src/planted_ml/preprocess.py).
- **Class weights**: rare labels get a bit more say, so the model doesn't just learn the common ones. See [`dataset.py`](../ml/src/planted_ml/dataset.py).
- After every **epoch** (one pass over all the training photos) the run saves a checkpoint file `last.pt`. If Colab disconnects, reconnect and rerun the settings cell and Steps 1-4 first, because Colab wipes its runtime and the `/content/Planted` code copy. Then rerun the train cell. It **continues from the last finished epoch**. Don't change settings like `epochs` or `batch_size` partway through a run; the saved progress wouldn't match them. Don't rebuild the manifest partway through either. The checkpoint keeps a **SHA-256 fingerprint** of the manifest file, and `train` refuses to continue if the file has changed, because a new manifest can move photos between the piles below. Start a new run instead (or, if you're sure, add `--allow-manifest-change`).

**Try this:** in `ml/configs/fruit.toml`, change `epochs` from 20 to 5 *before* a fresh run. How much worse is the result in `report.md`?

## Train, validation and test
The **manifest** is a spreadsheet (a CSV file) listing every usable photo, its label, and which pile it belongs to. We split the photos into three piles, in [`manifest.py`](../ml/src/planted_ml/manifest.py):

- **train**: the model learns from these.
- **val** (validation): used to *tune* things while we build, like the "not sure" cutoff below.
- **test**: locked away. Used once at the end for an honest grade.

Like an exam: practice questions, a mock exam, and the real exam. If the model saw the real exam questions while studying, its mark would mean nothing.

**Why tracked photos of one fruit stay together.** In the Fruit tracker you photograph the *same* papaya every few days. Those photos look almost alike. If one went to train and its twin to test, the model would "recognise" the twin and look brilliant. That's **leakage**. So every photo has a **group** (for tracker photos, the fruit it belongs to). The split is decided from the group, never per photo. All photos of one fruit land in the same pile.

**Duplicates too.** The manifest fingerprints every file (a **SHA-1 hash**). Identical files are dropped, keeping one copy. It also drops unreadable and tiny photos, and any label with fewer than `min_images_per_class` training photos. It writes a report saying what it dropped and why. Read it before training.

**Why test is field and yard photos only.** Lab photos are easy: clean background, one leaf. A model can score 99% on lab photos and still fail on your tomato plant in the sun. So the test pile only holds photos like the ones you'll take: `field` and `negative` for disease, `yard` and `negative` for fruit (`test_roles` in the config). Lab photos go to train and val only. The grade then means "how well will it do in a Bahamas yard?"

**Look before you train.** The notebook's Step 6b runs `sample-sheet`. It picks 12 random photos from the manifest for each source and label, and draws them as one picture each in `runs/<model>/samples/` on Drive. The title says the source, its role and the label. It's a quick way to catch a wrong role (a "field" source that is really lab photos) or a wrong label, before the model learns it. Code: `write_sample_sheets` in [`sorting.py`](../ml/src/planted_ml/sorting.py).

**Try this:** build a manifest, open the `.report.md` next to it, and count the dropped duplicates.

## "87% sure": calibration
A model's raw scores are **logits**. A function called **softmax** turns them into numbers that add to 1, which look like percentages. But they're often *too confident*. A model that says "95%" may be right only 80% of the time.

**Calibration** fixes that, with one number called the **temperature** (T). We divide the logits by T before the softmax. T above 1 softens the model, T below 1 sharpens it. We pick the T that makes the percentages most honest on the **val** photos. Never the test photos. [`calibrate.py`](../ml/src/planted_ml/calibrate.py) does it (`fit_temperature`).

To check, it measures **ECE** (expected calibration error): *when the model says 90%, how far off is it from being right 90% of the time?* The report shows ECE before and after. Smaller is better.

After calibration, "87% sure" means: *photos where the model says about 87% are right about 87% of the time.* That's the whole point. The app can tell you something honest.

### How the "not sure" cutoff was picked
When the top answer is below some **cutoff**, the app should say "not sure" instead of guessing. Where do we put the cutoff?

`choose_cutoff` tries every confidence level on the **val** photos. It keeps the lowest one where the answers the app would show are right at least `accept_precision` of the time. That's 90% in both configs. "Shown" means the top answer isn't "unsupported" and the confidence is at or above the cutoff. A lower cutoff means fewer "not sure" replies. If no cutoff reaches 90%, the cutoff is 1.0, so the model always says "not sure". Test photos are never used for this.

**Try this:** in `ml/configs/disease.toml` set `accept_precision = 0.95`, rerun `evaluate`, and compare the **not sure** column in `ml/experiments.md`. The stricter the rule, the more often it says "not sure". Why is that a fair trade?

## Top-3, the confusion matrix and the quality gate
The test grade, in [`evaluate.py`](../ml/src/planted_ml/evaluate.py), has a few parts:

- **Top-1**: the best guess was right.
- **Top-3**: the right answer was among the best three guesses. This matters for the app. Showing three possible diseases is useful even when the first guess is wrong. Disease has a **gate**: `gate_top3 = 0.85`, meaning top-3 must reach 85% on field photos, or `evaluate` says "Gate NOT passed".
- **Confusion matrix**: a grid. Each row is the true label, each column is what the model said. A perfect model has numbers only on the diagonal. Off-diagonal numbers show which labels get mixed up, such as two blights that look alike. The biggest mix-ups are what to fix next.
- **Per-crop results**, only judged when there are at least `judge_min_photos` test photos. Otherwise the report says "not judged yet" rather than a number that means nothing.
- **Not sure rate**, and **unsupported accepted**: how often a photo that is *not* a supported crop still got a crop answer. We want that close to zero.

**The crop answer.** The disease model also answers "what crop is this?". It adds up the probabilities of each crop's labels and picks the crop with the highest total. Example: `tomato__early_blight` 30% + `tomato__healthy` 25% + `tomato__leaf_mold` 10% = tomato 65%. Beats pepper at 20%, even though no single tomato label topped 30%. The app uses this for the line "Tomato · healthy".

**Try this:** after a run, open `report.md` for the tables per label and per crop. Then open `confusion.csv` in the same run folder (rows are the true label, columns are what the model said). Find the two labels that get confused most. Do they look alike in real life?

## What the export files are
`export` ([`export.py`](../ml/src/planted_ml/export.py)) writes the files the phone app will download:

- `model.onnx`: the model itself, in **ONNX**, a format that runs in a browser and on phones. The temperature is baked in, so what comes out is already calibrated probabilities.
- `labels.json`: the label list, each with its crop and stage or condition.
- `model-manifest.json`: version, file size, a **SHA-256 fingerprint** of the model file, the preprocessing recipe, the cutoff, and the test results. The app can check it got the right file.
- `parity/`: a handful of photos plus `parity.json`, the answers Python got for them. Each entry also names the photo's source and its path inside that source's folder, so you can find the original. Later, the app's own preprocessing is run on these same photos. If its answers differ, the app is shrinking or normalising photos differently from training. That silently wrecks accuracy (lesson 1).

**Parity photos are cleaned.** They're re-saved with every piece of hidden photo data (**EXIF**: GPS location, phone model, time) removed. Only **rotation** is kept, so the photo still faces the right way. No location or phone details leave the building.

**Shrinking to int8.** A model normally stores each number in 32 bits (`fp32`). **Int8** uses 8 bits. That gives a smaller file and a faster phone, but with a little rounding. Export tries int8, and keeps it only if both hold on the val photos:

1. top-1 accuracy drops by at most 1 point, and
2. the int8 and full models give the same answer on at least 99% of photos.

If not, it ships the full-size model. It also refuses a file over `max_model_mb` (10 MB).

**The shipping check.** Run `export` with `--ship` for a real release. It refuses unless every training source, *and* every source of the parity photos, is licensed to share (`ship_ok = true`). Without `--ship` you get a test-only model, marked `shipOk false` in the manifest. See `assert_shippable` in [`sources.py`](../ml/src/planted_ml/sources.py).

**The non-commercial rule.** Some photo collections, such as MangoLeafBD, may only be used non-commercially. These are marked `noncommercial = true`. A `--ship` export that used them also needs `--noncommercial-ok`. The manifest then says `"nonCommercial": true`, and its `credits` list names every source the model learned from. Planted can use them only while it stays free, with no ads, paid tiers or in-app purchases. If that changes, retrain without them first.

**The ShareAlike rule.** PlantVillage, the disease model's big lab collection, is licensed CC BY-SA 3.0. "SA" means **ShareAlike**: anything built from it must be shared under the same license. So the shipped disease model must credit PlantVillage and be released under CC BY-SA. Export spots this by itself. When any source's license says "SA" or "ShareAlike", `model-manifest.json` gets `"modelLicense": "CC-BY-SA-3.0"`. Otherwise `modelLicense` is `null`. The app should show that license and the `credits` list next to the model.

A real disease release needs both flags, `--ship --noncommercial-ok`, because MangoLeafBD is non-commercial.

**Try this:** run the notebook's export cell as it is. It runs without `--ship`. The files land in `<run>/export/` on Drive. Open `model-manifest.json` there. Find `precision`, `bytes` and `shipOk`.

## Running it: the Colab notebook
Training needs a GPU, which most laptops lack. So we use the free one on Google Colab: [`ml/notebooks/train.ipynb`](../ml/notebooks/train.ipynb). It's a short checklist of cells. Each cell runs one command of `python -m planted_ml` (the entry point is [`__main__.py`](../ml/src/planted_ml/__main__.py)): `fetch`, `manifest`, `sample-sheet`, `train`, `evaluate`, `export`.

Where things live:

- **The code** is cloned from `https://github.com/kdrolle594/planted` each session. Colab's own disk is wiped when it disconnects, so nothing you need is kept there.
- **Everything else is on Google Drive**, under `MyDrive/Planted/`: the downloaded photos (`data/raw`), the manifest, each run (`runs/<model>/<run>`), and the experiment log (`experiments.md`).

**Try this:** open the notebook in Colab and read only the cell comments, top to bottom, without running anything. Then find which Step writes `report.md`. (Running cells is optional and costs nothing, but reading is safest.)

After a run, copy the new row from the Drive `experiments.md` into `ml/experiments.md` in the repo (or ask Claude to). Each row is one run: date, model, backbone, sources, top-1, top-3, not-sure rate, size.

## How to retrain when more tracked photos come in
As you use the Fruit tracker, you collect more labelled photos of your own trees. They're the best training data we have, because they match your yard. To fold them in:

1. In the app, **Export photos** (see note 2). You get a `.zip`.
2. Unzip it as a new folder inside `MyDrive/Planted/data/raw/<id>/`, where `<id>` is the source id of the `yard` (tracker) entry in `ml/sources/sources.toml`. Keep each export's own folder name, `planted-tracked-fruit-<date>` (for example `planted-tracked-fruit-2026-12-20`). The folders are read in name order, so when two exports hold the same photo the one with the newer date wins. Keep earlier exports there too. Two exports made on the same day get the same name, so the second would land on top of the first. Rename the second one by adding `-2` to the end (`planted-tracked-fruit-2026-12-20-2`). That name sorts after the first, so its labels win.
3. Open the notebook. Set a **new** `RUN` name. A new manifest needs a new run folder.
4. Run the cells top to bottom: manifest (read its report), train, evaluate.
5. Compare the new row in `experiments.md` with the old one. Better? Export a new `VERSION`.

**Try this:** after your next retrain, compare the old and new rows. Did top-3 go up? Did "not sure" go down?

## Sorting a mixed folder by hand
Some collections put two of our stages in one folder. For example, the tomato set's "Immature" folder holds both young green and full-size green tomatoes, and the banana set's "Keep" folder holds both young and filling bunches. Their mapping says `"sort"`. Photos in a `"sort"` folder stay out of training until you give each one a label. Code: [`sorting.py`](../ml/src/planted_ml/sorting.py).

1. In the Colab notebook, after the fetch cell, add a cell and run it (swap in the source id, e.g. `tomato-maturity-bd`):
   `!cd /content/Planted && python -m planted_ml sort-sheet --config ml/configs/fruit.toml --raw $RAW --source banana-bunch-harvest --out /content/drive/MyDrive/Planted/sorting`
2. In `MyDrive/Planted/sorting/` you get `banana-bunch-harvest.csv` and pictures named `banana-bunch-harvest-sheet-001.jpg`, `-002.jpg` and so on. Each sheet shows 36 photos, each with a number.
3. Open the CSV in Google Sheets. For each number, type the label in the `label` column. Use the full label, for example `banana__young` or `banana__filling` (or `tomato__young_green` / `tomato__mature_green`), any other stage of that crop if it fits better, or `skip` for a photo you don't want. You can leave rows blank and come back later. Copy-paste or fill-down saves typing.
4. Download it as CSV. Save it in the repo as `ml/sources/sorted/<source id>.csv` (same name), then commit and push it (or ask Claude to). Push it to the branch the notebook downloads: `master` unless you changed `BRANCH` in the settings cell. The notebook only sees labels on that branch.
5. Next time the manifest cell runs, it uses your labels. Its report lists blank rows as "not sorted yet" and `skip` rows as "sorted as skip". A typo shows up as "label not in taxonomy".

Running `sort-sheet` again keeps every label already in the repo's CSV, and every label in the CSV already in the sorting folder on Drive, so you can sort a few sheets at a time. If the two disagree, the Drive copy wins and the command prints the photo. Photos are matched by their file contents (a sha1 fingerprint), not their path, so the CSV keeps working if the folder moves.

**Try this:** sort one sheet (36 photos) and count how many you weren't sure about. Those are the ones the model will find hard too.

## Words you've met
- **Label**: one possible answer. **Classifier**: photo in, scores per label out.
- **Backbone / head / fine-tune**: the borrowed vision network, the new answer layer, and gently training both.
- **Train / val / test**: practice, mock exam, real exam.
- **Leakage**: test or val photos that secretly twin a training photo.
- **Logits / softmax / temperature**: raw scores, turning scores into percentages, and the dial that makes the percentages honest.
- **ECE**: how far "x% sure" is from the true hit rate.
- **Gate**: a minimum score a model must reach (disease: top-3 of 85%) before we call it good enough.
- **Parity**: the app and Python giving the same answers on the same photos. `parity/` holds the test photos.
- **EXIF**: hidden data inside a photo file (GPS location, phone model, rotation).
- **Manifest**: the CSV listing every photo, its label and its pile.
- **Top-1 / top-3**: right answer is first, or in the best three.
- **Confusion matrix**: true label versus predicted label, as a grid.
- **ONNX / int8**: a portable model file, and a smaller, rounder way to store its numbers.
