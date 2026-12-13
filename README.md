# Planted

An offline phone app (PWA) for growing food in The Bahamas, and a learn-ML-by-building project.

**Built so far:** the Planted app shell and the **Fruit tracker** feature. Photograph a fruit, choose its stage, and get days to pick plus Today reminders. Export your photos as training data for the fruit model.

- Plan: [docs/plan.md](docs/plan.md) · Designs: [docs/superpowers/specs/](docs/superpowers/specs/)
- Lessons and notes: [learn/](learn/)
- Crop facts (stages, day ranges): [content/crops/](content/crops/), one JSON file per crop

## Run the app

Needs [Node.js](https://nodejs.org/) 20 or newer.

```bash
cd app
npm install
npm run dev        # open the printed address; on a phone, use your PC's address on the same Wi-Fi
npm test           # unit and screen tests
npm run build      # production build in app/dist (works offline once loaded)
npm run preview    # serve the production build locally
```

## How the app is organized

- `app/src/shell/`: home screen, Today list, navigation. Every feature plugs in here.
- `app/src/features/fruit-tracker/`: the Fruit tracker feature.
- `app/src/content/`: loads and checks the crop files in `content/crops/`. A bad edit fails the tests and the build.
- `app/src/db.ts`: the one on-device database; each feature owns its tables.

## Train the models

The two models (fruit stage and plant disease) are trained with the code in `ml/`. Plain-language story: [learn/03-models.md](learn/03-models.md). The real training runs on a free Colab GPU: [ml/notebooks/train.ipynb](ml/notebooks/train.ipynb). You only need a local setup to run the tests or poke at the code.

Needs Python 3.12. On Windows (PowerShell or Git Bash), run these from the repo root. Install the CPU-only PyTorch first, using the note from the top of `ml/requirements-lock.txt` (no GPU needed). Without the `--index-url` you'd get the much bigger default build:

```bash
py -3.12 -m venv ml/.venv
ml/.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
ml/.venv/Scripts/pip install -e "ml[dev]"
```

Colab brings its own PyTorch, so the notebook skips this.

Run the tests (they should all pass):

```bash
ml/.venv/Scripts/python -m pytest ml/tests -q
```

The command line steps, in order: `python -m planted_ml fetch | manifest | train | evaluate | export`. Two helpers sit beside them: `sort-sheet` makes numbered contact sheets and a CSV for hand-sorting a mixed folder, and `sample-sheet` draws random manifest photos per source and label so you can check them by eye. Run `python -m planted_ml --help` for the options.
