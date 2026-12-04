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
