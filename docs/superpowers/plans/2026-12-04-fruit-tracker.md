# Planted App Shell + Fruit Tracker Feature Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Planted PWA's shell (home screen with Today list, feature list, offline install) and its first feature, **Fruit tracker**: the user photographs a fruit, picks its fruit and stage from a list, re-photographs it over time, marks it picked, gets days-to-pick advice and Today reminders, and exports labeled photos for training the future model.

**Architecture:** A Vite + React + TypeScript PWA in `/app`. **Fruit tracking is one feature of Planted, not the app.** The shell (`app/src/shell/`) owns the home screen, navigation, the shared Today list and the feature list; each feature lives in `app/src/features/<feature>/` and plugs into the shell through a small `Feature` entry (name, route, Today items). The calendar, My crops and the scanners are added the same way later; features not built yet don't appear. Shared pieces: crop content (`/content/crops/*.json`, loaded by `app/src/content/`), local-date helpers (`app/src/lib/`), and one Dexie database (`app/src/db.ts`) where each feature owns its own tables. Feature decisions (advice, learned ranges, Today items, export rows) are pure TypeScript functions, unit tested; React screens only display them. No model, no backend.

**Tech Stack:** Node 25 / npm 11, Vite, React 19, TypeScript, vite-plugin-pwa (generateSW), Dexie + dexie-react-hooks, fflate (zip), Vitest + jsdom + fake-indexeddb + @testing-library/react.

**Spec:** [docs/superpowers/specs/2026-12-04-fruit-ripeness-design.md](../specs/2026-12-04-fruit-ripeness-design.md) (build order step 1). Shared pieces follow [2026-11-13 calendar design](../specs/2026-11-13-planting-calendar-design.md) so the calendar can reuse them.

## Global Constraints
- Works fully offline after the first load (spec Goal 7, anti-goal "Breaking without signal").
- Phone-first, outdoors, one-handed: big tap targets (≥48px), high contrast, readable in sun.
- Never show a single day number without its range (anti-goal).
- "Maturity" = **ready to pick**.
- No confidence % in this step: there is no model. Hand-picked stages show "Stage chosen by you".
- Learned ranges need **≥5 picked fruits** for a crop + stage; then use the middle 80% of their records, and the card says "from your trees".
- Reminders come **only from tracked fruit** (within this feature; other features add their own Today items later).
- Feature code stays inside `app/src/features/fruit-tracker/`; the shell never imports fruit-tracker internals except its `Feature` entry.
- Sapodilla full-size: always the scratch test, never a day count.
- All crop facts start with `"source": "estimate"`; no pesticide or dosage text anywhere.
- Dates are local calendar dates stored as `YYYY-MM-DD` strings, never UTC timestamps.
- Plain-language UI copy.

## Review Focus
1. **Late-evening photos / time zones:** a photo at 11:30 pm must be dated that local day, not tomorrow (UTC). Pinned in Task 4 (`todayLocal`).
2. **Impossible dates:** a pick date before the fruit's last photo, or any date in the future, must be refused with a plain message, not stored. Pinned in Task 6.
3. **Content changes under saved data:** Claude will edit crop files as the user corrects them, so a saved photo may point at a stage id that no longer exists. The app must not crash; that fruit shows "Stage no longer listed — choose again" and makes no Today item. Pinned in Tasks 7 and 9.
4. **Phone storage:** full-size photos (4–12 MB each) would fill storage and risk the browser deleting data. Photos are shrunk to ≤1024 px JPEG before saving, and the app asks for persistent storage on first save. Pinned in Task 9 (`fitWithin`).
5. **Unsafe fruit advice (ackee):** unripe ackee is poisonous. Its ready stage must say to pick only pods that have split open on the tree by themselves. Pinned in Task 3's content test.

---

## File Structure
```
app/
  package.json, vite.config.ts, tsconfig.json, index.html
  public/icon-192.png, icon-512.png, icon.svg
  src/
    main.tsx, styles.css
    shell/App.tsx             route → screen; header with back button
    shell/routes.ts           hash routes for the whole app
    shell/features.ts         Feature type + list of built features
    shell/Home.tsx            Planted home: Today list + feature list
    shell/today.ts            TodayItem type; merges items from features
    content/types.ts          Crop, FruitStage types (shared)
    content/catalog.ts        load + validate crop JSON (shared)
    lib/dates.ts              local-date helpers (shared)
    db.ts                     one Dexie database; features declare tables
    features/fruit-tracker/
      feature.ts              the Feature entry (name, href, useTodayItems)
      types.ts                TrackedFruit, FruitPhoto
      advice.ts               stage + range → advice; copy
      learnedRange.ts         pick records → user's own ranges
      today.ts                tracked fruit → Today items
      exportRows.ts           CSV rows + zip
      store.ts                tracked-fruit operations
      photo.ts                shrink photo
      ui/AdviceCard.tsx, ui/CropPicker.tsx, ui/StagePicker.tsx
      screens/FruitsHome.tsx, NewFruit.tsx, FruitDetail.tsx, EditFruit.tsx
  test/…                      mirrors src/
content/crops/*.json          one file per crop (shared with calendar later)
learn/02-fruit-tracker.md     plain-language note on how it works
```

---

### Task 1: Planted app shell

**Files:**
- Create: `app/package.json`, `app/vite.config.ts`, `app/tsconfig.json`, `app/index.html`, `app/src/main.tsx`, `app/src/styles.css`, `app/src/shell/App.tsx`, `app/src/shell/routes.ts`, `app/src/shell/features.ts`, `app/src/shell/today.ts`, `app/src/shell/Home.tsx`, `app/src/db.ts`, `app/test/setup.ts`, `app/test/shell/routes.test.ts`, `app/test/shell/today.test.ts`

**Interfaces:**
- Produces:
```ts
type Route = { name: 'home' } | { name: 'fruits' } | { name: 'fruit-new' } | { name: 'fruit'; id: string } | { name: 'fruit-edit'; id: string }
parseRoute(hash: string): Route
href(route: Route): string
interface TodayItem { id: string; text: string; href: string; priority: number }  // lower priority shows first
interface Feature { id: string; name: string; description: string; href: string; useTodayItems(today: string): TodayItem[] }
features: Feature[]                                    // built features only, in display order
mergeTodayItems(lists: TodayItem[][]): TodayItem[]     // stable sort by priority
db: Dexie                                              // name 'planted'; tables added by features (Task 6)
```
npm scripts `dev`, `build`, `preview`, `test` (= `vitest run`), `typecheck` (= `tsc --noEmit`).

- [ ] **Step 1:** Scaffold with `npm create vite@latest app -- --template react-ts` from the repo root, then in `app/`: `npm i dexie dexie-react-hooks fflate` and `npm i -D vitest jsdom fake-indexeddb @testing-library/react @testing-library/jest-dom vite-plugin-pwa`. Delete the template's demo content.
- [ ] **Step 2:** `vite.config.ts`: Vitest `environment: 'jsdom'`, `setupFiles: ['test/setup.ts']`; `server.fs.allow: ['..']` so `../content` can be imported. `test/setup.ts` imports `fake-indexeddb/auto` and `@testing-library/jest-dom/vitest`. (PWA plugin is added in Task 10.)
- [ ] **Step 3: Write the failing test** `test/routes.test.ts`:
```ts
expect(parseRoute('')).toEqual({ name: 'home' })
expect(parseRoute('#/fruits')).toEqual({ name: 'fruits' })
expect(parseRoute('#/fruits/new')).toEqual({ name: 'fruit-new' })
expect(parseRoute('#/fruits/abc')).toEqual({ name: 'fruit', id: 'abc' })
expect(parseRoute('#/fruits/abc/edit')).toEqual({ name: 'fruit-edit', id: 'abc' })
expect(parseRoute('#/nonsense')).toEqual({ name: 'home' })
expect(href({ name: 'fruit', id: 'abc' })).toBe('#/fruits/abc')
// today.test.ts
expect(mergeTodayItems([[{ id: 'a', text: 'A', href: '#/', priority: 2 }], [{ id: 'b', text: 'B', href: '#/', priority: 1 }]]).map(i => i.id)).toEqual(['b', 'a'])
```
- [ ] **Step 4:** Run `npm test` in `app/` → FAIL (module missing).
- [ ] **Step 5:** Implement. Hash routing (no router library) so the static build works offline from any URL. `App.tsx` listens to `hashchange`, shows a header ("Planted" on home; feature name + back button elsewhere) and renders a placeholder per route. `features` starts empty (fruit tracker registers in Task 9). `Home.tsx`: **Today** section (merged items from every feature; each links to its `href`; empty: "Nothing to check today.") and a list of features as large tiles (name + description). The calendar's and scanners' tiles don't exist until those features are built.
- [ ] **Step 6:** `npm test` → PASS; `npm run typecheck` and `npm run build` succeed.
- [ ] **Step 7: Commit** `feat(app): Planted shell with home, routes and Today list`

### Task 2: Crop content format and catalog

**Files:**
- Create: `app/src/content/types.ts`, `app/src/content/catalog.ts`, `content/crops/papaya.json`, `content/crops/sapodilla.json`, `app/test/content/catalog.test.ts`

**Interfaces:**
- Produces:
```ts
type Range = [min: number, max: number]
interface FruitStage {
  id: string                 // snake_case, e.g. "mature_green"
  name: string               // "Mature-green / color break"
  looksLike: string          // one plain sentence
  readyToPick: boolean
  daysToPick: Range          // days from this stage to ready-to-pick; [0,0] when readyToPick
  checkInstead?: { short: string; text: string }  // shown instead of a day count (sapodilla)
}
interface Crop {
  id: string                 // kebab-case, matches file name
  name: string               // "Papaya"
  group: 'tree' | 'garden'
  source: 'estimate' | 'booklet' | 'user-verified'
  fruitStages: FruitStage[]  // in growth order
}
validateCrop(data: unknown, fileName: string): string[]   // [] when valid
crops: Crop[]                // all files, sorted by name
getCrop(id: string): Crop | undefined
getStage(cropId: string, stageId: string): FruitStage | undefined
```
- [ ] **Step 1:** Write `papaya.json` and `sapodilla.json` with the spec's stage sets (spec "Starting stage sets"). Papaya (names in quotes): `young_green` "Young green" [60,90], `full_size_green` "Full-size green" [10,25], `mature_green` "Mature-green / color break" ready [0,0], `past_pick` "Past pick (mostly yellow)" ready [0,0]. Sapodilla: `young` [60,120], `full_size` with `checkInstead: { short: "do the scratch test", text: "Scratch the skin lightly with a fingernail. Green underneath means not ready; brown or yellow-brown means ready to pick." }`, `daysToPick` [0,30], `readyToPick: false`. Both `"source": "estimate"`.
- [ ] **Step 2: Write the failing test** `catalog.test.ts`:
  - `validateCrop` of every real file returns `[]` (load via `import.meta.glob('../../../content/crops/*.json', { eager: true })`).
  - `validateCrop` errors (non-empty) for: id ≠ file name; empty `fruitStages`; duplicate stage ids; `daysToPick` min > max or negative; `readyToPick: true` with range ≠ [0,0]; no stage with `readyToPick: true` and no stage with `checkInstead`; `source` not one of the three; text containing a dosage pattern (`/\b\d+(\.\d+)?\s?(ml|g|oz|tbsp|tsp)\b/i`).
  - `getStage('papaya', 'mature_green')?.readyToPick === true`; `getStage('papaya', 'nope') === undefined`; `getCrop('sapodilla')?.fruitStages[1].checkInstead?.short === 'do the scratch test'`.
- [ ] **Step 3:** Run → FAIL.
- [ ] **Step 4:** Implement `catalog.ts` (glob import, validate at load, throw listing all errors if any file is invalid so a bad content edit fails the build).
- [ ] **Step 5:** Run → PASS.
- [ ] **Step 6: Commit** `feat(content): crop stage format, catalog, papaya and sapodilla`

### Task 3: Write every crop's stages

**Files:**
- Create: one `content/crops/<id>.json` per id below
- Test: `app/test/content/coverage.test.ts`

**Interfaces:**
- Consumes: `crops`, `getCrop`, `validateCrop` from Task 2.

The agreed ids (spec Goal 1):
- **tree:** pomegranate, guava, mulberry, papaya, sapodilla, avocado, banana, plantain, carambola, coconut, gooseberry, guinep, hog-plum, jujube, key-lime, mammee, mango, noni, passion-fruit, pigeon-plum, pineapple, scarlet-plum, sea-grape, sour-orange, soursop, star-apple, sugar-apple, tamarind, orange, grapefruit, lemon, dragon-fruit, surinam-cherry, barbados-cherry, jackfruit, lychee, ackee, fig, cocoplum, custard-apple, atemoya
- **garden:** tomato, cucumber, pumpkin, cantaloupe, watermelon, hot-pepper, sweet-pepper, okra, eggplant, summer-squash, winter-squash, honeydew, snap-bean, pole-bean, pigeon-pea, sweet-corn, christophene

(Pineapple, passion fruit, dragon fruit and the vines are "tree" here, meaning perennial; the group only sorts the picker list.)

- [ ] **Step 1: Write the failing test** `coverage.test.ts`:
  - the set of crop ids equals exactly the list above (both groups), and each crop's `group` matches its list;
  - Task 2's stage sets for guava, pomegranate and mulberry: stage ids in order `guava: young_green, full_size_green, turning` (last ready); `pomegranate: young, coloring, full_color` (last ready); `mulberry: green, red, dark` (last ready);
  - ackee: its ready stage's `looksLike` matches `/split open/i` and `/on the tree/i`, and some stage text says not to force pods open (`/never|don't|do not/i` with `/force|pry/i`);
  - every crop has 2–4 stages, its last stage is either `readyToPick` or has `checkInstead`, and `daysToPick` max values do not increase from one stage to the next.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Write the files. Stage names and `looksLike` describe what you'd see in a photo (color, size, sheen, firmness cues). Day ranges are honest estimates for Bahamian conditions, deliberately wide. `source: "estimate"`. Notes per crop where picking is special: banana/plantain picked as a full green hand ("fingers plump, ridges rounded"); plantain counts as ready while green; watermelon ready = "ground spot creamy-yellow, tendril nearest the fruit dried brown"; cantaloupe ready = "slips off the vine with a light push"; avocado, mango and papaya ready = mature, finishes ripening indoors; citrus ready = full color/size (taste test mentioned in `looksLike`); sweet corn ready = "silks brown and dry, kernels milky when pressed"; okra and cucumber ready while young (over-mature = tough, say so in a `past_pick`-style stage only if it fits in 4 stages).
- [ ] **Step 4:** Run → PASS (also Task 2's validation test).
- [ ] **Step 5: Commit** `feat(content): fruit stages for all 58 crops (estimates)`

### Task 4: Dates and advice

**Files:**
- Create: `app/src/lib/dates.ts`, `app/src/features/fruit-tracker/advice.ts`
- Test: `app/test/lib/dates.test.ts`, `app/test/features/fruit-tracker/advice.test.ts`

**Interfaces:**
- Consumes: `FruitStage`, `Range` (Task 2).
- Produces:
```ts
// lib/dates.ts (shared) — all strings are 'YYYY-MM-DD' local dates
todayLocal(now?: Date): string
addDays(date: string, n: number): string
daysBetween(from: string, to: string): number   // to − from, whole days
// advice.ts
type Advice =
  | { kind: 'pick-today' }
  | { kind: 'come-back'; date: string; daysFromToday: number; range: Range }
  | { kind: 'check-now'; range: Range }
  | { kind: 'check-instead'; short: string; text: string; date: string }
advise(stage: FruitStage, range: Range, photoDate: string, today: string): Advice
formatComeBack(date: string, today: string): string    // 'Tue' or 'Dec 15'
adviceLines(cropName: string, stage: FruitStage, advice: Advice, today: string): { title: string; detail: string }
```
Rules for `advise`, in order: `checkInstead` → `check-instead` with `date = photoDate + 7`. `readyToPick` or `range[0] === 0` → `pick-today`. Otherwise `date = photoDate + round((min+max)/2)`; if `date <= today` → `check-now`; else `come-back`, with `elapsed = daysBetween(photoDate, today)` and shown `range = [max(0, min−elapsed), max(0, max−elapsed)]`.

- [ ] **Step 1: Write the failing tests.**
```ts
expect(todayLocal(new Date(2026, 11, 4, 23, 30))).toBe('2026-12-04')
expect(addDays('2026-12-30', 3)).toBe('2027-01-02')
expect(daysBetween('2026-12-01', '2026-12-15')).toBe(14)
const growing = { id: 'g', name: 'Full-size green', looksLike: '', readyToPick: false, daysToPick: [7, 21] as Range }
expect(advise(growing, [7, 21], '2026-12-01', '2026-12-01')).toEqual({ kind: 'come-back', date: '2026-12-15', daysFromToday: 14, range: [7, 21] })
expect(advise(growing, [7, 21], '2026-12-01', '2026-12-10')).toEqual({ kind: 'come-back', date: '2026-12-15', daysFromToday: 5, range: [0, 12] })
expect(advise(growing, [7, 21], '2026-12-01', '2026-12-15')).toEqual({ kind: 'check-now', range: [0, 7] })
expect(advise({ ...growing, readyToPick: true }, [0, 0], '2026-12-01', '2026-12-01')).toEqual({ kind: 'pick-today' })
expect(advise(growing, [0, 9], '2026-12-01', '2026-12-01').kind).toBe('pick-today')
// sapodilla full_size → check-instead, date 2026-12-08
expect(formatComeBack('2026-12-08', '2026-12-04')).toBe('Tue')
expect(formatComeBack('2026-12-15', '2026-12-04')).toBe('Dec 15')
expect(adviceLines('Papaya', growing, { kind: 'come-back', date: '2026-12-08', daysFromToday: 4, range: [2, 9] }, '2026-12-04'))
  .toEqual({ title: 'Papaya — Full-size green', detail: '~4 days to pick (2–9) → come back Tue' })
// pick-today detail: 'Ready to pick → pick today'
// check-now detail for range [0,7]: 'May be ready now (0–7 days) → check it today'
// check-instead detail: the stage's checkInstead.text
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Parse `YYYY-MM-DD` as a local date at noon to avoid DST edges. `formatComeBack`: 1–6 days ahead → `en-US` short weekday; otherwise `en-US` `{ month: 'short', day: 'numeric' }`. Range dash is an en dash `–`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat(fruit-tracker): local dates and days-to-pick advice`

### Task 5: Learned ranges from the user's trees

**Files:**
- Create: `app/src/features/fruit-tracker/types.ts`, `app/src/features/fruit-tracker/learnedRange.ts`
- Test: `app/test/features/fruit-tracker/learnedRange.test.ts`

**Interfaces:**
- Consumes: `daysBetween` (Task 4); `TrackedFruit`, `FruitPhoto` types (defined here in `types.ts`, re-used by Task 6's store).
- Produces:
```ts
interface TrackedFruit { id: string; cropId: string; name?: string; createdAt: string /* ISO */; pickedOn?: string }
interface FruitPhoto { id: string; fruitId: string; takenOn: string; stageId: string; blob: Blob; width: number; height: number }
interface PickRecord { fruitId: string; cropId: string; stageId: string; days: number }
pickRecords(fruits: TrackedFruit[], photos: FruitPhoto[]): PickRecord[]
learnedRange(records: PickRecord[], cropId: string, stageId: string): { range: Range; count: number } | null
effectiveRange(crop: Crop, stage: FruitStage, records: PickRecord[]): { range: Range; fromYourTrees: boolean; count: number }
```
Rules: one record per (picked fruit, stage), from the **earliest** photo of that fruit at that stage, `days = daysBetween(photo.takenOn, fruit.pickedOn)`. Unpicked fruit give no records. `learnedRange` is `null` under 5 records; otherwise nearest-rank percentiles: `lo = sorted[ceil(0.1·n) − 1]`, `hi = sorted[ceil(0.9·n) − 1]`.
- [ ] **Step 1: Write the failing tests:** 4 picked papayas at `full_size_green` → `learnedRange` null and `effectiveRange` returns the file's range with `fromYourTrees: false`; 5 with days `[9, 14, 11, 20, 12]` → `{ range: [9, 20], count: 5 }`; 10 with days 1..10 → `[1, 9]`; a fruit photographed twice at the same stage (Dec 1 and Dec 5, picked Dec 15) gives one record of 14; an unpicked fruit gives none; records for another crop or stage are ignored.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat(fruit-tracker): learn day ranges from picked fruit`

### Task 6: Tracked-fruit storage

**Files:**
- Create: `app/src/features/fruit-tracker/store.ts`; modify `app/src/db.ts`
- Test: `app/test/features/fruit-tracker/store.test.ts`

**Interfaces:**
- Consumes: `TrackedFruit`, `FruitPhoto` (Task 5), `todayLocal` (Task 4), `getCrop`/`getStage` (Task 2).
- Produces (shared Dexie db `planted`, version 1; this feature's tables are prefixed so other features can't collide: `trackedFruits: 'id, cropId, pickedOn, createdAt'`, `fruitPhotos: 'id, fruitId, takenOn'`):
```ts
class InputError extends Error {}   // message is plain-language, shown to the user
createTrackedFruit(i: { cropId: string; stageId: string; name?: string; photo: { blob: Blob; width: number; height: number }; takenOn: string }): Promise<string>
addPhoto(fruitId: string, i: { stageId: string; photo: {…}; takenOn: string }): Promise<string>
setPicked(fruitId: string, pickedOn: string | null): Promise<void>
setPhotoStage(photoId: string, stageId: string): Promise<void>
changeCrop(fruitId: string, cropId: string, stages: Record<string /*photoId*/, string /*stageId*/>): Promise<void>
renameFruit(fruitId: string, name: string): Promise<void>     // '' clears it
deletePhoto(photoId: string): Promise<void>
deleteFruit(fruitId: string): Promise<void>                    // also deletes its photos
```
- [ ] **Step 1: Write the failing tests** (fresh db per test via `db.delete(); db.open()`):
  - create then read back fruit + photo; ids are UUIDs;
  - unknown crop or stage → `InputError`; `takenOn` after today → `InputError('The photo date can't be in the future.')`;
  - `setPicked` with a date before the latest photo → `InputError('The pick date can't be before the last photo.')`; future → `InputError`; `null` un-picks;
  - `addPhoto` to a picked fruit → `InputError('This fruit is already marked picked.')`;
  - `changeCrop` without a stage for every photo, or with a stage not in the new crop → `InputError`, nothing changed;
  - `deletePhoto` on a fruit's only photo → `InputError('A tracked fruit needs at least one photo. Delete the fruit instead.')`;
  - `deleteFruit` removes its photos.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement; writes that touch both tables use a Dexie transaction. **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat(fruit-tracker): tracked fruit and photos in IndexedDB`

### Task 7: Today items

**Files:**
- Create: `app/src/features/fruit-tracker/today.ts`
- Test: `app/test/features/fruit-tracker/today.test.ts`

**Interfaces:**
- Consumes: `TodayItem` (1), `advise` (4), `effectiveRange`, `pickRecords` (5), `getCrop`/`getStage` (2).
- Produces:
```ts
fruitTodayItems(fruits: TrackedFruit[], photos: FruitPhoto[], today: string): TodayItem[]   // shell's TodayItem; id = 'fruit:<fruitId>', href = '#/fruits/<fruitId>'
fruitLabel(cropName: string, name?: string): string   // 'papaya (by the fence)' / 'papaya'
```
Rules: for each **unpicked** fruit, use its latest photo (by `takenOn`, then insertion order). Items: `pick-today` → `Pick {label} — ready to pick`; `check-now` → `Check {label} — may be ready to pick`; `check-instead` only when its `date <= today` → `Check {label} — {short}`. `come-back` gives no item. Priority (shell sorts by it): pick-today 10, check-now 20, check-instead 30; within one priority, by `createdAt`. A fruit whose crop or stage id is unknown gives no item and doesn't throw.
- [ ] **Step 1: Write the failing tests** covering each rule above, including: the exact text `Check papaya (by the fence) — may be ready to pick`; sapodilla full-size photographed 2026-12-01 → no item on 12-07, `Check sapodilla — do the scratch test` on 12-08; picked fruit → none; stale stage id → none; ordering.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(fruit-tracker): Today reminders`

### Task 8: Export for training

**Files:**
- Create: `app/src/features/fruit-tracker/exportRows.ts`
- Test: `app/test/features/fruit-tracker/exportRows.test.ts`

**Interfaces:**
- Consumes: `TrackedFruit`, `FruitPhoto`, `daysBetween`, `getCrop`/`getStage`.
- Produces:
```ts
const CSV_HEADER = 'photo_file,fruit_id,fruit_name,crop_id,stage_id,taken_on,picked_on,days_to_pick,width,height'
labelsCsv(fruits: TrackedFruit[], photos: FruitPhoto[]): string
buildExportZip(fruits: TrackedFruit[], photos: FruitPhoto[]): Promise<Uint8Array>   // photos/<photoId>.jpg + labels.csv
exportFileName(today: string): string   // 'planted-tracked-fruit-2026-12-04.zip'
```
`days_to_pick` is blank for unpicked fruit; `fruit_name` is the user's short name, CSV-quoted (RFC 4180) when it contains a comma, quote or newline. Rows sorted by `taken_on`, then `photo_file`. Includes photos whose stage id is stale (they're still labeled data; `stage_id` as stored).
- [ ] **Step 1: Write the failing tests:** exact header; a picked fruit with two photos gives two rows with correct `days_to_pick`; unpicked → blank; name `by the "big" fence, left` is quoted as `"by the ""big"" fence, left"`; the zip (unzipped with fflate's `unzipSync`) holds `labels.csv` plus one `photos/<id>.jpg` per photo with matching bytes.
- [ ] **Step 2:** FAIL. **Step 3:** Implement with `fflate.zipSync` (`level: 0` for JPEGs, which are already compressed). **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(fruit-tracker): export tracked photos and labels as a zip`

### Task 9: Fruit tracker screens, plugged into the shell

**Files:**
- Create (under `app/src/features/fruit-tracker/`): `feature.ts`, `photo.ts`, `ui/AdviceCard.tsx`, `ui/CropPicker.tsx`, `ui/StagePicker.tsx`, `screens/FruitsHome.tsx`, `screens/NewFruit.tsx`, `screens/FruitDetail.tsx`, `screens/EditFruit.tsx`; modify `app/src/shell/features.ts`, `app/src/shell/App.tsx`, `app/src/styles.css`
- Test (under `app/test/features/fruit-tracker/`): `photo.test.ts`, `AdviceCard.test.tsx`, `flow.test.tsx`

**Interfaces:**
- Consumes: everything above; `useLiveQuery` for reads.
- Produces: `fruitTracker: Feature` = `{ id: 'fruit-tracker', name: 'Fruit tracker', description: 'Photograph fruit, see days to pick', href: '#/fruits', useTodayItems }`, added to `features`.
- Produces: `fitWithin(w: number, h: number, max: number): { width: number; height: number }`; `shrinkPhoto(file: File, max = 1024): Promise<{ blob: Blob; width: number; height: number }>` (canvas → JPEG quality 0.85, keeps orientation via `createImageBitmap(file, { imageOrientation: 'from-image' })`).

Screens (layout is the builder's; content is fixed):
- **Planted home (shell):** shows the Fruit tracker tile and fruit Today items through the `Feature` entry; nothing else changes in the shell.
- **FruitsHome** (`#/fruits`): big **Track a fruit** button; "Growing" list of unpicked fruit (photo thumbnail, label, `adviceLines` detail); collapsed "Picked" list; **Export photos** button (downloads `exportFileName(today)`; disabled with "No photos yet" when empty).
- **NewFruit:** 1) photo: `<input type="file" accept="image/*" capture="environment">` (opens the camera on phones, gallery as fallback); 2) **CropPicker**: search box + list grouped "Fruit trees" / "Garden", by name; 3) **StagePicker**: one card per stage with name + `looksLike`; 4) optional name ("e.g. by the fence, lowest"), photo date (default today, max today); 5) **AdviceCard** preview, then **Save**. On first save call `navigator.storage?.persist?.()`.
- **FruitDetail:** AdviceCard for the latest photo; photo timeline (date + stage name, newest first); **Add photo** (photo → StagePicker preset to the last stage → date → save); **Mark picked** (date, default today) / **Undo picked**; **Edit**. If the latest photo's stage is unknown, show "Stage no longer listed — choose again" with a StagePicker in place of the card.
- **EditFruit:** rename; change fruit (CropPicker, then a StagePicker per photo, calling `changeCrop`); change a photo's stage; delete a photo; delete the fruit (confirm: "Delete this fruit and all its photos?").
- **AdviceCard:** `title`, `detail` from `adviceLines`; under it "Stage chosen by you", plus " · from your trees (N picks)" when `fromYourTrees`. `InputError` messages show inline under the field that caused them.

- [ ] **Step 1: Write the failing tests:**
  - `fitWithin(4000, 3000, 1024)` → `{ width: 1024, height: 768 }`; `fitWithin(800, 600, 1024)` → unchanged; `fitWithin(3000, 4000, 1024)` → `{ width: 768, height: 1024 }`.
  - AdviceCard renders `Papaya — Full-size green`, `~4 days to pick (2–9) → come back Tue`, `Stage chosen by you` for the Task 4 example, and `from your trees (5 picks)` when given a learned range.
  - `flow.test.tsx` (mock `shrinkPhoto` to return a 1×1 blob): on Planted home tap the **Fruit tracker** tile, then **Track a fruit**, choose a file, pick Papaya, pick "Full-size green", save → back on the fruit page showing `Papaya — Full-size green`; back on Fruit tracker → "Growing" lists it; with a ready-to-pick stage chosen instead, Planted home's Today shows `Pick papaya — ready to pick`. A fruit whose stored stage id is `gone` shows `Stage no longer listed — choose again`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS, plus `npm run typecheck`.
- [ ] **Step 5:** Run `npm run dev` and check at 390×844 (phone size): every screen fits; tap targets ≥48px; the whole flow works by tapping.
- [ ] **Step 6: Commit** `feat(fruit-tracker): screens, registered as a Planted feature`

### Task 10: Offline install, docs, final check

**Files:**
- Modify: `app/vite.config.ts`, `app/index.html`, `README.md`
- Create: `app/public/icon.svg`, `app/public/icon-192.png`, `app/public/icon-512.png`, `learn/02-fruit-tracker.md`

- [ ] **Step 1:** Add `VitePWA({ registerType: 'autoUpdate', workbox: { globPatterns: ['**/*.{js,css,html,svg,png,json}'] }, manifest: { name: 'Planted', short_name: 'Planted', start_url: '.', display: 'standalone', theme_color: '#2f6b3a', background_color: '#ffffff', icons: [192, 512 PNGs] } })`. Simple leaf icon.
- [ ] **Step 2:** `npm run build` → `dist/sw.js` and `dist/manifest.webmanifest` exist; the precache list in `sw.js` includes the bundled JS (which contains the crop content).
- [ ] **Step 3: Offline check.** `npm run preview`, load it once in a browser (Playwright), switch the context offline, reload: Planted home renders, Fruit tracker → Track a fruit → save works, Export downloads a zip. Lighthouse "installable" passes.
- [ ] **Step 4:** `README.md`: how to run (`cd app && npm i && npm run dev`), test, build. `learn/02-fruit-tracker.md`: a plain-language note (≤1 page) on what was built and why: the Planted shell and how features plug in, offline app, where photos are kept, how day ranges become "from your trees", how the export becomes model training data later.
- [ ] **Step 5:** All tests, typecheck and build pass. **Commit** `feat(app): offline install; docs`

---

**Deferred to the model steps (not in this plan):** confidence %, "not sure", "wrong fruit/stage" corrections against a prediction, crop-to-one-fruit tapping, the disease scanner. The calendar, My crops and the scanners join as new folders under `app/src/features/`, each with a `Feature` entry; they reuse `content/crops/*.json` (adding fields), the shared Today list and the shared database.
