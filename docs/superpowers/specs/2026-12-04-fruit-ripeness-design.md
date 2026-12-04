# Planted — Fruit Ripeness & Days-to-Pick (design)

Date: 2026-12-04 · Status: draft for review
Related: [docs/plan.md](../../plan.md) (overall plan, learning path), [2026-11-13 planting calendar & My crops](2026-11-13-planting-calendar-design.md) (Today list, crop content files, source rules)

## Intent: why this exists
*Scope note: "fruit" here means any fruit or garden produce on the plant, from mango to tomato to watermelon (Goal 1).*

The user grows fruit trees on Grand Bahama. For a tree that's years old, the planting date says nothing about this season's fruit, so the only practical guide to "when do I pick this?" is the fruit itself. The user wants to point the phone at one fruit and get:

1. **which fruit it is,**
2. **what stage it's at,**
3. **how many days until it's ready to pick** (the main thing they asked for), and
4. **what to do now:** "pick today" or "come back Tuesday".

"Maturity" means **ready to pick**, not ready to eat. For papaya (and mango, later) that's mature-green or first color break; the fruit finishes ripening indoors. For mulberry and pomegranate, ready to pick and ready to eat are the same day.

**Claude builds both models** (this fruit model and the disease scanner) and the app, explaining as it goes. The user decided this on 2026-12-04, replacing plan.md's "user writes the ML code" rule for these models. Both models ship in the one Planted app. The user is the reviewer of farming facts and runs training notebooks in Colab/Kaggle (this PC has no NVIDIA GPU).

## Goals (v1)
1. **Fruits: a large range of fruit that grows and fruits in The Bahamas** (user, 2026-12-04). *Proposed list, pending the user's review:*
   - **The user's first five:** pomegranate, guava, mulberry, papaya, sapodilla.
   - **Ministry booklet fruits:** avocado, banana/plantain, carambola (star fruit), coconut, gooseberry, guinep, hog plum, jujube, key lime, mammee, mango, noni, passion fruit, pigeon plum, pineapple, scarlet plum, sea grape, sour orange, soursop, star apple, sugar apple, tamarind, other citrus (orange, grapefruit, lemon).
   - **Other fruit grown in Bahamian yards (Claude's additions):** dragon fruit, Surinam cherry, Barbados cherry (acerola), jackfruit, lychee, ackee, fig, cocoplum, custard apple / atemoya.
   - **Garden produce (user, 2026-12-04):** tomato, cucumber, pumpkin, cantaloupe, watermelon, and other common garden produce. *Claude's rule:* include crops whose harvested part **hangs or sits above ground where a photo can see it**: also hot and sweet pepper, okra, eggplant, squash (summer and winter), honeydew, snap and pole beans, pigeon peas, sweet corn, christophene (chayote). *Left out:* root crops (sweet potato, cassava, onion, carrot, peanut) because the part you pick is underground, and leafy crops (lettuce, callaloo, herbs) because they're picked by size or as needed, not on a ripeness countdown.
   - **The tracking tool covers every fruit on the list from day one.** A fruit only needs a content file with its stages and day ranges, marked *Estimate — needs checking* until the user confirms them.
   - **The model covers fruits as photos allow.** Fruits with public ripeness/stage photos go in first (likely tomato, pepper, cucumber, watermelon, papaya, guava, mango, banana, pineapple, citrus, pomegranate; verified in the data step). The rest join as the user's tracked photos build up. Until then the model says "not sure" for them, and the user picks the stage by hand.
2. **One fruit per photo.** The user frames or taps a single fruit and gets one answer. (Whole-tree labeling of every fruit is later; see "Later".)
3. **Result card:**
   ```
   Papaya — mature-green · 87% sure
   ~5 days to pick (3–8) → come back Tue
   ```
   - **Confidence percentage** (the user asked for this instead of a source label). It is the model's **calibrated** confidence in the fruit-and-stage answer (plan.md lesson 8), so "87%" should be right about 87 times in 100.
   - **Day count + range.** The percentage is about the stage, not the days, so the range stays next to the number.
   - **Action:** "Pick today" only when the stage is ready-to-pick. A stage that isn't ready never says "pick": if its range starts at 0 (possible once ranges are learned from the user's picks), it says "may be ready now, check it today" instead (changed 2026-12-04 after review: closed ackee pods must never be told "pick today"). Otherwise "Come back <weekday or date>", using the middle of the range.
4. **"Not sure"** instead of guessing: below a confidence cutoff (tuned on validation data), for a fruit it doesn't know, or for a blurry photo. Suggest retaking the photo. **Sapodilla:** its skin barely changes as it ripens, so the late stages may be unreadable from a photo. In that case the app says so and describes the scratch test (green under the skin = not ready) instead of giving a number.
5. **Today reminder:** "Come back Tue" adds an item to the home screen's Today list on that day (from the calendar design), e.g. "Check papaya (tree by the fence) — may be ready to pick".
6. **Learning from your trees (approach 3, below):**
   - For a fruit the model doesn't know yet (or before any model exists), the user can track it with a **hand-picked stage** instead of a prediction.
   - A scan can be **saved as a tracked fruit** with the date, the photo, the predicted fruit + stage, and an optional short name ("papaya by fence, lowest").
   - The user can **re-scan** a tracked fruit later (adds a dated photo to it) and **mark it picked** (records the pick date).
   - Each picked fruit gives real records: *stage X seen on date D → picked N days later*.
   - Once a fruit + stage has **≥5 picked records** (*Claude's call*), the app uses the user's own range for it (e.g. middle 80% of their records) instead of the textbook range, and the result card says "from your trees".
   - The user can **export** tracked photos with their labels (stage + days-to-pick) as a file. That's the training data for retraining the model. Uploading is not in v1.
7. **Works offline**, like all of Planted: model, stage tables and tracked fruit live on the device.
8. **Corrections:** on the result card the user can say "wrong fruit" or "wrong stage" and pick the right one. That correction is stored with the tracked fruit and used in exports.

## Non-goals (v1)
- Labeling every fruit in a whole-tree photo (needs an object detector and box-drawing labeling work).
- A model that predicts the day count directly (approach 2). Possible later from the same tracked photos.
- Ripeness after picking (counter ripening), eating-quality, or sweetness.
- Fruit counts or yield estimates.
- Uploading photos, accounts or sync.
- Root crops and leafy crops (see Goal 1).

## Anti-goals
- **A confidently wrong day count.** Always show the range; say "not sure" below the cutoff; never show a single number without its range.
- **Pretending a photo can see what it can't** (sapodilla, see Goal 4).
- **Breaking without signal.**

## Approaches considered
| # | Approach | Trade-off |
|---|---|---|
| 1 | **Stage model + days table.** The model classifies `fruit__stage`; each fruit's content file holds a typical day range per stage. | Works from public photos now; same kind of model (classifier) as the disease scanner. Days are textbook averages, not the user's trees. |
| 2 | **Model predicts days directly** (regression), trained on photos labeled "picked N days later". | Most precise long-term, but nothing works until hundreds of fruits per type have been followed from photo to picking (months), and it's a harder first model. |
| 3 | **1 now, learn ranges from the user's trees** (Goal 6). | Works on day one and gets more accurate with use; the step from 1 to 3 is simple averaging in app code, not more ML. Leaves the door open to 2. |

**Picked: 3** (user).

## The model (Claude-built)
- **Kind:** an image classifier, the same pipeline as the disease scanner (plan.md lessons 2–11: datasets, PyTorch, transfer learning with a small pretrained backbone, evaluation, calibration, ONNX export, browser inference).
- **Labels:** flat classes `fruit__stage` plus `not_a_supported_fruit`. A taxonomy file maps each label to fruit and stage.
- **Starting stage sets** (*Claude's proposal; the user reviews the farming facts*, as with crop content):
  - papaya: young green · full-size green · mature-green / color break (**ready to pick**) · past pick (mostly yellow on tree)
  - guava: young green · full-size dark green · color turning light green / yellow (**ready to pick**)
  - pomegranate: young · full-size, color developing · full color, sides flattening (**ready to pick**)
  - mulberry: green · red · dark / fully colored (**ready to pick**; for dark varieties)
  - sapodilla: young · full-size (**ready to pick only by scratch test**; see Goal 4)
- **Data:** public fruit-ripeness / growth-stage photos where they exist (papaya, guava, pomegranate). **Check each dataset's license and stage labels in lesson 2**; Claude's memory of what exists is unverified. Mulberry and sapodilla depend mainly on the user's own photos. Evaluate on photos from the user's own yard, not just the public test sets (the same lab-vs-field rule as plan.md).
- **Calibration:** temperature scaling; pick the "not sure" cutoff on validation data (lesson 8).
- **Export:** ONNX + `labels.json` + manifest, same format as the disease model.

## Days table (crop content)
Each fruit's file in `content/crops/` gets a `fruitStages` section: stage id, display name, plain description of what it looks like, whether it's **ready to pick**, and a **typical days-to-pick range** (min–max) from that stage. All ranges start as *Estimate — needs checking* until the user confirms them (same correction flow as the calendar design: the user tells Claude in chat, Claude edits the file).

## Constraints
- Stack from plan.md and the calendar design: PWA in `/app` (Vite + React + TS), onnxruntime-web in a Web Worker, Dexie for tracked fruit, Vitest, offline via vite-plugin-pwa.
- Phone-first, outdoors, one-handed.
- The user is new to ML and web development: plain-language explanations of what was built and why.

## Decisions made in conversation
| Decision | Whose |
|---|---|
| Identify fruit, its stage, and days until maturity | user |
| A large range of fruit that grows and fruits in The Bahamas (starting with pomegranate, guava, mulberry, papaya, sapodilla) | user |
| Days-to-pick count is the main output, plus pick-today / come-back advice | user |
| "Maturity" = ready to pick | user |
| One fruit per photo (A); whole tree later | user (Claude recommended) |
| Confidence percentage instead of source label | user |
| Approach 3: stage model + table, learn ranges from the user's trees | user (Claude recommended) |
| Day range shown next to the number | Claude |
| Fruit list beyond the first five; model coverage follows available photos | Claude |
| Come-back → Today reminder | Claude |
| ≥5 picked records before switching to the user's own range | Claude |
| Stage sets above (pending the user's review) | Claude |
| Sapodilla scratch-test fallback | Claude |

## What "done" looks like
- Offline on a phone: photograph a papaya → "Papaya — mature-green · NN% sure · ~N days (a–b) → pick today / come back <day>".
- A non-fruit or blurry photo → "not sure", with retake tips.
- Save a scan as a tracked fruit, re-scan it later, mark it picked; after 5 picked papayas at one stage, that stage's range comes from the user's records and the card says so.
- "Come back Tue" shows up in Today on Tuesday.
- Model eval: top-1 accuracy and calibration (ECE) per fruit on the user's own photos; "not sure" rate reported.
- Unit tests: action logic (pick today vs come back), learned-range switching, Today reminder generation, export format.

## Later
- Whole-tree photos labeling every fruit (object detector). The tracked photos can be re-labeled for it.
- Predicting days directly (approach 2) once enough tracked fruit exist.
- Fruits beyond the agreed list as the user asks for them.
- Uploading consented photos to improve the shared model (plan.md phase 4).

## Build order
1. **Fruit-tracking tool first** (user, 2026-12-04), before any model. It's an app with no model inside. The user photographs a fruit, chooses its fruit and stage from a list, re-photographs it over time, and marks it picked. It records dated photos and pick dates for every fruit on the list, and the user can export them. This is the minimal app shell too: offline PWA, Dexie storage, the fruit content files with stage lists and estimated day ranges. With a hand-picked stage, the result card shows the table's day range and "come back" advice, and tracked fruit create Today reminders.
2. **Disease scanner model** (Claude's call: large public datasets ready; plan.md's main goal).
3. **Fruit model**, trained on public papaya/guava photos plus the user's tracked photos, which also serve as its yard test set. The model then fills in the stage the user used to pick by hand; the user can still correct it.

The calendar and My crops features (2026-11-13 design) can slot in around these; whichever ships first builds the shared pieces (content files, Today list) to that spec.

## Calls made after the builder review (Claude's, open to correction)
- **Separate model.** The fruit model has its own ONNX file, labels and manifest, separate from the disease scanner. The photos are framed differently (whole fruit vs leaf close-up), "not supported" means something different in each, and each can be trained, updated and downloaded on its own. The app picks the model from the screen the user is on ("Check fruit" vs "Scan a sick plant").
- **Dependencies.** This builds on the calendar design's crop content files, Today list and My crops. If the calendar isn't built yet when this feature's app work starts, this feature builds minimal versions of those, to the calendar spec, so nothing has to be redone.
- **Reminders come only from tracked fruit.** One-off scans show "come back Tue" on the card but don't add to Today. Saving as a tracked fruit adds the reminder. A tracked fruit can optionally be linked to a tree in My crops ("papaya by the fence"). Its short name is optional.
- **Sapodilla's ready-to-pick decision always uses the scratch test.** At the full-size stage the card always explains the scratch test instead of a day count, whatever the confidence.
- **v1 is done** when tracking (with hand-picked stage) works for every fruit on the list, and the model works end to end for the fruits that have public photos. The rest join the model as tracked photos come in.

## Left to the builder
- Screen design and where "Check fruit" sits in navigation.
- Dexie schema for tracked fruit and photos; photo size kept on device.
- Export file format (e.g. zip of images + CSV).
- How the user taps one fruit when several are in the frame (crop box vs tap-to-center).
- Exact percentile used for learned ranges.
