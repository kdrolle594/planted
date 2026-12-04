# Note 2 — How the Fruit tracker works

*What was built, and why. Read it or skip it; nothing here is homework.*

## Planted is a "PWA"
A **progressive web app** is a website that installs like an app. The first time you open it with signal, your phone saves every file it needs (a **service worker** does this). After that it opens and works with no signal at all. On Android: Chrome menu → *Add to Home screen*. On iPhone: Safari share button → *Add to Home Screen*.

## Features plug into one app
The home screen shows a **Today** list and one tile per feature. Right now there's one: **Fruit tracker**. The calendar, My crops and the two scanners will be added the same way later. Each one lives in its own folder (`app/src/features/…`) and adds its own Today reminders.

## Where your photos live
On your phone only, in the browser's built-in database (**IndexedDB**). Nothing is uploaded. Photos are shrunk to 1024 px before saving so they don't fill your phone, and the app asks the browser not to clear its data when storage gets low.

⚠️ Clearing your browser's data for the site would delete them. **Export photos** regularly to keep a copy.

## Where the day counts come from
Each crop has a file in `content/crops/` listing its stages, what each looks like, and a **range of days to pick** from that stage. These are my estimates, all marked `"source": "estimate"`. When your trees disagree, tell me and I'll fix the file.

When you choose a stage, the app takes the middle of the range for "come back" and counts down from the photo date:

> photo on Dec 1 at *full-size green* (10–25 days) → come back around Dec 18

## "From your trees"
Every time you mark a fruit **picked**, the app learns: *"this papaya was full-size green on Dec 1 and picked on Dec 15, so 14 days."* After **5 picked fruits** of the same kind at the same stage, it stops using my estimate. It uses the middle 80% of your own numbers instead and says "from your trees". That's a tiny bit of statistics (percentiles), not machine learning, and it's exactly what the fruit model will build on.

## The export is the training data
**Export photos** saves a `.zip` with every photo plus `labels.csv`: which fruit, which stage, the date, and (once picked) the days it took. When we build the fruit model, those files are what it learns from, and they're also how we'll test it on your own yard.
