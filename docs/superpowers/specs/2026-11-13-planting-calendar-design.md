# Planted — Bahamas Planting Calendar & My Crops (design)

Date: 2026-11-13 · Status: draft for review
Related: [docs/plan.md](../../plan.md) (overall project plan; this design replaces its section 3 "Grow zone & planting calendar" for v1)

## Intent — why this exists
The user gardens on **Grand Bahama** and plans planting by experience. What they want from the app: **"what can I plant this month?"**, with the ability to look at earlier and later months, so they don't make mistakes like planting tomatoes in peak summer (too hot for fruit to set). Once a crop is planted, they want the app to keep track of it: when it'll be ready, how to water it given the actual weather, and what pests and diseases to watch for.

This is the **first real feature of the Planted app**. It ships before the disease-scanning model, which the user is still learning to build (lessons in `/learn`). It has to be useful on its own and lay the foundation the scanner plugs into later.

**Who decides what's true:** the user's own experience, then the Bahamas Ministry of Agriculture booklet, then Claude's estimates. If the app says something the user knows is wrong for their yard, the app is wrong.

## Goals (v1)
1. **Month view:** opens on the current month. A large month name with ‹ › arrows to move to any other month. It lists **only crops you can plant that month**, each with a one-line reason ("Cool dry nights let flowers set fruit"). A crop in the last month of its window gets a small "last month" tag. Fruit trees also appear in a separate **"In season now"** section (harvest season), alongside a "good month to plant" listing when it's a planting month.
2. **Crop details page:** opened by tapping any crop. Its contents depend on the month and island being viewed:
   - **Harvest:** an estimated window if planted in the viewed month (vegetables: days to maturity; trees: years to first fruit + fruiting season).
   - **Your year:** a 12-month strip showing plant months and harvest months.
   - **Watering:** separate dry-season and wet-season guidance for the selected island, highlighting the season that applies now. Includes the crop's critical watering period (e.g. tomato: flowering and fruit set).
   - **Watch out for:** common pests and diseases for that crop.
   - **Care tips:** a few short lines. Also when and how to tell it's ready to pick.
   - **Source label** on the content: *Ministry booklet*, *User-verified*, or *Estimate — needs checking*.
   - **"Add to My crops"** button.
3. **Island picker:** a list of Bahamas islands. Default is **Grand Bahama**. The choice is saved on the device. No GPS, no account.
4. **My crops:** a personal list of what the user is growing. Adding a crop records a **planting date** (default today, editable) and an optional note. Each entry shows its current stage and estimated harvest ("about 6 weeks to first harvest"), and opens the crop details page. The user can remove an entry or mark it harvested. Later, the scanner adds crops here with one tap (not in v1).
5. **Today list:** shown at the top of the home screen. These are reminders computed when the app opens, from My crops + weather + calendar, for example "Harvest okra (ready ~now)", "Water tomatoes — no rain in 4 days", "Last month to plant cabbage". No push notifications in v1.
6. **Weather-aware watering:** when online, fetch recent rainfall (last ~3 days) and a short forecast for the selected island's coordinates from **Open-Meteo** (free, no API key). Cache the result. Watering advice and Today items adjust to it ("1.2 in. of rain in the last 3 days — skip watering"). If there's no fresh data (older than ~24h, or never fetched), fall back to the island's wet/dry-season advice, and **say which basis is being used**.
7. **Works offline:** after the first load, everything works with no signal except fetching fresh weather.
8. **Crop coverage:** every crop in the Ministry booklet's planting calendar and "home garden" table (~40 vegetables), the 5 booklet herbs (basil, thyme, rosemary, parsley, mint), and the fruits the booklet covers (~25: avocado, banana, carambola, coconut, gooseberry, guava, guinep, hog plum, jujube, key lime, mammee, mango, mulberry, noni, papaya, passion fruit, pigeon plum, pineapple, sapodilla, scarlet plum, sea grape, sour orange, soursop, star apple, sugar apple, tamarind, citrus). The user's priority crops are **tomato, hot (goat) pepper, okra, sweet potato, pigeon peas**. These five get user review first. Sweet potato and pigeon peas aren't in the booklet's calendar, so they get estimates until the user corrects them.

## Non-goals (v1)
- Worldwide support or calculating planting windows from global climate data (the original plan.md section 3). The Bahamas only. Data structures shouldn't rule out adding other regions later, but nothing gets built for it.
- Push/phone notifications, accounts, sign-in, sync, or a backend.
- The disease/pest scanner and the "scan a sick leaf" button. The button stays hidden until the model exists.
- GPS location.
- Per-island planting dates. The booklet gives one national calendar; only the wet/dry seasons differ by island.

## Anti-goals (a failure even if it technically works)
- **Confidently wrong advice.** Every crop's content shows where it came from. Estimates are clearly marked as estimates.
- **Unsafe chemical advice.** The booklet names specific pesticides and fungicides; **the app does not**. Treatment text stays at "organic options + follow the product label + ask the Department of Agriculture" (plan.md rule).
- **Breaking without signal.** Weather is a bonus, never a requirement.
- **Showing crops you can't plant on the month view.** The user explicitly wants only growable crops there.

## Constraints
- **Stack (plan.md, kept):** PWA in `/app`, Vite + React + TypeScript, vite-plugin-pwa (Workbox) for offline, IndexedDB via Dexie for local data, Vitest for tests, static hosting on Vercel. Crop content is versioned files in `/content`.
- **Who writes what:** this is app code, not ML, so **Claude writes it** and explains it as it goes (per the project's "user writes ML, Claude writes plumbing" rule). The user's role here is **reviewer of the farming facts**.
- **Phone-first UI:** must work well at phone width, outdoors, one-handed.
- **The user's level:** basic Python, new to web development. Explanations stay in plain language.

## Decisions made in conversation
| Decision | Whose |
|---|---|
| Start from "what can I plant this month", with month navigation | user |
| Layout: big month name + ‹ ›, crop cards with a one-line reason (mockup "C") | user |
| Month view lists only growable crops | user |
| Tapping a crop opens a details page: harvest, pests/diseases, etc. | user |
| Watering guidance for both wet and dry season | user |
| Bahamas only for v1 | user (Claude proposed) |
| Grand Bahama is the user's island | user |
| All booklet crops + Bahamas fruit trees, not just 5 | user |
| My crops list; scanned plants get added later | user |
| Track planting date + harvest reminders | user |
| Weather-adjusted watering | user |
| In-app Today list for v1; notifications later for home-screen installs; Google sign-in for accounts if needed | user |
| All islands supported via the picker, with one national planting calendar | Claude |
| "Last month" tag; fruit trees' "in season now" section | Claude |
| Open-Meteo for weather; season fallback when offline | Claude |
| Source labels on every crop; booklet drafted by Claude, reviewed by the user over time | Claude |
| Calendar screen is the first screen of `/app` | Claude |
| Corrections: the user tells Claude in chat → Claude edits the crop's file in `/content` and sets its source to *User-verified*. No in-app editing in v1. | user |

## Data sources
- **Primary:** Bahamas Ministry of Agriculture and Marine Resources, *Backyard Farming* booklet (D. Abang-Ntuen, Sept 2008). Uses: the planting calendar, the home-garden table (spacing, depth, days to maturity), critical watering periods, harvest-readiness notes, crop-family rotation, per-island rainy/dry months, fruit tree facts (time to maturity, season), main pests and diseases. The user put the PDF at the repo root (`Firstcopyofbackyardfarmingbooklet12-…pdf`) and pasted its text, plus the chart-version calendar, in conversation. *Claude's call:* the pasted text goes in `content/sources/backyard-farming-2008.txt` and `content/sources/planting-chart.txt` (committed, so facts are traceable); the 8 MB PDF stays out of git (added to `.gitignore`) because it's a government publication we shouldn't redistribute if the repo ever goes public.
- **Known conflicts inside the booklet:** it contains two month-by-month calendars that disagree (a chart version and a text version). For example, the text version has no September and drops okra from November; neither lists tomato for November, while page 21 recommends October and November tomato plantings. **Rule:** a crop counts as plantable in a month if *either* calendar lists it, and the disagreement is recorded on the crop. The user's corrections override both.
- **Per-island wet/dry seasons (from the booklet):** Grand Bahama has heavy rain Sep–Oct and is driest Dec–Apr; New Providence has heavy rain Jun & Oct and is driest Nov–Apr; Abaco has rain Jun & Sep and is driest Dec–Mar; Andros has rain Jun, Sep, Oct and is driest Dec–May; Eleuthera has rain Jun & Oct and is driest Dec–Apr; Exuma has rain Jun & Oct and is driest Dec–Mar; Long Island has rain Jun & Oct and is driest Dec–Apr; Cat Island is driest Feb–Apr (the booklet's rain description is unclear). Islands the booklet covers without season data (Inagua, Mayaguana, Acklins/Crooked, Ragged Island, Bimini, Berry Islands) default to the national pattern (wet ~May/Jun–Oct, dry ~Nov–Apr), marked as an estimate.
- **Season model (Claude's call):** two states, **wet** and **dry**. The booklet only names the heaviest-rain months and the driest months per island, so the months in between are filled from the national pattern it describes (rainy season ~May–Oct, dry ~Nov–Apr): for Grand Bahama, May–Oct = wet (Sep–Oct marked "peak rain"), Nov–Apr = dry. The island's own "driest" months always count as dry. Watering text can still mention "peak rain" months.
- **Fruit-tree planting months (Claude's call):** the booklet says to plant trees "at the start of the rainy season", so trees count as plantable in **May and June** on every island (labeled *Ministry booklet*). Pineapple and banana/plantain (planted from shoots/suckers) follow the same rule unless the user corrects it. Every tree also appears under "In season now" in its fruiting months. A tree with no known fruiting season shows only in its planting months.
- **Gaps** (sweet potato and pigeon pea planting months, hot pepper as distinct from sweet pepper, herbs and fruits missing pest data) are filled from Claude's knowledge of Caribbean growing practice, labeled *Estimate*.

## What "done" looks like
- Open the app on a phone in airplane mode (after one online visit): the month view shows November's plantable crops for Grand Bahama. Arrows move between months; tapping a crop shows its details page.
- Add tomato to My crops with a planting date; it shows stage and estimated harvest, and Today shows relevant reminders.
- Online: watering advice cites recent rainfall. Offline with stale data: it says it's using season advice.
- All crops listed in Goal 8 exist as content with source labels. The user has reviewed their five priority crops and signed off on (or corrected) their months.
- Unit tests cover the month-filtering logic, the harvest-date and stage math, the Today-list rules, and the weather → watering logic, including the offline fallback.

## Later (explicitly not v1)
- **Notifications** for users who add the app to their home screen. On Android this could possibly be done without accounts using Periodic Background Sync + local notifications. iOS needs Web Push from a server, which brings in Supabase and Google sign-in (plan.md phase 3).
- **The scanner** adds results to My crops; "Watch out for" items link to the disease/pest knowledge base and the scanner.
- Other regions/worldwide.

## Left to the builder
- Exact screen design, colors, typography, icons, navigation between Home/Today, Month, and My crops.
- Crop content file format and schema details (one JSON file per crop in `content/crops/` is the expectation).
- How "stage" is modeled (e.g. seedling / growing / flowering / harvest, derived from days since planting).
- Weather thresholds (how much rain counts as "skip watering") and the exact cache-freshness window.
- Island coordinates for the weather lookup.
- Wording of reasons and tips. Keep it short and plain.
