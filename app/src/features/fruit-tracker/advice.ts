import type { FruitStage, Range } from '../../content/types'
import { addDays, daysBetween, parseLocal } from '../../lib/dates'

export type Advice =
  | { kind: 'pick-today' }
  | { kind: 'come-back'; date: string; daysFromToday: number; range: Range }
  | { kind: 'check-now'; range: Range }
  | { kind: 'check-instead'; short: string; text: string; date: string }

/** Days after the photo to come back for a fruit whose ripeness a photo can't show. */
const CHECK_INSTEAD_AFTER = 7

/**
 * What to do about a fruit, given the stage seen in its latest photo.
 * `range` is days-to-pick from the photo day: the crop file's, or learned from the user's trees.
 */
export function advise(stage: FruitStage, range: Range, photoDate: string, today: string): Advice {
  if (stage.checkInstead) {
    return { kind: 'check-instead', ...stage.checkInstead, date: addDays(photoDate, CHECK_INSTEAD_AFTER) }
  }
  // Only a stage the crop file marks ready ever says "pick". A not-ready stage whose
  // range starts at 0 (possible once ranges are learned) says "check" instead:
  // e.g. closed ackee pods must never be told "pick today".
  if (stage.readyToPick) return { kind: 'pick-today' }

  const [min, max] = range
  const date = addDays(photoDate, Math.round((min + max) / 2))
  const elapsed = daysBetween(photoDate, today)
  const shown: Range = [Math.max(0, min - elapsed), Math.max(0, max - elapsed)]
  if (min === 0 || date <= today) return { kind: 'check-now', range: shown }
  return { kind: 'come-back', date, daysFromToday: daysBetween(today, date), range: shown }
}

/** 'Tue' when it's within the next 6 days, otherwise 'Dec 15'. */
export function formatComeBack(date: string, today: string): string {
  const ahead = daysBetween(today, date)
  const d = parseLocal(date)
  if (ahead >= 1 && ahead <= 6) return d.toLocaleDateString('en-US', { weekday: 'short' })
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
}

const span = ([a, b]: Range) => `${a}–${b}`

export function adviceLines(cropName: string, stage: FruitStage, advice: Advice, today: string): { title: string; detail: string } {
  const title = `${cropName} — ${stage.name}`
  switch (advice.kind) {
    case 'pick-today':
      return { title, detail: 'Ready to pick → pick today' }
    case 'check-now':
      return { title, detail: `May be ready now (${span(advice.range)} days) → check it today` }
    case 'check-instead':
      return { title, detail: advice.text }
    case 'come-back': {
      const n = advice.daysFromToday
      return { title, detail: `~${n} ${n === 1 ? 'day' : 'days'} to pick (${span(advice.range)}) → come back ${formatComeBack(advice.date, today)}` }
    }
  }
}
