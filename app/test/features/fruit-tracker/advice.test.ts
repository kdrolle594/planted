import { describe, expect, it } from 'vitest'
import type { FruitStage, Range } from '../../../src/content/types'
import { adviceLines, advise, formatComeBack } from '../../../src/features/fruit-tracker/advice'
import { getStage } from '../../../src/content/catalog'

const growing: FruitStage = { id: 'g', name: 'Full-size green', looksLike: '', readyToPick: false, daysToPick: [7, 21] as Range }

describe('advise', () => {
  it('on the photo day: come back at the middle of the range', () => {
    expect(advise(growing, [7, 21], '2026-12-01', '2026-12-01')).toEqual({ kind: 'come-back', date: '2026-12-15', daysFromToday: 14, range: [7, 21] })
  })
  it('later: the range counts down from today', () => {
    expect(advise(growing, [7, 21], '2026-12-01', '2026-12-10')).toEqual({ kind: 'come-back', date: '2026-12-15', daysFromToday: 5, range: [0, 12] })
  })
  it('once the come-back day arrives: check now', () => {
    expect(advise(growing, [7, 21], '2026-12-01', '2026-12-15')).toEqual({ kind: 'check-now', range: [0, 7] })
    expect(advise(growing, [7, 21], '2026-12-01', '2026-12-30')).toEqual({ kind: 'check-now', range: [0, 0] })
  })
  it('ready stage: pick today', () => {
    expect(advise({ ...growing, readyToPick: true }, [0, 0], '2026-12-01', '2026-12-01')).toEqual({ kind: 'pick-today' })
  })
  it('sapodilla full size: scratch test a week after the photo, never a day count', () => {
    const full = getStage('sapodilla', 'full_size')!
    expect(advise(full, full.daysToPick, '2026-12-01', '2026-12-01')).toEqual({
      kind: 'check-instead', short: 'do the scratch test', text: full.checkInstead!.text, date: '2026-12-08',
    })
  })
})

describe('formatComeBack', () => {
  it('weekday within 6 days, month and day after that', () => {
    expect(formatComeBack('2026-12-08', '2026-12-04')).toBe('Tue')
    expect(formatComeBack('2026-12-10', '2026-12-04')).toBe('Thu')
    expect(formatComeBack('2026-12-11', '2026-12-04')).toBe('Dec 11')
    expect(formatComeBack('2026-12-15', '2026-12-04')).toBe('Dec 15')
  })
})

describe('adviceLines', () => {
  it('come back', () => {
    expect(adviceLines('Papaya', growing, { kind: 'come-back', date: '2026-12-08', daysFromToday: 4, range: [2, 9] }, '2026-12-04'))
      .toEqual({ title: 'Papaya — Full-size green', detail: '~4 days to pick (2–9) → come back Tue' })
  })
  it('one day uses "day"', () => {
    expect(adviceLines('Papaya', growing, { kind: 'come-back', date: '2026-12-05', daysFromToday: 1, range: [0, 3] }, '2026-12-04').detail)
      .toBe('~1 day to pick (0–3) → come back Sat')
  })
  it('pick today', () => {
    expect(adviceLines('Papaya', growing, { kind: 'pick-today' }, '2026-12-04').detail).toBe('Ready to pick → pick today')
  })
  it('check now', () => {
    expect(adviceLines('Papaya', growing, { kind: 'check-now', range: [0, 7] }, '2026-12-04').detail).toBe('May be ready now (0–7 days) → check it today')
  })
  it('check instead', () => {
    expect(adviceLines('Sapodilla', growing, { kind: 'check-instead', short: 's', text: 'Scratch it.', date: '2026-12-08' }, '2026-12-04').detail).toBe('Scratch it.')
  })
})

describe('advise never says "pick" for a stage that is not ready', () => {
  it('a learned range starting at 0 on a non-ready stage gives check-now, not pick-today', () => {
    const closed = getStage('ackee', 'red_closed')!
    expect(advise(closed, [0, 6], '2026-12-04', '2026-12-04')).toEqual({ kind: 'check-now', range: [0, 6] })
  })
})
