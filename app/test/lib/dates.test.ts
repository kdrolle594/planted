import { expect, it } from 'vitest'
import { addDays, daysBetween, todayLocal } from '../../src/lib/dates'

it('todayLocal uses the local calendar day, even late in the evening', () => {
  expect(todayLocal(new Date(2026, 11, 4, 23, 30))).toBe('2026-12-04')
  expect(todayLocal(new Date(2026, 0, 1, 0, 5))).toBe('2026-01-01')
})

it('addDays crosses months and years', () => {
  expect(addDays('2026-12-30', 3)).toBe('2027-01-02')
  expect(addDays('2026-03-01', -1)).toBe('2026-02-28')
})

it('daysBetween counts whole days, across DST changes', () => {
  expect(daysBetween('2026-12-01', '2026-12-15')).toBe(14)
  expect(daysBetween('2026-12-15', '2026-12-01')).toBe(-14)
  expect(daysBetween('2026-03-01', '2026-03-15')).toBe(14)
  expect(daysBetween('2026-10-25', '2026-11-08')).toBe(14)
})
