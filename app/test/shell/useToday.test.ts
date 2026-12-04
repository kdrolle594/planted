import { act, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { useToday } from '../../src/shell/useToday'

afterEach(() => vi.useRealTimers())

it('moves to the new day when the app comes back to the screen', () => {
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime(new Date(2026, 11, 4, 22, 0))
  const { result } = renderHook(() => useToday())
  expect(result.current).toBe('2026-12-04')
  vi.setSystemTime(new Date(2026, 11, 5, 7, 30))
  act(() => { document.dispatchEvent(new Event('visibilitychange')) })
  expect(result.current).toBe('2026-12-05')
})

it('moves to the new day at midnight while open', () => {
  vi.useFakeTimers()
  vi.setSystemTime(new Date(2026, 11, 4, 23, 59, 0))
  const { result } = renderHook(() => useToday())
  expect(result.current).toBe('2026-12-04')
  act(() => { vi.advanceTimersByTime(2 * 60 * 1000) })
  expect(result.current).toBe('2026-12-05')
})
