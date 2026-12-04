import { expect, it } from 'vitest'
import { mergeTodayItems } from '../../src/shell/today'

it('merges feature lists, lowest priority first, stable within a priority', () => {
  const merged = mergeTodayItems([
    [{ id: 'a', text: 'A', href: '#/', priority: 2 }, { id: 'c', text: 'C', href: '#/', priority: 1 }],
    [{ id: 'b', text: 'B', href: '#/', priority: 1 }],
  ])
  expect(merged.map(i => i.id)).toEqual(['c', 'b', 'a'])
})
