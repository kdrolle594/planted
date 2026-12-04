import { describe, expect, it } from 'vitest'
import { href, parseRoute } from '../../src/shell/routes'

describe('parseRoute', () => {
  it('maps hashes to routes', () => {
    expect(parseRoute('')).toEqual({ name: 'home' })
    expect(parseRoute('#/')).toEqual({ name: 'home' })
    expect(parseRoute('#/fruits')).toEqual({ name: 'fruits' })
    expect(parseRoute('#/fruits/new')).toEqual({ name: 'fruit-new' })
    expect(parseRoute('#/fruits/abc')).toEqual({ name: 'fruit', id: 'abc' })
    expect(parseRoute('#/fruits/abc/edit')).toEqual({ name: 'fruit-edit', id: 'abc' })
  })
  it('falls back to home for unknown hashes', () => {
    expect(parseRoute('#/nonsense')).toEqual({ name: 'home' })
  })
})

describe('href', () => {
  it('round-trips every route', () => {
    expect(href({ name: 'fruit', id: 'abc' })).toBe('#/fruits/abc')
    for (const r of [{ name: 'home' }, { name: 'fruits' }, { name: 'fruit-new' }, { name: 'fruit', id: 'x1' }, { name: 'fruit-edit', id: 'x1' }] as const) {
      expect(parseRoute(href(r))).toEqual(r)
    }
  })
})
