import { describe, expect, it } from 'vitest'
import { crops, getCrop } from '../../src/content/catalog'

const TREES = ['pomegranate', 'guava', 'mulberry', 'papaya', 'sapodilla', 'avocado', 'banana', 'plantain', 'carambola', 'coconut', 'gooseberry', 'guinep', 'hog-plum', 'jujube', 'key-lime', 'mammee', 'mango', 'noni', 'passion-fruit', 'pigeon-plum', 'pineapple', 'scarlet-plum', 'sea-grape', 'sour-orange', 'soursop', 'star-apple', 'sugar-apple', 'tamarind', 'orange', 'grapefruit', 'lemon', 'dragon-fruit', 'surinam-cherry', 'barbados-cherry', 'jackfruit', 'lychee', 'ackee', 'fig', 'cocoplum', 'custard-apple', 'atemoya']
const GARDEN = ['tomato', 'cucumber', 'pumpkin', 'cantaloupe', 'watermelon', 'hot-pepper', 'sweet-pepper', 'okra', 'eggplant', 'summer-squash', 'winter-squash', 'honeydew', 'snap-bean', 'pole-bean', 'pigeon-pea', 'sweet-corn', 'christophene']

describe('crop coverage', () => {
  it('has exactly the agreed crops', () => {
    expect(crops.map(c => c.id).sort()).toEqual([...TREES, ...GARDEN].sort())
    expect(TREES.length + GARDEN.length).toBe(58)
  })

  it('puts each crop in its group', () => {
    for (const id of TREES) expect(getCrop(id)?.group, id).toBe('tree')
    for (const id of GARDEN) expect(getCrop(id)?.group, id).toBe('garden')
  })

  it('uses the spec stage sets for the first five', () => {
    const ids = (id: string) => getCrop(id)!.fruitStages.map(s => s.id)
    expect(ids('guava')).toEqual(['young_green', 'full_size_green', 'turning'])
    expect(ids('pomegranate')).toEqual(['young', 'coloring', 'full_color'])
    expect(ids('mulberry')).toEqual(['green', 'red', 'dark'])
    for (const id of ['guava', 'pomegranate', 'mulberry']) expect(getCrop(id)!.fruitStages.at(-1)!.readyToPick, id).toBe(true)
  })

  it('every crop: 2–4 stages, ends ready or with a check, days never grow, starts as an estimate', () => {
    for (const c of crops) {
      expect(c.fruitStages.length, c.id).toBeGreaterThanOrEqual(2)
      expect(c.fruitStages.length, c.id).toBeLessThanOrEqual(4)
      const last = c.fruitStages.at(-1)!
      expect(last.readyToPick || last.checkInstead !== undefined, c.id).toBe(true)
      const maxes = c.fruitStages.map(s => s.daysToPick[1])
      for (let i = 1; i < maxes.length; i++) expect(maxes[i], `${c.id} stage ${i + 1}`).toBeLessThanOrEqual(maxes[i - 1])
      expect(c.source, c.id).toBe('estimate')
    }
  })

  it('ackee: only pick pods that split open on the tree, never force them', () => {
    const stages = getCrop('ackee')!.fruitStages
    const ready = stages.find(s => s.readyToPick)!
    expect(ready.looksLike).toMatch(/split open/i)
    expect(ready.looksLike).toMatch(/on the tree/i)
    const all = stages.map(s => s.looksLike).join(' ')
    expect(all).toMatch(/(never|don't|do not)[^.]*(force|pry)/i)
  })
})
