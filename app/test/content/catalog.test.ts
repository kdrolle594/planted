import { describe, expect, it } from 'vitest'
import { crops, getCrop, getStage, validateCrop } from '../../src/content/catalog'

const files = import.meta.glob('../../../content/crops/*.json', { eager: true, import: 'default' })

function fileNameOf(path: string): string {
  return path.split('/').pop()!
}

const good = () => ({
  id: 'demo',
  name: 'Demo',
  group: 'tree',
  source: 'estimate',
  fruitStages: [
    { id: 'young', name: 'Young', looksLike: 'Small.', readyToPick: false, daysToPick: [10, 20] },
    { id: 'ready', name: 'Ready', looksLike: 'Big.', readyToPick: true, daysToPick: [0, 0] },
  ],
})

describe('validateCrop', () => {
  it('accepts every real crop file', () => {
    expect(Object.keys(files).length).toBeGreaterThan(0)
    for (const [path, data] of Object.entries(files)) {
      expect(validateCrop(data, fileNameOf(path)), path).toEqual([])
    }
  })

  it('accepts a well-formed crop', () => {
    expect(validateCrop(good(), 'demo.json')).toEqual([])
  })

  const bad: Array<[string, (c: ReturnType<typeof good>) => unknown]> = [
    ['id differs from file name', c => ({ ...c, id: 'other' })],
    ['no stages', c => ({ ...c, fruitStages: [] })],
    ['duplicate stage ids', c => ({ ...c, fruitStages: [c.fruitStages[0], { ...c.fruitStages[1], id: 'young' }] })],
    ['min > max', c => ({ ...c, fruitStages: [{ ...c.fruitStages[0], daysToPick: [20, 10] }, c.fruitStages[1]] })],
    ['negative days', c => ({ ...c, fruitStages: [{ ...c.fruitStages[0], daysToPick: [-1, 10] }, c.fruitStages[1]] })],
    ['ready stage with non-zero range', c => ({ ...c, fruitStages: [c.fruitStages[0], { ...c.fruitStages[1], daysToPick: [0, 3] }] })],
    ['no ready stage and no checkInstead', c => ({ ...c, fruitStages: [c.fruitStages[0]] })],
    ['unknown source', c => ({ ...c, source: 'internet' })],
    ['unknown group', c => ({ ...c, group: 'shrub' })],
    ['dosage text', c => ({ ...c, fruitStages: [{ ...c.fruitStages[0], looksLike: 'Spray 5 ml per gallon.' }, c.fruitStages[1]] })],
    ['missing name', c => ({ ...c, name: '' })],
    ['not an object', () => 'papaya'],
  ]
  for (const [label, make] of bad) {
    it(`rejects: ${label}`, () => {
      expect(validateCrop(make(good()), 'demo.json').length).toBeGreaterThan(0)
    })
  }
})

describe('catalog lookups', () => {
  it('finds crops and stages', () => {
    expect(getStage('papaya', 'mature_green')?.readyToPick).toBe(true)
    expect(getStage('papaya', 'nope')).toBeUndefined()
    expect(getStage('nope', 'young')).toBeUndefined()
    expect(getCrop('sapodilla')?.fruitStages[1].checkInstead?.short).toBe('do the scratch test')
  })

  it('lists crops sorted by name', () => {
    const names = crops.map(c => c.name)
    expect(names).toEqual([...names].sort((a, b) => a.localeCompare(b)))
  })
})
