import type { Crop, FruitStage } from './types'

const GROUPS = ['tree', 'garden']
const SOURCES = ['estimate', 'booklet', 'user-verified']
const DOSAGE = /\b\d+(\.\d+)?\s?(ml|g|oz|tbsp|tsp)\b/i

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const isText = (v: unknown): v is string => typeof v === 'string' && v.trim().length > 0
const isDays = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0

/** Check one crop file. Returns a list of plain problems; [] means valid. */
export function validateCrop(data: unknown, fileName: string): string[] {
  const where = fileName
  if (!isObj(data)) return [`${where}: not a JSON object`]
  const errors: string[] = []
  const err = (m: string) => errors.push(`${where}: ${m}`)

  if (!isText(data.id)) err('missing id')
  else if (`${data.id}.json` !== fileName) err(`id "${data.id}" doesn't match the file name`)
  if (!isText(data.name)) err('missing name')
  if (!GROUPS.includes(data.group as string)) err(`group must be one of ${GROUPS.join(', ')}`)
  if (!SOURCES.includes(data.source as string)) err(`source must be one of ${SOURCES.join(', ')}`)

  const stages = data.fruitStages
  if (!Array.isArray(stages) || stages.length === 0) {
    err('fruitStages must be a non-empty list')
    return errors
  }
  const seen = new Set<string>()
  let hasEnd = false
  stages.forEach((s, i) => {
    const at = `stage ${i + 1}`
    if (!isObj(s)) return err(`${at} is not an object`)
    if (!isText(s.id)) err(`${at}: missing id`)
    else if (seen.has(s.id)) err(`${at}: duplicate id "${s.id}"`)
    else seen.add(s.id)
    if (!isText(s.name)) err(`${at}: missing name`)
    if (!isText(s.looksLike)) err(`${at}: missing looksLike`)
    if (typeof s.readyToPick !== 'boolean') err(`${at}: readyToPick must be true or false`)
    const d = s.daysToPick
    if (!Array.isArray(d) || d.length !== 2 || !isDays(d[0]) || !isDays(d[1])) err(`${at}: daysToPick must be [min, max] whole days ≥ 0`)
    else if (d[0] > d[1]) err(`${at}: daysToPick min is above max`)
    else if (s.readyToPick === true && (d[0] !== 0 || d[1] !== 0)) err(`${at}: a ready-to-pick stage needs daysToPick [0, 0]`)
    if (s.checkInstead !== undefined) {
      if (!isObj(s.checkInstead) || !isText(s.checkInstead.short) || !isText(s.checkInstead.text)) err(`${at}: checkInstead needs short and text`)
    }
    if (s.readyToPick === true || s.checkInstead !== undefined) hasEnd = true
    const texts = [s.name, s.looksLike, isObj(s.checkInstead) ? s.checkInstead.text : ''].filter(isText)
    if (texts.some(t => DOSAGE.test(t))) err(`${at}: contains a dosage; product amounts are not allowed`)
  })
  if (!hasEnd) err('needs a ready-to-pick stage or a checkInstead stage')
  return errors
}

function load(): Crop[] {
  const files = import.meta.glob('../../../content/crops/*.json', { eager: true, import: 'default' })
  const errors: string[] = []
  const list: Crop[] = []
  for (const [path, data] of Object.entries(files)) {
    const problems = validateCrop(data, path.split('/').pop()!)
    if (problems.length) errors.push(...problems)
    else list.push(data as Crop)
  }
  if (errors.length) throw new Error(`Invalid crop content:\n${errors.join('\n')}`)
  return list.sort((a, b) => a.name.localeCompare(b.name))
}

export const crops: Crop[] = load()
const byId = new Map(crops.map(c => [c.id, c]))

export function getCrop(id: string): Crop | undefined {
  return byId.get(id)
}

export function getStage(cropId: string, stageId: string): FruitStage | undefined {
  return byId.get(cropId)?.fruitStages.find(s => s.id === stageId)
}
