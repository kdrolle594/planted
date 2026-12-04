import { strToU8, zipSync, type Zippable } from 'fflate'
import { daysBetween } from '../../lib/dates'
import type { FruitPhoto, TrackedFruit } from './types'

// The export is the training data for the fruit model: every photo plus the
// stage the user chose and, once picked, how many days it took.

export const CSV_HEADER = 'photo_file,fruit_id,fruit_name,crop_id,stage_id,taken_on,picked_on,days_to_pick,width,height'

const photoFile = (p: FruitPhoto) => `photos/${p.id}.jpg`

/** RFC 4180: quote a field holding a comma, quote or line break; double its quotes. */
function csvField(value: string | number | undefined): string {
  const s = value === undefined ? '' : String(value)
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

export function labelsCsv(fruits: TrackedFruit[], photos: FruitPhoto[]): string {
  const byId = new Map(fruits.map(f => [f.id, f]))
  const rows = photos
    .filter(p => byId.has(p.fruitId))
    .sort((a, b) => a.takenOn.localeCompare(b.takenOn) || photoFile(a).localeCompare(photoFile(b)))
    .map(p => {
      const f = byId.get(p.fruitId)!
      const days = f.pickedOn ? daysBetween(p.takenOn, f.pickedOn) : undefined
      return [photoFile(p), f.id, f.name, f.cropId, p.stageId, p.takenOn, f.pickedOn, days, p.width, p.height].map(csvField).join(',')
    })
  return [CSV_HEADER, ...rows].join('\r\n') + '\r\n'
}

export async function buildExportZip(fruits: TrackedFruit[], photos: FruitPhoto[]): Promise<Uint8Array> {
  const files: Zippable = { 'labels.csv': strToU8(labelsCsv(fruits, photos)) }
  const fruitIds = new Set(fruits.map(f => f.id))
  for (const p of photos) {
    if (!fruitIds.has(p.fruitId)) continue
    // level 0: JPEGs are already compressed
    files[photoFile(p)] = [new Uint8Array(await p.blob.arrayBuffer()), { level: 0 }]
  }
  return zipSync(files)
}

export function exportFileName(today: string): string {
  return `planted-tracked-fruit-${today}.zip`
}
