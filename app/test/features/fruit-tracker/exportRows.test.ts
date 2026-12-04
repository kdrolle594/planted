import { describe, expect, it } from 'vitest'
import { unzipSync, strFromU8 } from 'fflate'
import { CSV_HEADER, buildExportZip, exportFileName, labelsCsv } from '../../../src/features/fruit-tracker/exportRows'
import type { FruitPhoto, TrackedFruit } from '../../../src/features/fruit-tracker/types'

const bytes = (...b: number[]) => new Blob([new Uint8Array(b)], { type: 'image/jpeg' })
const fruits: TrackedFruit[] = [
  { id: 'f1', cropId: 'papaya', name: 'by the "big" fence, left', createdAt: '', pickedOn: '2026-12-15' },
  { id: 'f2', cropId: 'mango', createdAt: '' },
]
const photos: FruitPhoto[] = [
  { id: 'p2', fruitId: 'f1', takenOn: '2026-12-10', stageId: 'mature_green', blob: bytes(4, 5), width: 640, height: 480 },
  { id: 'p1', fruitId: 'f1', takenOn: '2026-12-01', stageId: 'full_size_green', blob: bytes(1, 2, 3), width: 1024, height: 768 },
  { id: 'p3', fruitId: 'f2', takenOn: '2026-12-10', stageId: 'gone_stage', blob: bytes(9), width: 10, height: 20 },
]

describe('labelsCsv', () => {
  it('one row per photo, sorted by date then file', () => {
    expect(labelsCsv(fruits, photos).split('\r\n')).toEqual([
      CSV_HEADER,
      'photos/p1.jpg,f1,"by the ""big"" fence, left",papaya,full_size_green,2026-12-01,2026-12-15,14,1024,768',
      'photos/p2.jpg,f1,"by the ""big"" fence, left",papaya,mature_green,2026-12-10,2026-12-15,5,640,480',
      'photos/p3.jpg,f2,,mango,gone_stage,2026-12-10,,,10,20',
      '',
    ])
  })
  it('has the agreed header', () => {
    expect(CSV_HEADER).toBe('photo_file,fruit_id,fruit_name,crop_id,stage_id,taken_on,picked_on,days_to_pick,width,height')
  })
})

describe('buildExportZip', () => {
  it('holds labels.csv and every photo', async () => {
    const files = unzipSync(await buildExportZip(fruits, photos))
    expect(Object.keys(files).sort()).toEqual(['labels.csv', 'photos/p1.jpg', 'photos/p2.jpg', 'photos/p3.jpg'])
    expect(strFromU8(files['labels.csv'])).toBe(labelsCsv(fruits, photos))
    expect([...files['photos/p1.jpg']]).toEqual([1, 2, 3])
    expect([...files['photos/p3.jpg']]).toEqual([9])
  })
})

it('names the file by date', () => {
  expect(exportFileName('2026-12-04')).toBe('planted-tracked-fruit-2026-12-04.zip')
})
