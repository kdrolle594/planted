/** [min, max] whole days. */
export type Range = [min: number, max: number]

export interface FruitStage {
  /** snake_case, e.g. "mature_green" */
  id: string
  name: string
  /** One plain sentence: what you'd see in a photo. */
  looksLike: string
  readyToPick: boolean
  /** Days from this stage until ready to pick. [0, 0] when readyToPick. */
  daysToPick: Range
  /** Shown instead of a day count when a photo can't tell (e.g. sapodilla). */
  checkInstead?: { short: string; text: string }
}

export type CropGroup = 'tree' | 'garden'
export type CropSource = 'estimate' | 'booklet' | 'user-verified'

export interface Crop {
  /** kebab-case, matches the file name in content/crops/ */
  id: string
  name: string
  group: CropGroup
  source: CropSource
  /** In growth order. */
  fruitStages: FruitStage[]
}
