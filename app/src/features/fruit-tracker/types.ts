/** One fruit the user is following from photo to picking. */
export interface TrackedFruit {
  id: string
  cropId: string
  /** Optional short name, e.g. "by the fence, lowest". */
  name?: string
  /** ISO timestamp, for ordering. */
  createdAt: string
  /** Local date 'YYYY-MM-DD' when picked; absent while still growing. */
  pickedOn?: string
}

export interface FruitPhoto {
  id: string
  fruitId: string
  /** Local date 'YYYY-MM-DD'. */
  takenOn: string
  /** The stage the user chose for this photo. */
  stageId: string
  /** ISO time it was saved: orders same-day photos. Absent on photos saved before it existed. */
  addedAt?: string
  blob: Blob
  width: number
  height: number
}
