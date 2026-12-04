/** One reminder on the Planted home screen. Any feature can supply these. */
export interface TodayItem {
  id: string
  text: string
  href: string
  /** Lower shows first. */
  priority: number
}

export function mergeTodayItems(lists: TodayItem[][]): TodayItem[] {
  // Array.prototype.sort is stable, so items keep their feature's order within a priority.
  return lists.flat().sort((a, b) => a.priority - b.priority)
}
