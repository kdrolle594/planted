import { fruitTracker } from '../features/fruit-tracker/feature'
import type { TodayItem } from './today'

/** A part of Planted (fruit tracker, calendar, scanner…). Only built features are listed. */
export interface Feature {
  id: string
  name: string
  description: string
  href: string
  /** A React hook: returns this feature's reminders for today. */
  useTodayItems(today: string): TodayItem[]
}

export const features: Feature[] = [fruitTracker]
