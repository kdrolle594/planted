import type { Feature } from '../../shell/features'
import { useFruitData } from './data'
import { fruitTodayItems } from './today'

export const fruitTracker: Feature = {
  id: 'fruit-tracker',
  name: 'Fruit tracker',
  description: 'Photograph fruit, see days to pick',
  href: '#/fruits',
  useTodayItems(today) {
    const data = useFruitData()
    return data ? fruitTodayItems(data.fruits, data.photos, today) : []
  },
}
