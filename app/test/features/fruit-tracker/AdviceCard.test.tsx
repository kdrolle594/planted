import { render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'
import AdviceCard from '../../../src/features/fruit-tracker/ui/AdviceCard'
import type { FruitStage } from '../../../src/content/types'
import type { Advice } from '../../../src/features/fruit-tracker/advice'

const growing: FruitStage = { id: 'g', name: 'Full-size green', looksLike: '', readyToPick: false, daysToPick: [7, 21] }
const advice: Advice = { kind: 'come-back', date: '2026-12-08', daysFromToday: 4, range: [2, 9] }

it('shows the title, the days with their range, and who chose the stage', () => {
  render(<AdviceCard cropName="Papaya" stage={growing} advice={advice} today="2026-12-04" />)
  expect(screen.getByText('Papaya — Full-size green')).toBeInTheDocument()
  expect(screen.getByText('~4 days to pick (2–9) → come back Tue')).toBeInTheDocument()
  expect(screen.getByText(/Stage chosen by you/)).toBeInTheDocument()
  expect(screen.queryByText(/from your trees/)).toBeNull()
})

it('says when the range comes from the user\'s own picks', () => {
  render(<AdviceCard cropName="Papaya" stage={growing} advice={advice} today="2026-12-04" learnedFrom={5} />)
  expect(screen.getByText(/from your trees \(5 picks\)/)).toBeInTheDocument()
})
