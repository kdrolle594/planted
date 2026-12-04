import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, expect, it, vi } from 'vitest'
import App from '../../../src/shell/App'
import { db } from '../../../src/db'
import { todayLocal } from '../../../src/lib/dates'
import { createTrackedFruit } from '../../../src/features/fruit-tracker/store'

vi.mock('../../../src/features/fruit-tracker/photo', async importOriginal => ({
  ...(await importOriginal<typeof import('../../../src/features/fruit-tracker/photo')>()),
  shrinkPhoto: async () => ({ blob: new Blob([new Uint8Array([1])], { type: 'image/jpeg' }), width: 1, height: 1 }),
}))

const tinyPhoto = () => ({ blob: new Blob([new Uint8Array([1])], { type: 'image/jpeg' }), width: 1, height: 1 })

beforeEach(async () => {
  await db.delete()
  await db.open()
  window.location.hash = ''
})

it('tracks a new fruit from the Planted home screen', async () => {
  const user = userEvent.setup()
  render(<App />)

  await user.click(await screen.findByRole('link', { name: /Fruit tracker/ }))
  await user.click(await screen.findByRole('link', { name: 'Track a fruit' }))

  await user.upload(await screen.findByLabelText('Take or choose a photo'), new File(['x'], 'leaf.jpg', { type: 'image/jpeg' }))
  await user.click(await screen.findByRole('button', { name: 'Papaya' }))
  // the long fruit list folds away once a fruit is chosen
  expect(screen.queryByRole('button', { name: 'Mango' })).toBeNull()
  await user.click(screen.getByRole('button', { name: 'Change fruit' }))
  await user.click(screen.getByRole('button', { name: 'Mango' }))
  await user.click(screen.getByRole('button', { name: 'Change fruit' }))
  await user.click(screen.getByRole('button', { name: 'Papaya' }))
  await user.click(await screen.findByRole('button', { name: /^Full-size green/ }))
  await user.type(screen.getByLabelText(/Short name/), 'by the fence')
  // The form's preview card has the same title, so wait for the fruit page itself first.
  expect(screen.getByText('Papaya — Full-size green')).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: 'Save' }))

  expect(await screen.findByRole('button', { name: 'Add photo' })).toBeInTheDocument()
  expect(screen.getByText('Papaya — Full-size green')).toBeInTheDocument()
  expect(await db.trackedFruits.count()).toBe(1)

  await user.click(screen.getByRole('button', { name: 'Back' }))
  const growing = await screen.findByRole('region', { name: 'Growing' })
  expect(await within(growing).findByText(/papaya \(by the fence\)/i)).toBeInTheDocument()
})

it("shows a ready fruit in Planted home's Today list", async () => {
  await createTrackedFruit({ cropId: 'papaya', stageId: 'mature_green', photo: tinyPhoto(), takenOn: todayLocal() })
  render(<App />)
  expect(await screen.findByText('Pick papaya — ready to pick')).toBeInTheDocument()
})

it('asks again when a saved stage is no longer listed', async () => {
  const id = await createTrackedFruit({ cropId: 'papaya', stageId: 'young_green', photo: tinyPhoto(), takenOn: todayLocal() })
  await db.fruitPhotos.where('fruitId').equals(id).modify({ stageId: 'gone' })
  window.location.hash = `#/fruits/${id}`
  render(<App />)
  expect(await screen.findByText('Stage no longer listed — choose again')).toBeInTheDocument()
})

it('marks a fruit picked', async () => {
  const user = userEvent.setup()
  const id = await createTrackedFruit({ cropId: 'papaya', stageId: 'young_green', photo: tinyPhoto(), takenOn: todayLocal() })
  window.location.hash = `#/fruits/${id}`
  render(<App />)
  await user.click(await screen.findByRole('button', { name: 'Mark picked' }))
  expect(await screen.findByText(/Picked on/)).toBeInTheDocument()
  expect((await db.trackedFruits.get(id))?.pickedOn).toBe(todayLocal())
})
