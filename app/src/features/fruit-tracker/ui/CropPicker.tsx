import { useState } from 'react'
import { crops, getCrop } from '../../../content/catalog'
import type { CropGroup } from '../../../content/types'

const GROUPS: Array<[CropGroup, string]> = [['tree', 'Fruit trees'], ['garden', 'Garden']]

/** Search + list of every crop. Once one is chosen the list folds away (it's long on a phone). */
export default function CropPicker({ value, onChange }: { value?: string; onChange(cropId: string): void }) {
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(!value)
  const chosen = value ? getCrop(value) : undefined
  if (chosen && !open) {
    return (
      <div className="chosen">
        <strong>{chosen.name}</strong>
        <button type="button" aria-label="Change fruit" onClick={() => setOpen(true)}>Change</button>
      </div>
    )
  }
  const q = query.trim().toLowerCase()
  const shown = crops.filter(c => !q || c.name.toLowerCase().includes(q))
  return (
    <div className="picker">
      <input type="search" placeholder="Search fruit…" aria-label="Search fruit" value={query} onChange={e => setQuery(e.target.value)} />
      {GROUPS.map(([group, label]) => {
        const list = shown.filter(c => c.group === group)
        if (!list.length) return null
        return (
          <div key={group}>
            <h3 className="picker-group">{label}</h3>
            <div className="chips">
              {list.map(c => (
                <button key={c.id} type="button" className="chip" aria-pressed={value === c.id} onClick={() => { onChange(c.id); setOpen(false); setQuery('') }}>
                  {c.name}
                </button>
              ))}
            </div>
          </div>
        )
      })}
      {!shown.length && <p className="muted">No fruit matches “{query}”.</p>}
    </div>
  )
}
