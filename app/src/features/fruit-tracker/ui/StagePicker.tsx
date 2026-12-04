import type { Crop } from '../../../content/types'

export default function StagePicker({ crop, value, onChange }: { crop: Crop; value?: string; onChange(stageId: string): void }) {
  return (
    <div className="stages">
      {crop.fruitStages.map(s => (
        <button key={s.id} type="button" className="stage" aria-pressed={value === s.id} onClick={() => onChange(s.id)}>
          <span className="stage-name">{s.name}{s.readyToPick && <span className="tag">ready to pick</span>}</span>
          <span className="stage-looks">{s.looksLike}</span>
        </button>
      ))}
    </div>
  )
}
