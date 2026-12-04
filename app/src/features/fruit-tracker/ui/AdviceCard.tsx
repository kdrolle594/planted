import type { FruitStage } from '../../../content/types'
import { adviceLines, type Advice } from '../advice'

export default function AdviceCard(props: { cropName: string; stage: FruitStage; advice: Advice; today: string; learnedFrom?: number }) {
  const { title, detail } = adviceLines(props.cropName, props.stage, props.advice, props.today)
  return (
    <div className={`advice advice-${props.advice.kind}`}>
      <p className="advice-title">{title}</p>
      <p className="advice-detail">{detail}</p>
      <p className="advice-source">
        Stage chosen by you{props.learnedFrom !== undefined && ` · from your trees (${props.learnedFrom} picks)`}
      </p>
    </div>
  )
}
