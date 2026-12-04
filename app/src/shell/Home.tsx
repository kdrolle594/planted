import { features } from './features'
import { mergeTodayItems } from './today'

function TodayList({ today }: { today: string }) {
  // `features` never changes at runtime, so calling each feature's hook in a loop is safe.
  const items = mergeTodayItems(features.map(f => f.useTodayItems(today)))
  return (
    <section aria-labelledby="today-heading">
      <h2 id="today-heading">Today</h2>
      {items.length === 0 ? (
        <p className="muted">Nothing to check today.</p>
      ) : (
        <ul className="today-list">
          {items.map(item => (
            <li key={item.id}>
              <a className="today-item" href={item.href}>{item.text}</a>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

export default function Home({ today }: { today: string }) {
  return (
    <>
      <TodayList today={today} />
      <section aria-label="Features" className="tiles">
        {features.map(f => (
          <a key={f.id} className="tile" href={f.href}>
            <span className="tile-name">{f.name}</span>
            <span className="tile-desc">{f.description}</span>
          </a>
        ))}
      </section>
    </>
  )
}
