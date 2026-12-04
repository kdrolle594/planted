import { useEffect, useState } from 'react'
import Home from './Home'
import { href, parseRoute, type Route } from './routes'
import { todayLocal } from '../lib/dates'
import FruitsHome from '../features/fruit-tracker/screens/FruitsHome'
import NewFruit from '../features/fruit-tracker/screens/NewFruit'
import FruitDetail from '../features/fruit-tracker/screens/FruitDetail'
import EditFruit from '../features/fruit-tracker/screens/EditFruit'

function useRoute(): Route {
  const [route, setRoute] = useState(() => parseRoute(window.location.hash))
  useEffect(() => {
    const onChange = () => {
      setRoute(parseRoute(window.location.hash))
      window.scrollTo?.(0, 0)
    }
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return route
}

/** Where the back arrow goes: always one level up, even when opened from a link. */
function parent(route: Route): Route {
  switch (route.name) {
    case 'fruit-edit': return { name: 'fruit', id: route.id }
    case 'fruit':
    case 'fruit-new': return { name: 'fruits' }
    default: return { name: 'home' }
  }
}

const TITLES: Record<Route['name'], string> = {
  'home': 'Planted',
  'fruits': 'Fruit tracker',
  'fruit-new': 'Track a fruit',
  'fruit': 'Fruit tracker',
  'fruit-edit': 'Edit fruit',
}

function Screen({ route, today }: { route: Route; today: string }) {
  switch (route.name) {
    case 'home': return <Home today={today} />
    case 'fruits': return <FruitsHome today={today} />
    case 'fruit-new': return <NewFruit today={today} />
    case 'fruit': return <FruitDetail id={route.id} today={today} />
    case 'fruit-edit': return <EditFruit id={route.id} />
  }
}

export default function App() {
  const route = useRoute()
  const today = todayLocal()
  return (
    <>
      <header className="app-header">
        {route.name !== 'home' && (
          <button className="back" aria-label="Back" onClick={() => { window.location.hash = href(parent(route)) }}>‹</button>
        )}
        <h1>{TITLES[route.name]}</h1>
      </header>
      <main>
        {/* key: a fresh screen (and fresh form state) for every route */}
        <Screen key={href(route)} route={route} today={today} />
      </main>
    </>
  )
}
