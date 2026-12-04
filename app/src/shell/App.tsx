import { useEffect, useState } from 'react'
import Home from './Home'
import { parseRoute, type Route } from './routes'

function localToday(): string {
  const d = new Date()
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

function useRoute(): Route {
  const [route, setRoute] = useState(() => parseRoute(window.location.hash))
  useEffect(() => {
    const onChange = () => {
      setRoute(parseRoute(window.location.hash))
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return route
}

export default function App() {
  const route = useRoute()
  const today = localToday()
  return (
    <>
      <header className="app-header">
        {route.name === 'home' ? (
          <h1>Planted</h1>
        ) : (
          <>
            <button className="back" onClick={() => history.back()} aria-label="Back">‹</button>
            <h1>Planted</h1>
          </>
        )}
      </header>
      <main>
        {route.name === 'home' ? <Home today={today} /> : <p>Coming soon.</p>}
      </main>
    </>
  )
}
