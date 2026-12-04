export type Route =
  | { name: 'home' }
  | { name: 'fruits' }
  | { name: 'fruit-new' }
  | { name: 'fruit'; id: string }
  | { name: 'fruit-edit'; id: string }

/** Turn a location hash like "#/fruits/abc" into a route. Unknown hashes go home. */
export function parseRoute(hash: string): Route {
  const parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent)
  if (parts.length === 0) return { name: 'home' }
  if (parts[0] !== 'fruits') return { name: 'home' }
  if (parts.length === 1) return { name: 'fruits' }
  if (parts.length === 2) return parts[1] === 'new' ? { name: 'fruit-new' } : { name: 'fruit', id: parts[1] }
  if (parts.length === 3 && parts[2] === 'edit') return { name: 'fruit-edit', id: parts[1] }
  return { name: 'home' }
}

export function href(route: Route): string {
  switch (route.name) {
    case 'home': return '#/'
    case 'fruits': return '#/fruits'
    case 'fruit-new': return '#/fruits/new'
    case 'fruit': return `#/fruits/${encodeURIComponent(route.id)}`
    case 'fruit-edit': return `#/fruits/${encodeURIComponent(route.id)}/edit`
  }
}

export function go(route: Route): void {
  window.location.hash = href(route)
}
