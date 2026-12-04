// All dates are local calendar days written 'YYYY-MM-DD'. Never UTC timestamps:
// a photo taken at 11:30 pm belongs to that evening's date, not tomorrow's.

const pad = (n: number) => String(n).padStart(2, '0')

function format(d: Date): string {
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`
}

/** Noon local time, so daylight-saving shifts can never move the date. */
export function parseLocal(date: string): Date {
  const [y, m, d] = date.split('-').map(Number)
  return new Date(y, m - 1, d, 12)
}

export function todayLocal(now: Date = new Date()): string {
  return format(now)
}

export function addDays(date: string, n: number): string {
  const d = parseLocal(date)
  d.setDate(d.getDate() + n)
  return format(d)
}

/** to − from, in whole days. */
export function daysBetween(from: string, to: string): number {
  return Math.round((parseLocal(to).getTime() - parseLocal(from).getTime()) / 86_400_000)
}
