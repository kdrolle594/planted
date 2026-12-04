import { useEffect, useState } from 'react'
import { addDays, parseLocal, todayLocal } from '../lib/dates'

/**
 * Today's local date, kept current. An installed app is often left open and
 * resumed the next morning, so re-check when it comes back on screen and at midnight.
 */
export function useToday(): string {
  const [today, setToday] = useState(todayLocal)
  useEffect(() => {
    const refresh = () => setToday(todayLocal())
    const midnight = parseLocal(addDays(today, 1))
    midnight.setHours(0, 0, 5, 0)
    const timer = setTimeout(refresh, Math.max(1000, midnight.getTime() - Date.now()))
    document.addEventListener('visibilitychange', refresh)
    window.addEventListener('focus', refresh)
    return () => {
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', refresh)
      window.removeEventListener('focus', refresh)
    }
  }, [today])
  return today
}
