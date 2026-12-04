import { useId, useState } from 'react'
import { shrinkPhoto } from '../photo'
import type { PhotoInput } from '../store'
import { usePhotoUrl } from '../data'

/** Opens the camera on a phone (gallery as a fallback) and shrinks the photo. */
export default function PhotoField({ value, onChange }: { value?: PhotoInput; onChange(p: PhotoInput): void }) {
  const id = useId()
  const [error, setError] = useState<string>()
  const url = usePhotoUrl(value?.blob)
  return (
    <div>
      <label htmlFor={id} className="button primary wide photo-button">
        {value ? 'Retake photo' : 'Take or choose a photo'}
      </label>
      <input
        id={id} type="file" accept="image/*" capture="environment" className="visually-hidden"
        onChange={async e => {
          const file = e.target.files?.[0]
          if (!file) return
          try {
            setError(undefined)
            onChange(await shrinkPhoto(file))
          } catch {
            setError("Couldn't read that photo. Try another one.")
          }
        }}
      />
      {error && <p className="error">{error}</p>}
      {url && <img className="preview" src={url} alt="Your photo" />}
    </div>
  )
}
