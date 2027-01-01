import { useCallback, useEffect, useState } from 'react'

export async function request(url, options) {
  let response
  try {
    response = await fetch(url, options)
  } catch {
    throw new Error('mllabd is not running')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = data?.detail
    const error = new Error(typeof detail === 'string' ? detail : `Request failed (${response.status})`)
    error.status = response.status
    throw error
  }
  return data
}

export function post(url, fields, files) {
  const form = new FormData()
  for (const [key, value] of Object.entries(fields)) form.append(key, value)
  for (const { name, file } of files) form.append('files', file, name)
  return request(url, { method: 'POST', body: form })
}

export function useApi(url) {
  const [state, setState] = useState({ url: null, data: null, error: null })
  const [turn, setTurn] = useState(0)
  useEffect(() => {
    if (url == null) return undefined
    let current = true
    request(url).then(
      (data) => current && setState({ url, data, error: null }),
      (error) => current && setState({ url, data: null, error: error.message }),
    )
    return () => { current = false }
  }, [url, turn])
  const reload = useCallback(() => setTurn((t) => t + 1), [])
  return state.url === url ? { ...state, reload } : { data: null, error: null, reload }
}
