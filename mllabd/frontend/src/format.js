export const ROW_STEPS = [30, 100, 300, 1000]
export const COLUMN_STEPS = [30, 100, 300]

export const stepsFor = (total, steps) => steps.filter((_, i) => i === 0 || steps[i - 1] < total)

export const PAGE_ROWS = 30

export function pageOf(rows, asked) {
  const pages = Math.max(1, Math.ceil(rows.length / PAGE_ROWS))
  const page = Math.min(Math.max(1, asked), pages)
  const start = (page - 1) * PAGE_ROWS
  return { page, pages, start, rows: rows.slice(start, start + PAGE_ROWS) }
}

export function localTime(at) {
  return new Date(at).toLocaleString('sv-SE', { dateStyle: 'short', timeStyle: 'short' })
}

export function size(bytes) {
  const units = ['B', 'KB', 'MB', 'GB']
  let i = 0
  while (bytes >= 1000 && i < units.length - 1) {
    bytes /= 1000
    i += 1
  }
  return `${i && bytes < 10 ? bytes.toFixed(1) : Math.round(bytes)} ${units[i]}`
}

export const seconds = (elapsed) => (
  elapsed == null ? '' : `${elapsed < 10 ? elapsed.toFixed(2) : Math.round(elapsed)} s`)

export function took({ started_at: start, finished_at: end }, now = new Date()) {
  const s = Math.max(0, Math.round(((end ? new Date(end) : now) - new Date(start)) / 1000))
  const parts = [[Math.floor(s / 3600), 'h'], [Math.floor(s / 60) % 60, 'm'], [s % 60, 's']]
  const first = parts.findIndex(([n]) => n > 0)
  return parts.slice(first < 0 ? 2 : first).map(([n, unit]) => `${n}${unit}`).join(' ')
}

export const readableLog = (log) => log
  .replace(/\u001b\[[0-9;?]*[A-Za-z]/g, '')
  .replace(/[^\n]*\r(?!\n)/g, '')

export const builtOf = (run) => run.folds.filter((f) => f.status === 'built').length

export const meansOf = (run) => run.metrics.map((m) => {
  const values = run.folds.map((f) => f.scores[m])
  if (values.length < run.total || values.some((v) => v == null)) return null
  return values.reduce((a, b) => a + b, 0) / values.length
})
