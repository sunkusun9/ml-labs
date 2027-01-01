import { useRef, useState } from 'react'
import { Group, Loader, NativeSelect, Text } from '@mantine/core'
import { useApi } from './api.js'
import { Problem } from './common.jsx'
import { COLUMN_STEPS, ROW_STEPS, stepsFor } from './format.js'

const START = { rows: ROW_STEPS[0], columns: COLUMN_STEPS[0] }

function Steps({ label, total, steps, value, onChange }) {
  const choices = stepsFor(total, steps)
  if (choices.length < 2) return null
  return (
    <Group gap={6}>
      <NativeSelect
        size="xs" aria-label={`${label} to show`} value={value} data={choices.map(String)}
        onChange={(e) => onChange(Number(e.currentTarget.value))}
      />
      <Text size="sm" c="dimmed">{label}</Text>
    </Group>
  )
}

export function Sized({ url, first, rows, columns, cut, children }) {
  const [size, setSize] = useState(START)
  const changed = size.rows !== START.rows || size.columns !== START.columns
  const asked = useApi(changed ? `${url}${url.includes('?') ? '&' : '?'}rows=${size.rows}&columns=${size.columns}` : null)
  const shown = useRef(first)
  if (!changed) shown.current = first
  else if (asked.data) shown.current = asked.data
  const more = rows > START.rows || columns > START.columns
  return (
    <>
      <Group gap="md" my="xs">
        {!cut && <Text size="sm" c="dimmed">{rows} rows, {columns} columns</Text>}
        {more && <Text size="sm" c="dimmed">Show the first</Text>}
        <Steps label="rows" total={rows} steps={ROW_STEPS} value={size.rows} onChange={(n) => setSize({ ...size, rows: n })} />
        <Steps label="columns" total={columns} steps={COLUMN_STEPS} value={size.columns} onChange={(n) => setSize({ ...size, columns: n })} />
        {changed && !asked.data && !asked.error && <Loader size="xs" />}
      </Group>
      {asked.error && <Problem>{asked.error}</Problem>}
      {children(shown.current)}
    </>
  )
}
