import { useEffect, useMemo, useRef, useState } from 'react'
import { Group, MultiSelect, NumberInput, Select, Stack, Text, useComputedColorScheme } from '@mantine/core'
import { BarChart, CustomChart, HeatmapChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, LegendScrollComponent, TooltipComponent, VisualMapComponent } from 'echarts/components'
import { init, use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { useApi } from './api.js'
import { useChartSettings } from './ChartSettings.jsx'
import { Loaded } from './common.jsx'
import { drawVisual, listed, tableOf, VISUALS } from './visuals.js'

use([BarChart, CustomChart, HeatmapChart, LineChart, ScatterChart, GridComponent, LegendComponent,
  LegendScrollComponent, TooltipComponent, VisualMapComponent, CanvasRenderer])

function Canvas({ option, height, label }) {
  const place = useRef(null)
  const chart = useRef(null)
  useEffect(() => {
    chart.current = init(place.current)
    const resized = new ResizeObserver(() => chart.current.resize())
    resized.observe(place.current)
    return () => {
      resized.disconnect()
      chart.current.dispose()
    }
  }, [])
  useEffect(() => {
    chart.current.resize({ height })
    chart.current.setOption(option, { notMerge: true })
  }, [option, height])
  return <div ref={place} role="img" aria-label={label} style={{ height }} />
}

function Setting({ name, of, table, value, onChange }) {
  const columns = of.numbers ? table.columns.filter(table.isNumber) : table.columns
  if (of.type === 'number') {
    return <NumberInput label={name} size="xs" w={90} min={of.min} max={of.max} value={value ?? ''} onChange={(v) => onChange(v === '' ? null : v)} />
  }
  if (of.type === 'columns') {
    return (
      <MultiSelect
        label={name} size="xs" miw={150} maw={420} searchable data={columns} value={listed(value)}
        styles={{ input: { maxHeight: 92, overflowY: 'auto' } }}
        maxValues={of.max} onChange={(v) => onChange(v.length > 1 ? v : v[0] ?? null)}
      />
    )
  }
  return <Select label={name} size="xs" w={170} searchable clearable data={columns} value={value ?? null} onChange={onChange} />
}

function Drawn({ table, kind, settings, name }) {
  const scheme = useComputedColorScheme('light')
  const drawn = useMemo(() => {
    try {
      return drawVisual(kind, table, settings, scheme)
    } catch (e) {
      return { problem: e.message }
    }
  }, [table, kind, settings, scheme])
  if (drawn.problem) return <Text size="sm" c="dimmed">{drawn.problem}</Text>
  return (
    <>
      <Canvas option={drawn.option} height={drawn.height} label={`${VISUALS[kind].label} chart of ${name}`} />
      {drawn.notes.map((n) => <Text key={n} size="sm" c="dimmed">{n}</Text>)}
    </>
  )
}

function Chart({ data, view, name }) {
  const settings = useChartSettings()
  const table = useMemo(() => tableOf(data), [data])
  const given = useMemo(() => {
    const { kind, ...settings } = view ?? {}
    return VISUALS[kind] ? { kind, settings } : null
  }, [view])
  const startOf = (kind) => (given?.kind === kind ? given : { kind, settings: VISUALS[kind].start(table) })
  const [shown, setShown] = useState(() => given ?? startOf('bar'))
  return (
    <Stack gap="sm">
      {settings && (
        <Group gap="sm" align="flex-start">
          <Select
            label="Chart" size="xs" w={120} allowDeselect={false} value={shown.kind}
            data={Object.entries(VISUALS).map(([value, v]) => ({ value, label: v.label }))}
            onChange={(kind) => setShown(startOf(kind))}
          />
          {Object.entries(VISUALS[shown.kind].settings).map(([key, of]) => (
            <Setting
              key={key} name={key} of={of} table={table} value={shown.settings[key]}
              onChange={(value) => setShown({ ...shown, settings: { ...shown.settings, [key]: value } })}
            />
          ))}
        </Group>
      )}
      <Drawn table={table} kind={shown.kind} settings={shown.settings} name={name} />
      {data.shown_rows < data.rows && (
        <Text size="sm" c="dimmed">Drawn from a random sample of {data.shown_rows} of {data.rows} rows</Text>
      )}
      {data.shown_columns < data.all_columns && (
        <Text size="sm" c="dimmed">Only the first {data.shown_columns} of {data.all_columns} columns can be drawn</Text>
      )}
    </Stack>
  )
}

export default function ChartOf({ url, view, name }) {
  const data = useApi(url)
  return <Loaded from={data}>{(d) => <Chart data={d} view={view} name={name} />}</Loaded>
}
