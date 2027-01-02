const MOST_GROUPS = 8
const MOST_BARS = 200
const MOST_LABELLED_CELLS = 300

const DOWN = 'path://M0,0 L10,0 L5,10 Z'
const CROSS = 'path://M0,3 L3,3 L3,0 L7,0 L7,3 L10,3 L10,7 L7,7 L7,10 L3,10 L3,7 L0,7 Z'
const STAR = 'path://M5,0 L6.5,3.5 L10,3.8 L7.3,6.2 L8.1,10 L5,7.9 L1.9,10 L2.7,6.2 L0,3.8 L3.5,3.5 Z'
const SIX = 'path://M2.5,0 L7.5,0 L10,5 L7.5,10 L2.5,10 L0,5 Z'
const SYMBOLS = ['circle', 'rect', 'triangle', 'diamond', DOWN, CROSS, STAR, SIX]

const COLORS = {
  light: {
    groups: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'],
    surface: '#ffffff', ink: '#191919', soft: '#666666', grid: '#e7e7e7', axis: '#c2c2c2',
    low: ['#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'], around: ['#ec4647', '#efefef', '#257de0'],
  },
  dark: {
    groups: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'],
    surface: '#242424', ink: '#efefef', soft: '#9c9c9c', grid: '#383838', axis: '#525252',
    low: ['#0e3d7e', '#2370cd', '#6aabf1', '#cce3fd'], around: ['#eb6263', '#383838', '#338ced'],
  },
}

const listOf = (setting) => (setting == null ? [] : Array.isArray(setting) ? setting : [setting])

export function tableOf(data) {
  const columns = new Map(data.columns.map((c) => [c.name, c]))
  const numbers = data.columns.filter((c) => c.number).map((c) => c.name)
  const names = data.columns.filter((c) => !c.number).map((c) => c.name)
  const index = data.columns[0]?.name
  const column = (name) => {
    if (!columns.has(name)) throw new Error(`No column ${name}`)
    return columns.get(name)
  }
  return {
    columns: data.columns.map((c) => c.name), names,
    measures: numbers.filter((n) => n !== index),
    label: names[0] ?? index, index,
    size: data.columns[0]?.values.length ?? 0,
    isNumber: (name) => column(name).number,
    values: (name) => column(name).values,
  }
}

export function short(value) {
  if (typeof value !== 'number') return String(value)
  if (Number.isInteger(value)) return value.toLocaleString('en-US')
  const size = Math.abs(value)
  return size >= 1000 ? value.toLocaleString('en-US', { maximumFractionDigits: 1 })
    : size < 0.0001 ? value.toExponential(2) : String(Number(value.toPrecision(5)))
}

function numbersOnly(table, columns, setting) {
  for (const c of columns) {
    if (!table.isNumber(c)) throw new Error(`${setting} needs numbers, and ${c} has text`)
  }
}

function required(settings, ...keys) {
  for (const key of keys) if (!listOf(settings[key]).length) throw new Error(`Choose a column for ${key}`)
}

function grouped(table, { at, measures, hue, error }) {
  const places = at && table.values(at)
  const hues = hue && table.values(hue)
  const bounds = listOf(error)
  numbersOnly(table, bounds, 'error')
  if (bounds.length > 2) throw new Error('error takes one column, or a low and a high one')
  if (bounds.length && measures.length > 1) throw new Error('error needs a single column of values')
  const groups = new Map()
  for (const measure of measures) {
    const values = table.values(measure)
    for (let i = 0; i < table.size; i += 1) {
      if (values[i] == null || (places && places[i] == null)) continue
      const name = [hues && String(hues[i]), measures.length > 1 && measure].filter((n) => n !== null && n !== false && n !== undefined)
        .join(' · ') || measure
      if (!groups.has(name)) groups.set(name, [])
      const value = values[i]
      let [low, high] = [null, null]
      if (bounds.length === 1) {
        const off = table.values(bounds[0])[i]
        if (off != null) [low, high] = [value - off, value + off]
      } else if (bounds.length === 2) [low, high] = bounds.map((b) => table.values(b)[i])
      groups.get(name).push({ at: places ? places[i] : i, value, low, high })
    }
  }
  if (!groups.size) throw new Error('There are no values to draw')
  const notes = []
  const all = [...groups].map(([name, points]) => ({ name, points }))
  if (all.length > MOST_GROUPS) notes.push(`The first ${MOST_GROUPS} of ${all.length} groups are shown`)
  return { groups: all.slice(0, MOST_GROUPS), notes }
}

function averaged({ groups, notes }) {
  let repeated = false
  const found = groups.map(({ name, points }) => {
    const places = new Map()
    for (const p of points) {
      if (!places.has(p.at)) places.set(p.at, [])
      places.get(p.at).push(p)
    }
    if (places.size === points.length) return { name, points }
    repeated = true
    return {
      name,
      points: [...places].map(([at, same]) => (same.length === 1 ? same[0] : {
        at, value: same.reduce((sum, p) => sum + p.value, 0) / same.length, low: null, high: null,
      })),
    }
  })
  return {
    groups: found,
    notes: repeated ? [...notes, 'Rows at the same place are averaged'] : notes,
  }
}

function axis(theme, name, rest) {
  return {
    name, nameLocation: 'middle', nameGap: 28, nameTextStyle: { color: theme.soft },
    axisLabel: { color: theme.soft, hideOverlap: true },
    axisLine: { lineStyle: { color: theme.axis } }, axisTick: { show: false },
    splitLine: { lineStyle: { color: theme.grid } },
    ...rest,
  }
}

const numberAxis = (theme, name, rest) => axis(theme, name, {
  type: 'value', scale: true, axisLabel: { color: theme.soft, hideOverlap: true, formatter: short }, ...rest,
})

const nameAxis = (theme, name, data, rest) => axis(theme, name, {
  type: 'category', data, splitLine: { show: false }, ...rest,
})

const sideNames = (theme, data) => nameAxis(theme, '', data, {
  inverse: true, axisLabel: { color: theme.soft, width: 240, overflow: 'truncate', interval: 0 },
})

function frame(theme, groups, rest) {
  return {
    animation: false,
    color: theme.groups,
    textStyle: { fontFamily: 'inherit' },
    grid: { left: 12, right: 24, top: groups.length > 1 ? 40 : 16, bottom: 36, outerBoundsMode: 'same', outerBoundsContain: 'axisLabel' },
    legend: groups.length > 1
      ? { type: 'scroll', top: 0, itemWidth: 12, itemHeight: 10, itemGap: 16, textStyle: { color: theme.soft }, pageTextStyle: { color: theme.soft } } : undefined,
    tooltip: {
      renderMode: 'richText', confine: true, trigger: 'item', valueFormatter: (v) => (v == null ? '' : short(v)),
      backgroundColor: theme.surface, borderColor: theme.axis, textStyle: { color: theme.ink },
    },
    ...rest,
  }
}

function errorBars(theme, groups, { sideways, place, barsOf, color }) {
  if (!groups.some((g) => g.points.some((p) => p.low != null && p.high != null))) return []
  return groups.map((g, i) => ({
    type: 'custom', name: g.name, silent: true, tooltip: { show: false }, z: 5,
    encode: sideways ? { x: [1, 2], y: 0 } : { x: 0, y: [1, 2] },
    data: g.points.filter((p) => p.low != null && p.high != null).map((p) => [place(p.at), p.low, p.high]),
    renderItem: (params, api) => {
      const offset = barsOf ? api.barLayout({ ...barsOf, count: groups.length })[i].offsetCenter : 0
      const [from, to] = [1, 2].map((d) => api.coord(
        sideways ? [api.value(d), api.value(0)] : [api.value(0), api.value(d)]))
      const along = sideways ? 1 : 0
      from[along] += offset
      to[along] += offset
      const cap = ([x, y]) => (sideways
        ? { x1: x, x2: x, y1: y - 4, y2: y + 4 } : { x1: x - 4, x2: x + 4, y1: y, y2: y })
      const style = { stroke: color(i), lineWidth: 1.5 }
      return {
        type: 'group',
        children: [{ x1: from[0], y1: from[1], x2: to[0], y2: to[1] }, cap(from), cap(to)]
          .map((shape) => ({ type: 'line', shape, style })),
      }
    },
  }))
}

function sides(table, { x, y }) {
  const [xs, ys] = [listOf(x), listOf(y)]
  if (xs.length > 1 && ys.length > 1) throw new Error('Only one of x and y can have several columns')
  const sideways = xs.length > 1 || (ys.length === 1 && xs.every(table.isNumber) && !table.isNumber(ys[0]))
  const [at, measures] = sideways ? [ys[0], xs] : [xs[0], ys]
  numbersOnly(table, measures, sideways ? 'x' : 'y')
  return { sideways, at, measures }
}

const orderOf = (groups) => [...new Set(groups.flatMap((g) => g.points.map((p) => p.at)))]

const nameOf = (measures) => (measures.length === 1 ? measures[0] : '')

function bar(table, settings, theme) {
  required(settings, 'x', 'y')
  const { sideways, at, measures } = sides(table, settings)
  const { groups, notes } = averaged(grouped(table, { at, measures, hue: settings.hue, error: settings.error }))
  const all = orderOf(groups)
  const places = all.slice(0, MOST_BARS)
  if (all.length > places.length) notes.push(`The first ${MOST_BARS} of ${all.length} bars are shown`)
  const kept = new Map(places.map((p, i) => [p, i]))
  const shown = groups.map((g) => ({ ...g, points: g.points.filter((p) => kept.has(p.at)) }))
  const barsOf = { barMaxWidth: 24, barGap: '8%', barCategoryGap: '28%' }
  const labels = places.map(String)
  const values = numberAxis(theme, nameOf(measures), { scale: false })
  return {
    notes,
    height: sideways ? 90 + places.length * Math.max(24, 14 * groups.length + 8) : 380,
    option: frame(theme, groups, {
      xAxis: sideways ? values : nameAxis(theme, at, labels),
      yAxis: sideways ? sideNames(theme, labels) : { ...values, nameGap: 12, nameLocation: 'end', nameTextStyle: { color: theme.soft, align: 'left' } },
      series: [
        ...shown.map((g) => {
          const data = Array(places.length).fill(null)
          for (const p of g.points) {
            const end = sideways ? [0, 4, 4, 0] : [4, 4, 0, 0]
            const back = sideways ? [4, 0, 0, 4] : [0, 0, 4, 4]
            data[kept.get(p.at)] = { value: p.value, itemStyle: { borderRadius: p.value < 0 ? back : end } }
          }
          return { type: 'bar', name: g.name, data, ...barsOf }
        }),
        ...errorBars(theme, shown, { sideways, place: (p) => kept.get(p), barsOf, color: () => theme.ink }),
      ],
    }),
  }
}

function topName(theme, name) {
  return { name, nameLocation: 'end', nameGap: 12, nameTextStyle: { color: theme.soft, align: 'left' } }
}

function line(table, settings, theme) {
  required(settings, 'x', 'y')
  if (listOf(settings.x).length > 1) throw new Error('A line takes a single column for x')
  const at = listOf(settings.x)[0]
  const measures = listOf(settings.y)
  numbersOnly(table, measures, 'y')
  const { groups, notes } = averaged(grouped(table, { at, measures, hue: settings.hue }))
  const number = table.isNumber(at)
  const places = number ? null : orderOf(groups)
  const marks = groups.every((g) => g.points.length <= 40)
  return {
    notes,
    height: 380,
    option: frame(theme, groups, {
      xAxis: number ? numberAxis(theme, at, { splitLine: { show: false } }) : nameAxis(theme, at, places.map(String)),
      yAxis: numberAxis(theme, nameOf(measures), topName(theme, nameOf(measures))),
      series: groups.map((g) => ({
        type: 'line', name: g.name, symbol: 'circle', symbolSize: 8, showSymbol: marks,
        lineStyle: { width: 2 },
        data: number ? g.points.map((p) => [p.at, p.value]).sort((a, b) => a[0] - b[0])
          : g.points.map((p) => [places.indexOf(p.at), p.value]).sort((a, b) => a[0] - b[0]),
      })),
      tooltip: { ...frame(theme, groups).tooltip, trigger: 'axis', axisPointer: { type: 'line', lineStyle: { color: theme.axis } } },
    }),
  }
}

function points(table, settings, theme) {
  required(settings, 'x', 'y')
  const { sideways, at, measures } = sides(table, settings)
  const { groups, notes } = grouped(table, { at, measures, hue: settings.hue, error: settings.error })
  const number = table.isNumber(at) && !sideways
  const places = number ? null : orderOf(groups)
  const index = places && new Map(places.map((p, i) => [p, i]))
  const place = (p) => (number ? p : index.get(p))
  const edge = { axisLine: { onZero: false, lineStyle: { color: theme.axis } } }
  const values = numberAxis(theme, nameOf(measures), edge)
  const many = groups.reduce((n, g) => n + g.points.length, 0) > 500
  return {
    notes,
    height: sideways ? 90 + places.length * 26 : 400,
    option: frame(theme, groups, {
      xAxis: sideways ? values : number ? numberAxis(theme, at, edge) : nameAxis(theme, at, places.map(String)),
      yAxis: sideways ? { ...sideNames(theme, places.map(String)), splitLine: { show: true, lineStyle: { color: theme.grid } } }
        : { ...values, ...topName(theme, nameOf(measures)) },
      series: [
        ...errorBars(theme, groups, { sideways, place, color: (i) => theme.groups[i] }),
        ...groups.map((g, i) => ({
          type: 'scatter', name: g.name, symbol: SYMBOLS[i], symbolSize: many ? 6 : 10, z: 6,
          itemStyle: { color: theme.groups[i], borderColor: theme.surface, borderWidth: many ? 0 : 1, opacity: many ? 0.5 : 1 },
          data: g.points.map((p) => (sideways ? [p.value, place(p.at)] : [place(p.at), p.value])),
        })),
      ],
    }),
  }
}

function sameOrder(xs, ys) {
  const [across, down] = [new Set(xs), new Set(ys)]
  const shared = [...across].filter((n) => down.has(n)).length
  if (shared < 2 || across.size - shared > 1 || down.size - shared > 1) return [[...across], [...down]]
  const changes = (values) => values.filter((v, i) => i && v !== values[i - 1]).length
  const order = [...new Set(changes(xs) < changes(ys) ? [...across, ...down] : [...down, ...across])]
  return [order.filter((n) => across.has(n)), order.filter((n) => down.has(n))]
}

function cells(table, { x, y, value }) {
  const [xs, ys] = [listOf(x), listOf(y)]
  if (ys.length !== 1) throw new Error('A heatmap takes a single column for y')
  const rows = table.values(ys[0])
  if (!value) {
    numbersOnly(table, xs, 'x')
    return { across: xs, down: rows.map(String), found: xs.flatMap((c, i) => table.values(c).map((v, j) => [i, j, v])) }
  }
  if (xs.length !== 1) throw new Error('With value, a heatmap takes a single column for x')
  numbersOnly(table, [value], 'value')
  const [across, down] = sameOrder(table.values(xs[0]), rows)
  const [column, row] = [across, down].map((names) => new Map(names.map((n, i) => [n, i])))
  const sums = new Map()
  table.values(value).forEach((v, i) => {
    if (v == null) return
    const key = `${column.get(table.values(xs[0])[i])},${row.get(rows[i])}`
    const [sum, count] = sums.get(key) ?? [0, 0]
    sums.set(key, [sum + v, count + 1])
  })
  return {
    across: across.map(String), down: down.map(String),
    found: [...sums].map(([key, [sum, count]]) => [...key.split(',').map(Number), sum / count]),
    repeated: [...sums.values()].some(([, count]) => count > 1),
  }
}

function heatmap(table, settings, theme) {
  required(settings, 'x', 'y')
  const { across, down, found, repeated } = cells(table, settings)
  const drawn = found.filter(([, , v]) => v != null)
  if (!drawn.length) throw new Error('There are no values to draw')
  let [low, high] = [Infinity, -Infinity]
  for (const [, , v] of drawn) {
    low = Math.min(low, v)
    high = Math.max(high, v)
  }
  const center = settings.center ?? (low < 0 && high > 0 ? 0 : null)
  const around = center !== null
  if (around) {
    const middle = center === '' ? NaN : Number(center)
    if (!Number.isFinite(middle)) throw new Error('center needs a number')
    const reach = Math.max(Math.abs(low - middle), Math.abs(high - middle)) || 1
    low = middle - reach
    high = middle + reach
  }
  return {
    notes: repeated ? ['Rows at the same place are averaged'] : [],
    height: Math.min(1600, 130 + down.length * (down.length > 60 ? 12 : 28)),
    option: frame(theme, [], {
      grid: { left: 12, right: 24, top: 16, bottom: 56, outerBoundsMode: 'same', outerBoundsContain: 'axisLabel' },
      xAxis: nameAxis(theme, '', across, { axisLabel: { color: theme.soft, hideOverlap: true, width: 130, overflow: 'truncate', rotate: across.length > 6 ? 40 : 0 } }),
      yAxis: { ...sideNames(theme, down), axisLabel: { color: theme.soft, width: 240, overflow: 'truncate', hideOverlap: true } },
      visualMap: {
        min: low, max: high === low ? low + 1 : high, calculable: false, orient: 'horizontal', left: 'center', bottom: 0,
        itemHeight: 160, itemWidth: 12, formatter: short, text: [short(high), short(low)],
        textStyle: { color: theme.soft }, inRange: { color: around ? theme.around : theme.low },
      },
      series: [{
        type: 'heatmap', data: drawn,
        itemStyle: { borderColor: theme.surface, borderWidth: drawn.length > 2000 ? 0 : 1 },
        label: { show: drawn.length <= MOST_LABELLED_CELLS && across.length <= 14, formatter: (p) => short(Number(p.value[2].toPrecision(3))) },
      }],
      tooltip: {
        ...frame(theme, []).tooltip,
        formatter: (p) => `${down[p.value[1]]}\n${across[p.value[0]]}: ${short(p.value[2])}`,
      },
    }),
  }
}

function histogram(table, settings, theme) {
  required(settings, 'x')
  const measures = listOf(settings.x)
  numbersOnly(table, measures, 'x')
  const { groups, notes } = grouped(table, { measures, hue: settings.hue })
  const bins = Math.min(200, Math.max(1, Math.round(Number(settings.bins) || 30)))
  let [low, high] = [Infinity, -Infinity]
  for (const g of groups) {
    for (const p of g.points) {
      low = Math.min(low, p.value)
      high = Math.max(high, p.value)
    }
  }
  if (low === high) [low, high] = [low - 0.5, high + 0.5]
  const width = (high - low) / bins
  const edges = Array.from({ length: bins }, (_, i) => `${short(low + i * width)} – ${short(low + (i + 1) * width)}`)
  const counts = groups.map((g) => {
    const found = Array(bins).fill(0)
    for (const p of g.points) found[Math.min(bins - 1, Math.floor((p.value - low) / width))] += 1
    return found
  })
  const sizes = groups.map((g) => g.points.length)
  const one = groups.length === 1
  return {
    notes: one ? notes : [...notes, 'Each group is shown as a share of its own rows'],
    height: 380,
    option: frame(theme, groups, {
      xAxis: nameAxis(theme, nameOf(measures), edges, {
        axisLabel: { color: theme.soft, hideOverlap: true, formatter: (label) => label.split(' – ')[0] },
      }),
      yAxis: numberAxis(theme, '', { ...topName(theme, one ? 'rows' : 'share'), scale: false }),
      tooltip: { ...frame(theme, groups).tooltip, trigger: 'axis' },
      series: groups.map((g, i) => (one
        ? { type: 'bar', name: 'rows', data: counts[i], barCategoryGap: 1, itemStyle: { borderRadius: [2, 2, 0, 0] } }
        : { type: 'line', step: 'middle', name: g.name, showSymbol: false, symbol: 'circle', lineStyle: { width: 2 }, data: counts[i].map((c) => c / sizes[i]) })),
    }),
  }
}

const COLUMN = { type: 'column' }
const COLUMNS = { type: 'columns' }

export const VISUALS = {
  bar: {
    label: 'Bar', draw: bar,
    settings: { x: COLUMNS, y: COLUMNS, hue: COLUMN, error: { type: 'columns', max: 2, numbers: true } },
    start: (t) => (t.names.length ? { x: t.measures[0], y: t.label } : { x: t.index, y: t.measures[0] }),
  },
  line: {
    label: 'Line', draw: line,
    settings: { x: COLUMN, y: { ...COLUMNS, numbers: true }, hue: COLUMN },
    start: (t) => ({ x: t.index, y: t.measures[0] }),
  },
  points: {
    label: 'Points', draw: points,
    settings: { x: COLUMNS, y: COLUMNS, hue: COLUMN, error: { type: 'columns', max: 2, numbers: true } },
    start: (t) => (t.names.length ? { x: t.measures[0], y: t.label } : { x: t.index, y: t.measures[0] }),
  },
  heatmap: {
    label: 'Heatmap', draw: heatmap,
    settings: { x: COLUMNS, y: COLUMN, value: { type: 'column', numbers: true }, center: { type: 'number' } },
    start: (t) => ({ x: t.measures, y: t.label }),
  },
  histogram: {
    label: 'Histogram', draw: histogram,
    settings: { x: { ...COLUMNS, numbers: true }, hue: COLUMN, bins: { type: 'number', min: 1, max: 200 } },
    start: (t) => ({ x: t.measures[0] }),
  },
}

export const listed = listOf

export const drawVisual = (kind, table, settings, scheme) => VISUALS[kind].draw(table, settings, COLORS[scheme])
