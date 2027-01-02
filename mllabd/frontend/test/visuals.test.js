import assert from 'node:assert/strict'
import { test } from 'node:test'
import { drawVisual, tableOf, VISUALS } from '../src/visuals.js'

const column = (name, values) => ({ name, values, number: values.every((v) => v === null || typeof v === 'number') })
const table = (columns) => tableOf({ columns: Object.entries(columns).map(([name, values]) => column(name, values)) })
const draw = (kind, columns, settings) => drawVisual(kind, table(columns), settings, 'light')
const series = (drawn) => drawn.option.series.map((s) => [s.name, s.data.map((d) => d?.value ?? d)])

const runs = { index: [0, 1, 2, 3], model: ['a', 'a', 'b', 'b'], trees: [10, 20, 10, 20], auc: [0.5, 0.7, 0.6, null] }

test('each chart draws a table with the columns it starts with', () => {
  for (const kind of Object.keys(VISUALS)) {
    const of = table(runs)
    const drawn = drawVisual(kind, of, VISUALS[kind].start(of), 'dark')
    assert.ok(drawn.option.series.length && drawn.height > 0, kind)
    assert.ok(!JSON.stringify(drawn.option.series.map((s) => s.data)).includes('NaN'), kind)
  }
})

test('a line for each group, sorted along x, without the missing values', () => {
  const drawn = draw('line', { ...runs, trees: [20, 10, 10, 20] }, { x: 'trees', y: 'auc', hue: 'model' })
  assert.deepEqual(series(drawn), [['a', [[10, 0.7], [20, 0.5]]], ['b', [[10, 0.6]]]])
})

test('rows at the same place are averaged, and it says so', () => {
  const drawn = draw('bar', runs, { x: 'trees', y: 'auc' })
  assert.deepEqual(series(drawn), [['auc', [0.55, 0.7]]])
  assert.deepEqual(drawn.notes, ['Rows at the same place are averaged'])
  assert.deepEqual(drawn.option.xAxis.data, ['10', '20'])
})

test('bars lie on their side when the names are on y', () => {
  const drawn = draw('bar', { index: [0, 1], name: ['x', 'y'], n: [1, 2] }, { x: 'n', y: 'name' })
  assert.deepEqual(drawn.option.yAxis.data, ['x', 'y'])
  assert.deepEqual(series(drawn), [['n', [1, 2]]])
})

test('error is a distance or a low and a high value', () => {
  const columns = { index: [0, 1], k: ['a', 'b'], v: [5, 6], off: [1, null], low: [2, 3], high: [7, 8] }
  const bars = (error) => draw('points', columns, { x: 'k', y: 'v', error }).option.series[0].data
  assert.deepEqual(bars('off'), [[0, 4, 6]])
  assert.deepEqual(bars(['low', 'high']), [[0, 2, 7], [1, 3, 8]])
})

test('a histogram counts every row once, also the largest', () => {
  const [[, counts]] = series(draw('histogram', { index: [0, 1, 2, 3], v: [0, 1, 2, 3] }, { x: 'v', bins: 3 }))
  assert.deepEqual(counts, [1, 1, 2])
  const [[, same]] = series(draw('histogram', { index: [0, 1], v: [4, 4] }, { x: 'v', bins: 2 }))
  assert.equal(same.reduce((a, b) => a + b), 2)
})

test('a heatmap takes columns as they are, or a value for each pair', () => {
  const wide = draw('heatmap', { index: [0, 1], a: [1, 2], b: [3, null] }, { x: ['a', 'b'], y: 'index' })
  assert.deepEqual(wide.option.series[0].data, [[0, 0, 1], [0, 1, 2], [1, 0, 3]])
  const long = draw('heatmap', runs, { x: 'trees', y: 'model', value: 'auc' })
  assert.deepEqual(long.option.series[0].data, [[0, 0, 0.5], [1, 0, 0.7], [0, 1, 0.6]])
})

const pairsOf = (rows) => ({ index: rows.map((_, i) => i), a: rows.map((r) => r[0]), b: rows.map((r) => r[1]), v: rows.map((r, i) => r[2] ?? i + 1) })
const axes = (rows, settings) => {
  const { xAxis, yAxis } = draw('heatmap', pairsOf(rows), { value: 'v', ...settings }).option
  return [xAxis.data, yAxis.data]
}

test('a heatmap of pairs has the same order on both axes', () => {
  const square = [['p', 'q'], ['p', 'r'], ['q', 'p'], ['q', 'r'], ['r', 'p'], ['r', 'q']]
  const half = [['p', 'q'], ['p', 'r'], ['p', 's'], ['q', 'r'], ['q', 's'], ['r', 's']]
  for (const settings of [{ x: 'b', y: 'a' }, { x: 'a', y: 'b' }]) assert.deepEqual(axes(square, settings), [['p', 'q', 'r'], ['p', 'q', 'r']])
  assert.deepEqual(axes(half, { x: 'b', y: 'a' }), [['q', 'r', 's'], ['p', 'q', 'r']])
  assert.deepEqual(axes(half, { x: 'a', y: 'b' }), [['p', 'q', 'r'], ['q', 'r', 's']])
  const cells = draw('heatmap', pairsOf(square), { x: 'b', y: 'a', value: 'v' }).option.series[0].data
  assert.deepEqual(cells, [[1, 0, 1], [2, 0, 2], [0, 1, 3], [2, 1, 4], [0, 2, 5], [1, 2, 6]])
  assert.deepEqual(axes([['p', 'z'], ['q', 'y'], ['r', 'p']], { x: 'b', y: 'a' }), [['z', 'y', 'p'], ['p', 'q', 'r']])
})

test('the colors of a heatmap lie around its center', () => {
  const colors = (values, center) => {
    const rows = values.map((v, i) => ['p', `q${i}`, v])
    const { min, max, inRange } = draw('heatmap', pairsOf(rows), { x: 'b', y: 'a', value: 'v', center }).option.visualMap
    return [min, max, inRange.color.length]
  }
  assert.deepEqual(colors([0.5, 2], 1), [0, 2, 3])
  assert.deepEqual(colors([2, 3], 1), [-1, 3, 3])
  assert.deepEqual(colors([1, 1], 1), [0, 2, 3])
  assert.deepEqual(colors([-1, 3], 0), [-3, 3, 3])
  assert.deepEqual(colors([-1, 3]), [-3, 3, 3])
  assert.deepEqual(colors([0.5, 2]), [0.5, 2, 4])
  assert.throws(() => colors([1, 2], '-'), /center needs a number/)
})

test('too many groups and bars are cut, and it says so', () => {
  const many = Array.from({ length: 300 }, (_, i) => i)
  const columns = { index: many, name: many.map((i) => `n${i}`), v: many }
  assert.deepEqual(draw('bar', columns, { x: 'name', y: 'v' }).notes, ['The first 200 of 300 bars are shown'])
  const drawn = draw('line', columns, { x: 'index', y: 'v', hue: 'name' })
  assert.equal(drawn.option.series.length, 8)
  assert.deepEqual(drawn.notes, ['The first 8 of 300 groups are shown'])
})

test('what cannot be drawn says why', () => {
  for (const [kind, settings, why] of [
    ['bar', { x: 'trees' }, /Choose a column for y/], ['line', { x: 'trees', y: 'no' }, /No column no/],
    ['line', { x: 'trees', y: 'model' }, /y needs numbers, and model has text/],
    ['bar', { x: ['trees', 'auc'], y: ['trees', 'auc'] }, /Only one of x and y/],
    ['heatmap', { x: 'trees', y: ['model', 'auc'] }, /a single column for y/],
    ['points', { x: 'trees', y: 'auc', error: ['trees', 'auc', 'index'] }, /one column, or a low and a high one/],
  ]) assert.throws(() => draw(kind, runs, settings), why)
  assert.throws(() => draw('histogram', { index: [0], v: [null] }, { x: 'v' }), /no values to draw/)
})
