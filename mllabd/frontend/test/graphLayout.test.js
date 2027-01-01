import assert from 'node:assert/strict'
import { test } from 'node:test'
import { COLUMN, HEIGHT, layout, SOURCE, WIDTH } from '../src/graphLayout.js'

function numbers(seed) {
  let state = seed
  return (below) => {
    state = (state * 1103515245 + 12345) % 2147483648
    return Math.floor((state / 2147483648) * below)
  }
}

function graph(pick) {
  const groups = Array.from({ length: pick(6) }, (_, i) => `g${i}`)
  const parents = Object.fromEntries(groups.map((g, i) => [g, i && pick(2) ? groups[pick(i)] : null]))
  const nodes = []
  for (let i = 0; i <= pick(14); i += 1) {
    const from = i ? [...new Set([nodes[pick(i)], pick(4) ? nodes[pick(i)] : null])] : [null]
    nodes.push({
      name: `n${i}`, grp: groups.length ? groups[pick(groups.length)] : null,
      reads: from.map((n) => n?.name ?? null), depth: 1 + Math.max(...from.map((n) => n?.depth ?? 0)),
    })
  }
  return { nodes, parents }
}

const within = (name, parents) => (name == null ? [] : [name, ...within(parents[name], parents)])

test('nodes never overlap, and a frame holds the nodes of its group and no other', () => {
  for (let seed = 1; seed <= 500; seed += 1) {
    const { nodes, parents } = graph(numbers(seed))
    const { y, frames } = layout(nodes, parents)
    nodes.forEach((a, i) => {
      for (const b of nodes.slice(0, i)) {
        assert.ok(a.depth !== b.depth || Math.abs(y[a.name] - y[b.name]) >= HEIGHT, `${a.name} on ${b.name}, graph ${seed}`)
      }
      const [x, top, mine] = [a.depth * COLUMN, y[a.name], within(a.grp, parents)]
      for (const f of frames) {
        const inside = x >= f.x && x + WIDTH <= f.x + f.width && top >= f.y && top + HEIGHT <= f.y + f.height
        const outside = x >= f.x + f.width || x + WIDTH <= f.x || top >= f.y + f.height || top + HEIGHT <= f.y
        assert.ok(mine.includes(f.name) ? inside : outside, `${a.name} and ${f.name}, graph ${seed}`)
      }
    })
    assert.deepEqual(new Set(frames.map((f) => f.name)), new Set(nodes.flatMap((n) => within(n.grp, parents))))
  }
})

test('a single node is level with its data', () => {
  const { y, frames, height } = layout([{ name: 'a', grp: null, reads: [null], depth: 1 }], {})
  assert.deepEqual([y.a, y[SOURCE], frames, height], [0, 0, [], HEIGHT])
})
