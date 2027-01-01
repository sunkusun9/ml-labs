export const SOURCE = '\u0000data'
export const [WIDTH, HEIGHT, COLUMN] = [180, 48, 260]
const [GAP, TITLE, BOTTOM] = [10, 24, 12]

function byLinks(nodes) {
  const columns = [[{ name: SOURCE, reads: [] }]]
  for (const n of nodes) (columns[n.depth] ??= []).push(n)
  const longest = Math.max(...columns.map((c) => c.length))
  const at = {}
  for (const column of columns) {
    const pull = (n) => (n.reads.length
      ? n.reads.reduce((sum, r) => sum + (at[r ?? SOURCE] ?? 0), 0) / n.reads.length : 0)
    column.sort((a, b) => pull(a) - pull(b) || a.name.localeCompare(b.name))
    column.forEach((n, i) => { at[n.name] = (longest - column.length) / 2 + i })
  }
  return at
}

function tree(nodes, parents) {
  const root = { nodes: [], groups: [] }
  const made = new Map()
  const group = (name) => {
    if (name == null) return root
    if (!made.has(name)) {
      const found = { name, nodes: [], groups: [] }
      made.set(name, found)
      group(parents[name]).groups.push(found)
    }
    return made.get(name)
  }
  for (const n of nodes) group(n.grp).nodes.push(n)
  return root
}

const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length

function place(group, at) {
  const blocks = [
    ...group.nodes.map((n) => ({
      from: n.depth, to: n.depth, height: HEIGHT, rank: [at[n.name]], nodes: [[n.name, 0]], frames: [], inside: 0,
    })),
    ...group.groups.map((g) => {
      const inner = place(g, at)
      const { from, to, rank, inside } = inner
      const height = TITLE + inner.height + BOTTOM
      const down = ([id, y]) => [id, y + TITLE]
      return {
        from, to, height, rank, inside: inside + 1,
        nodes: inner.nodes.map(down),
        frames: [{ name: g.name, from, to, y: 0, height, inside }, ...inner.frames.map((f) => ({ ...f, y: f.y + TITLE }))],
      }
    }),
  ].sort((a, b) => mean(a.rank) - mean(b.rank))

  const filled = {}
  for (const b of blocks) {
    const columns = Array.from({ length: b.to - b.from + 1 }, (_, i) => b.from + i)
    b.y = Math.max(...columns.map((c) => filled[c] ?? 0))
    for (const c of columns) filled[c] = b.y + b.height + GAP
  }
  const height = Math.max(0, ...Object.values(filled)) - GAP
  if (!group.groups.length) {
    for (const b of blocks) b.y += (height + GAP - filled[b.from]) / 2
  }
  return {
    height, rank: blocks.flatMap((b) => b.rank), inside: Math.max(0, ...blocks.map((b) => b.inside)),
    from: Math.min(...blocks.map((b) => b.from)), to: Math.max(...blocks.map((b) => b.to)),
    nodes: blocks.flatMap((b) => b.nodes.map(([id, y]) => [id, y + b.y])),
    frames: blocks.flatMap((b) => b.frames.map((f) => ({ ...f, y: f.y + b.y }))),
  }
}

export function layout(nodes, parents) {
  const placed = place(tree(nodes, parents), byLinks(nodes))
  const side = Math.min(12, (COLUMN - WIDTH - 8) / 2 / Math.max(1, placed.inside))
  return {
    y: { ...Object.fromEntries(placed.nodes), [SOURCE]: (placed.height - HEIGHT) / 2 },
    frames: placed.frames.map(({ name, from, to, y, height, inside }) => ({
      name, y, height, x: from * COLUMN - side * (inside + 1),
      width: (to - from) * COLUMN + WIDTH + 2 * side * (inside + 1),
    })),
    height: placed.height,
  }
}
