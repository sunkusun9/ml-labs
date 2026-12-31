import { useMemo } from 'react'
import { useComputedColorScheme } from '@mantine/core'
import { Background, Controls, MarkerType, Position, ReactFlow } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { shortName } from './common.jsx'

const SOURCE = '\u0000data'
const [WIDTH, COLUMN, ROW] = [180, 260, 56]

function layout(nodes) {
  const columns = [[{ name: SOURCE, reads: [] }]]
  for (const n of nodes) (columns[n.depth] ??= []).push(n)
  const height = Math.max(...columns.map((c) => c.length)) * ROW
  const y = {}
  for (const column of columns) {
    const pull = (n) => (n.reads.length
      ? n.reads.reduce((sum, r) => sum + (y[r ?? SOURCE] ?? 0), 0) / n.reads.length : 0)
    column.sort((a, b) => pull(a) - pull(b) || a.name.localeCompare(b.name))
    const top = (height - column.length * ROW) / 2
    column.forEach((n, i) => { y[n.name] = top + i * ROW })
  }
  return { y, height: Math.min(680, Math.max(240, height + 60)) }
}

export default function Graph({ nodes, selected, onSelect }) {
  const scheme = useComputedColorScheme('light')
  const { y, height } = useMemo(() => layout(nodes), [nodes])
  const near = new Set([selected])
  const links = nodes.flatMap((n) => n.reads.map((r) => [r ?? SOURCE, n.name]))
  if (selected) links.filter((l) => l.includes(selected)).forEach((l) => l.forEach((n) => near.add(n)))

  const box = (id, depth, label) => ({
    id, position: { x: depth * COLUMN, y: y[id] }, data: { label }, selected: id === selected,
    sourcePosition: Position.Right, targetPosition: Position.Left,
    style: { width: WIDTH, opacity: selected && !near.has(id) ? 0.35 : 1 },
    ariaLabel: id === SOURCE ? 'DataSource' : id,
  })
  return (
    <div className="graph" style={{ height }}>
      <ReactFlow
        colorMode={scheme} fitView fitViewOptions={{ padding: 0.03, maxZoom: 1 }} minZoom={0.2}
        nodesDraggable={false} nodesConnectable={false} edgesFocusable={false} deleteKeyCode={null}
        onNodeClick={(_, n) => onSelect(n.id === SOURCE ? null : n.id)} onPaneClick={() => onSelect(null)}
        nodes={[
          { ...box(SOURCE, 0, 'DataSource'), type: 'input' },
          ...nodes.map((n) => box(n.name, n.depth, (
            <><div className="graph-name">{n.name}</div><div className="graph-kind">{shortName(n.processor)}</div></>
          ))),
        ]}
        edges={links.map(([source, target]) => ({
          id: `${source}>${target}`, source, target, markerEnd: { type: MarkerType.ArrowClosed },
          style: { opacity: selected && source !== selected && target !== selected ? 0.15 : 0.7 },
        }))}
      >
        <Background />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  )
}
