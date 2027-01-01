import { useMemo } from 'react'
import { useComputedColorScheme } from '@mantine/core'
import { Background, Controls, MarkerType, Position, ReactFlow } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { shortName } from './common.jsx'
import { COLUMN, HEIGHT, layout, SOURCE, WIDTH } from './graphLayout.js'

const TYPES = { frame: ({ data }) => <div className="graph-frame-name" title={data.label}>{data.label}</div> }

export default function Graph({ nodes, groups, selected, onSelect }) {
  const scheme = useComputedColorScheme('light')
  const { y, frames, height } = useMemo(() => layout(nodes, groups), [nodes, groups])
  const near = new Set([selected])
  const links = nodes.flatMap((n) => n.reads.map((r) => [r ?? SOURCE, n.name]))
  if (selected) links.filter((l) => l.includes(selected)).forEach((l) => l.forEach((n) => near.add(n)))

  const box = (id, depth, label) => ({
    id, position: { x: depth * COLUMN, y: y[id] }, data: { label }, selected: id === selected,
    sourcePosition: Position.Right, targetPosition: Position.Left,
    style: { width: WIDTH, height: HEIGHT, opacity: selected && !near.has(id) ? 0.35 : 1 },
    ariaLabel: id === SOURCE ? 'DataSource' : id,
  })
  return (
    <div className="graph" style={{ height: Math.min(680, Math.max(240, height + 60)) }}>
      <ReactFlow
        nodeTypes={TYPES}
        colorMode={scheme} fitView fitViewOptions={{ padding: 0.03, maxZoom: 1 }} minZoom={0.2}
        nodesDraggable={false} nodesConnectable={false} edgesFocusable={false} deleteKeyCode={null}
        onNodeClick={(_, n) => onSelect(n.id === SOURCE ? null : n.id)} onPaneClick={() => onSelect(null)}
        nodes={[
          ...frames.map((f) => ({
            id: `\u0000group ${f.name}`, type: 'frame', position: { x: f.x, y: f.y }, data: { label: f.name },
            style: { width: f.width, height: f.height, pointerEvents: 'none' }, zIndex: -1,
            className: 'graph-frame', selectable: false, focusable: false, ariaLabel: `Group ${f.name}`,
          })),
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
