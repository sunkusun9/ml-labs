import { lazy, Suspense } from 'react'
import { Anchor, Group, Loader, Paper, Select, Stack, Table, Text, Title } from '@mantine/core'
import { useApi } from './api.js'
import { Fields, Loaded, MentionsOf, PageTitle, Problem, shortName, specFields } from './common.jsx'
import { pathTo, refOf } from './refs.js'

const Graph = lazy(() => import('./Graph.jsx'))

const go = (...parts) => { window.location.hash = pathTo('pipeline', ...parts) }

const groupPath = (name, groups) => (groups[name] == null ? name : `${groupPath(groups[name], groups)} / ${name}`)

function NodeDetail({ node, version }) {
  const link = (n) => (n == null ? 'DataSource' : <Anchor inherit href={pathTo('pipeline', version, n)}>{n}</Anchor>)
  return (
    <Paper withBorder p="md">
      <Title order={2} size="h4" mb="xs">{node.name}</Title>
      <Fields of={{
        ...specFields(node),
        Group: node.grp,
        Reads: node.reads.map((n, i) => <span key={n ?? ''}>{i > 0 && ', '}{link(n)}</span>),
        'Read by': node.readBy.length > 0 && node.readBy.map((n, i) => <span key={n}>{i > 0 && ', '}{link(n)}</span>),
      }}
      />
      <MentionsOf target={refOf('node', node.name)} />
    </Paper>
  )
}

function Nodes({ version, nodes }) {
  return (
    <Table.ScrollContainer minWidth={560}>
      <Table highlightOnHover verticalSpacing={6}>
        <Table.Thead>
          <Table.Tr><Table.Th>Node</Table.Th><Table.Th>Processor</Table.Th><Table.Th>Group</Table.Th><Table.Th>Description</Table.Th></Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {nodes.map((n) => (
            <Table.Tr key={n.name}>
              <Table.Td><Anchor size="sm" href={pathTo('pipeline', version, n.name)}>{n.name}</Anchor></Table.Td>
              <Table.Td><Text size="sm" title={n.processor}>{shortName(n.processor)}</Text></Table.Td>
              <Table.Td><Text size="sm">{n.grp}</Text></Table.Td>
              <Table.Td><Text size="sm">{n.desc}</Text></Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
    </Table.ScrollContainer>
  )
}

function Version({ version, selected }) {
  const pipeline = useApi(`/api/pipeline/${encodeURIComponent(version)}`)
  return (
    <Loaded from={pipeline}>
      {({ nodes, groups, schema, targets }) => {
        const found = nodes.find((n) => n.name === selected)
        const columns = Object.entries(schema)
        return (
          <Stack gap="lg">
            {nodes.length > 0 ? (
              <Suspense fallback={<Loader size="sm" />}>
                <Graph nodes={nodes} groups={groups} selected={found?.name} onSelect={(n) => (n ? go(version, n) : go(version))} />
              </Suspense>
            ) : <Text c="dimmed">This version has no nodes</Text>}
            {selected && !found && <Problem>No node {selected} in v{version}</Problem>}
            {found && (
              <NodeDetail
                version={version}
                node={{ ...found, grp: groupPath(found.grp, groups), readBy: nodes.filter((n) => n.reads.includes(found.name)).map((n) => n.name) }}
              />
            )}
            {!found && nodes.length > 0 && <Nodes version={version} nodes={nodes} />}
            {!found && columns.length > 0 && (
              <Stack gap="xs" component="section">
                <Title order={2} size="h4">DataSource columns</Title>
                <Table verticalSpacing={4} w="auto">
                  <Table.Tbody>
                    {columns.map(([name, type]) => (
                      <Table.Tr key={name}>
                        <Table.Td className="number">{name}</Table.Td>
                        <Table.Td><Text size="sm" c="dimmed">{type}{targets.includes(name) && ', target'}</Text></Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              </Stack>
            )}
            {!found && <MentionsOf target={refOf('pipeline', `v${version}`)} />}
          </Stack>
        )
      }}
    </Loaded>
  )
}

export function PipelinePage({ version, node }) {
  const versions = useApi('/api/pipeline')
  return (
    <Loaded from={versions}>
      {(all) => {
        const chosen = version ?? String(all[0])
        return (
          <>
            <PageTitle right={(
              <Group gap="xs">
                <Select
                  w={150} aria-label="Version" allowDeselect={false} value={chosen} onChange={(v) => go(v)}
                  data={all.map((v, i) => ({ value: String(v), label: i ? `v${v}` : `v${v} (latest)` }))}
                />
              </Group>
            )}
            >
              Pipeline
            </PageTitle>
            <Version key={chosen} version={chosen} selected={node} />
          </>
        )
      }}
    </Loaded>
  )
}
