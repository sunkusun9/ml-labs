import { Anchor, Code, Group, Image, Paper, Stack, Table, Text, Title } from '@mantine/core'
import { useApi } from './api.js'
import { Loaded, Mentions, PageTitle, Problem, seconds, Status, When } from './common.jsx'

const pathOf = (p) => `${encodeURIComponent(p.name)}/${p.number}`

export function Pairs({ of }) {
  return Object.entries(of).map(([key, text]) => (
    <Text key={key} size="sm" lineClamp={2} className="number">
      <Text span inherit c="dimmed">{key}</Text> {text}
    </Text>
  ))
}

export function ProbeList({ name }) {
  const probes = useApi('/api/probes')
  return (
    <>
      <PageTitle right={name && <Anchor href="#/probes">All probes</Anchor>}>{name ?? 'Probes'}</PageTitle>
      <Loaded from={probes}>
        {(all) => {
          const shown = name ? all.filter((p) => p.name === name) : all
          if (!shown.length) return <Text c="dimmed">No probes</Text>
          return (
            <Table.ScrollContainer minWidth={700}>
              <Table highlightOnHover verticalSpacing="xs">
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>Status</Table.Th><Table.Th>Probe</Table.Th><Table.Th>Arguments</Table.Th>
                    <Table.Th>Results</Table.Th><Table.Th ta="right">Time</Table.Th><Table.Th ta="right">Started</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {shown.map((p) => (
                    <Table.Tr key={pathOf(p)}>
                      <Table.Td w={1}><Status value={p.status} /></Table.Td>
                      <Table.Td><Anchor href={`#/probes/${pathOf(p)}`}>{p.name}/{p.number}</Anchor></Table.Td>
                      <Table.Td><Pairs of={p.params} /></Table.Td>
                      <Table.Td><Pairs of={p.values} /></Table.Td>
                      <Table.Td ta="right"><Text size="sm" className="number">{seconds(p.elapsed)}</Text></Table.Td>
                      <Table.Td w={150} ta="right"><When at={p.started_at} /></Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Table.ScrollContainer>
          )
        }}
      </Loaded>
    </>
  )
}

export const probeApi = (name, number) => `/api/probes/${encodeURIComponent(name)}/${encodeURIComponent(number)}`

export function RowCount({ of: v }) {
  if (v.rows == null) return null
  return <Text size="sm" c="dimmed">{v.rows} rows{v.rows > 100 && ', first 100 shown'}</Text>
}

function Value({ base, value: v }) {
  return (
    <Paper withBorder p="md">
      <Group justify="space-between" mb="xs"><Text fw={600}>{v.key}</Text><RowCount of={v} /></Group>
      <ValueBody base={base} value={v} />
    </Paper>
  )
}

export function ValueBody({ base, value: v }) {
  const href = v.file && `${base}/files/${encodeURIComponent(v.file)}`
  return (
    <>
      {v.error && <Problem>{v.error}</Problem>}
      {v.text != null && <Text className="number wrap">{v.text}</Text>}
      {v.kind === 'figure' && <Image src={href} alt={v.key} w="auto" maw="100%" />}
      {v.html && <div className="markdown scroll" dangerouslySetInnerHTML={{ __html: v.html }} />}
      {href && v.kind !== 'figure' && !v.html && <Anchor href={href}>{v.file}</Anchor>}
    </>
  )
}

export function ProbePage({ name, number }) {
  const base = probeApi(name, number)
  const probe = useApi(base)
  return (
    <Loaded from={probe}>
      {(p) => (
        <Stack gap="lg">
          <div>
            <Title order={1} size="h2">
              <Anchor inherit href={`#/probes/${encodeURIComponent(p.name)}`}>{p.name}</Anchor>/{p.number}
            </Title>
            <Group mt="xs" gap="sm">
              <Status value={p.status} /><When at={p.started_at} />
              <Text size="sm" c="dimmed" className="number">{seconds(p.elapsed)}</Text>
            </Group>
          </div>
          {Object.keys(p.params).length > 0 && (
            <Stack gap={4} component="section"><Title order={2} size="h4">Arguments</Title><Pairs of={p.params} /></Stack>
          )}
          {p.error && (
            <Stack gap="xs" component="section">
              <Title order={2} size="h4">Error</Title>
              <Problem>{p.error.type}: {p.error.message}</Problem>
              <Code block>{p.error.traceback}</Code>
            </Stack>
          )}
          {p.values.length > 0 && (
            <Stack gap="sm" component="section">
              <Title order={2} size="h4">Results</Title>
              {p.values.map((v) => <Value key={v.key} base={base} value={v} />)}
            </Stack>
          )}
          <Mentions issues={p.mentioned_by} findings={p.findings} />
          <Stack gap="xs" component="section"><Title order={2} size="h4">Code</Title><Code block>{p.code}</Code></Stack>
        </Stack>
      )}
    </Loaded>
  )
}
