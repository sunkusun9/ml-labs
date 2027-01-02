import { Anchor, Stack, Table, Text, Title } from '@mantine/core'
import { useApi } from './api.js'
import { Loaded, MentionsOf, PageTitle, When } from './common.jsx'
import { pathTo, refHref, refOf } from './refs.js'

const KINDS = { experimenter: 'exp', trainer: 'trainer', collector: 'collector' }

function UsedBy({ of }) {
  return of.map((u) => (
    <Text key={`${u.kind}:${u.name}`} size="sm">
      <Anchor inherit href={refHref(refOf(KINDS[u.kind], u.name))}>{u.name}</Anchor>{' '}
      <Text span inherit c="dimmed">{u.kind}, v{u.version}</Text>
    </Text>
  ))
}

export function DatasetList() {
  const datasets = useApi('/api/datasets')
  return (
    <>
      <PageTitle>Datasets</PageTitle>
      <Loaded from={datasets}>
        {(all) => (all.length ? (
          <Table.ScrollContainer minWidth={620}>
            <Table highlightOnHover>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Dataset</Table.Th><Table.Th ta="right">Latest</Table.Th><Table.Th ta="right">Rows</Table.Th>
                  <Table.Th ta="right">Columns</Table.Th><Table.Th>Used by</Table.Th><Table.Th ta="right">Stored</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {all.map((d) => (
                  <Table.Tr key={d.name}>
                    <Table.Td>
                      <Anchor href={pathTo('datasets', d.name)}>{d.name}</Anchor>
                      {d.description && <Text size="sm" c="dimmed" lineClamp={2}>{d.description}</Text>}
                    </Table.Td>
                    <Table.Td ta="right" className="number">v{d.version}</Table.Td>
                    <Table.Td ta="right" className="number">{d.n_rows.toLocaleString()}</Table.Td>
                    <Table.Td ta="right" className="number">{d.columns}</Table.Td>
                    <Table.Td><UsedBy of={d.used_by} /></Table.Td>
                    <Table.Td ta="right"><When at={d.created_at} /></Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
        ) : <Text c="dimmed">No datasets</Text>)}
      </Loaded>
    </>
  )
}

export function DatasetPage({ name, version }) {
  const dataset = useApi(`/api/datasets/${encodeURIComponent(name)}${version ? `?version=${encodeURIComponent(version)}` : ''}`)
  const described = dataset.data?.columns.some((c) => c.description)
  return (
    <Loaded from={dataset}>
      {(d) => (
        <Stack gap="lg">
          <Title order={1} size="h2">{d.name} <Text span inherit c="dimmed" fw={400}>v{d.version}</Text></Title>
          {d.description && <Text style={{ whiteSpace: 'pre-wrap' }}>{d.description}</Text>}
          <Stack gap="xs" component="section">
            <Title order={2} size="h4">Versions</Title>
            <Table verticalSpacing={6}>
              <Table.Tbody>
                {d.versions.map((v) => (
                  <Table.Tr key={v.version} bg={v.version === d.version ? 'var(--mantine-color-default-hover)' : undefined}>
                    <Table.Td w={60}><Anchor size="sm" className="nowrap" href={pathTo('datasets', d.name, v.version)}>v{v.version}</Anchor></Table.Td>
                    <Table.Td className="number nowrap">{v.n_rows.toLocaleString()} rows</Table.Td>
                    <Table.Td><Text size="sm">{v.note}</Text></Table.Td>
                    <Table.Td ta="right"><When at={v.created_at} /></Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Stack>
          {d.used_by.length > 0 && (
            <Stack gap={4} component="section"><Title order={2} size="h4">Used by</Title><UsedBy of={d.used_by} /></Stack>
          )}
          <Stack gap="xs" component="section">
            <Title order={2} size="h4">{d.columns.length} columns</Title>
            <Table.ScrollContainer minWidth={described ? 620 : 340}>
              <Table verticalSpacing={4} layout="fixed">
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th w={described ? '25%' : '40%'}>Column</Table.Th>
                    {described && <Table.Th>Description</Table.Th>}
                    <Table.Th w={described ? 110 : undefined}>Type</Table.Th><Table.Th w={130}>Unchanged since</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {d.columns.map((c) => (
                    <Table.Tr key={c.col}>
                      <Table.Td className="number" style={{ overflowWrap: 'anywhere' }}>{c.col}</Table.Td>
                      {described && <Table.Td><Text size="sm" style={{ whiteSpace: 'pre-wrap' }}>{c.description}</Text></Table.Td>}
                      <Table.Td className="number">{c.dtype}</Table.Td>
                      <Table.Td>
                        <span className="number">v{c.since}</span>
                      </Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Table.ScrollContainer>
          </Stack>
          <MentionsOf target={refOf('data', d.name)} />
        </Stack>
      )}
    </Loaded>
  )
}
