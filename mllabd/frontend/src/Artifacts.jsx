import { Anchor, Code, Group, Image, Paper, Stack, Table, Text, Title } from '@mantine/core'
import { useApi } from './api.js'
import { Loaded, Markdown, Mentions, PageTitle, Problem, When } from './common.jsx'
import { pathTo, refHref } from './refs.js'

function size(bytes) {
  const units = ['B', 'KB', 'MB', 'GB']
  let i = 0
  while (bytes >= 1000 && i < units.length - 1) {
    bytes /= 1000
    i += 1
  }
  return `${i && bytes < 10 ? bytes.toFixed(1) : Math.round(bytes)} ${units[i]}`
}

export function ArtifactList() {
  const artifacts = useApi('/api/artifacts')
  return (
    <>
      <PageTitle>Artifacts</PageTitle>
      <Loaded from={artifacts}>
        {(all) => (all.length ? (
          <Table highlightOnHover verticalSpacing="xs">
            <Table.Tbody>
              {all.map((a) => (
                <Table.Tr key={a.id}>
                  <Table.Td w={1} ta="right"><Text size="sm" c="dimmed" className="number nowrap">{a.id}</Text></Table.Td>
                  <Table.Td>
                    <Anchor href={pathTo('artifacts', String(a.id))}>{a.title}</Anchor>
                    <Text size="sm" c="dimmed" lineClamp={2}>{a.items.map((i) => i.name).join(', ')}</Text>
                  </Table.Td>
                  <Table.Td w={1}><Text size="sm" className="number nowrap">v{a.version}</Text></Table.Td>
                  <Table.Td w={150} ta="right" visibleFrom="sm"><When at={a.created} /></Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        ) : <Text c="dimmed">No artifacts yet. Publish files with: mllabs publish FILE --title "..."</Text>)}
      </Loaded>
    </>
  )
}

function Item({ item, base }) {
  const href = `${base}/files/${encodeURIComponent(item.name)}`
  return (
    <Paper withBorder p="md">
      <Group justify="space-between" gap="sm">
        <Text fw={600} className="wrap">{item.name}</Text>
        <Group gap="sm">
          <Text size="sm" c="dimmed" className="number">
            {item.shape && `${item.shape.join(' × ')}, `}{size(item.size)}
          </Text>
          <Anchor href={href} download={item.file} size="sm">Download</Anchor>
        </Group>
      </Group>
      {item.error && <Problem>{item.error}</Problem>}
      {item.kind === 'figure' && <Image src={href} alt={item.name} w="auto" maw="100%" mt="sm" />}
      {item.text && <Code block mt="sm" className="scroll">{item.text}</Code>}
      {item.html && (
        <>
          <div className="markdown scroll" dangerouslySetInnerHTML={{ __html: item.html }} />
          {(item.shape[0] > 100 || item.shape[1] > 30) && (
            <Text size="sm" c="dimmed">At most the first 100 rows and 30 columns are shown</Text>
          )}
        </>
      )}
    </Paper>
  )
}

export function ArtifactPage({ id, version }) {
  const path = `/api/artifacts/${encodeURIComponent(id)}`
  const artifact = useApi(version ? `${path}?version=${encodeURIComponent(version.replace(/^v/, ''))}` : path)
  return (
    <Loaded from={artifact}>
      {(a) => (
        <Stack gap="lg">
          <div>
            <Title order={1} size="h2"><Text span inherit c="dimmed" fw={400}>{a.id}</Text> {a.title}</Title>
            <Group mt="xs" gap="sm">
              {a.versions.map((v) => (v === a.version
                ? <Text key={v} size="sm" fw={600} className="number">v{v}</Text>
                : <Anchor key={v} size="sm" className="number" href={pathTo('artifacts', String(a.id), `v${v}`)}>v{v}</Anchor>))}
              <When at={a.created} />
            </Group>
          </div>
          {a.html && <Markdown html={a.html} refs={[]} />}
          <Stack gap="sm">
            {a.items.map((i) => <Item key={i.name} item={i} base={`${path}/${a.version}`} />)}
          </Stack>
          {a.sources.length > 0 && (
            <Stack gap="xs" component="section">
              <Title order={2} size="h4">Made from</Title>
              {a.sources.map((s) => (
                <Group key={s} gap="sm">
                  <Anchor href={refHref(s)} size="sm" className="number">{s}</Anchor>
                  {a.outdated.includes(s) && <Text size="sm" c="orange.9">Changed since this was published</Text>}
                </Group>
              ))}
            </Stack>
          )}
          <Mentions issues={a.mentioned_by} findings={a.findings} />
        </Stack>
      )}
    </Loaded>
  )
}
