import { Anchor, Code, Group, Paper, Stack, Table, Text, Title } from '@mantine/core'
import { useApi } from './api.js'
import { CodeLinks, Fields, Lines, Loaded, MentionsOf, PageTitle, shortName, Status } from './common.jsx'
import { pathTo, refOf } from './refs.js'

const trialsOf = (name) => `#/trials?exp=${encodeURIComponent(name)}`

function Version({ href, label, version, latest }) {
  if (version == null) return null
  return (
    <>
      <Anchor inherit href={href}>{label}v{version}</Anchor>
      {latest != null && latest !== version && <Text span inherit c="dimmed"> (latest v{latest})</Text>}
    </>
  )
}

const Data = ({ e }) => (
  <Version href={pathTo('datasets', e.data_name, e.data_version)} label={`${e.data_name} `} version={e.data_version} latest={e.data_latest} />
)
const Adopted = ({ e }) => (
  <Version href={pathTo('pipeline', e.pipeline_version)} label="" version={e.pipeline_version} latest={e.pipeline_latest} />
)

const foldText = (e) => (
  e.folds === e.outer_folds ? `${e.folds}` : `${e.outer_folds} outer × ${e.folds / e.outer_folds} inner`)

function progress(e) {
  return ['done', 'partial', 'error'].filter((s) => e.trials[s].length || s === 'done')
    .map((s) => `${e.trials[s].length} ${s}`).join(', ')
}

function built(e) {
  const errors = e.nodes.filter((n) => n.state === 'error').length
  return `${e.nodes.filter((n) => n.state === 'built').length} of ${e.nodes.length}${errors ? `, ${errors} error` : ''}`
}

export function ExperimenterList() {
  const experimenters = useApi('/api/experimenters')
  return (
    <>
      <PageTitle>Experimenters</PageTitle>
      <Loaded from={experimenters}>
        {(all) => (all.length ? (
          <Table.ScrollContainer minWidth={720}>
            <Table highlightOnHover>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Experimenter</Table.Th><Table.Th>Data</Table.Th><Table.Th>Pipeline</Table.Th>
                  <Table.Th>Folds</Table.Th><Table.Th>Trials</Table.Th><Table.Th>Nodes built</Table.Th><Table.Th>Collectors</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {all.map((e) => (
                  <Table.Tr key={e.name}>
                    <Table.Td>
                      <Anchor href={pathTo('experimenters', e.name)}>{e.name}</Anchor>
                      {e.title && <Text size="xs" c="dimmed">{e.title}</Text>}
                    </Table.Td>
                    <Table.Td><Text size="sm" className="nowrap"><Data e={e} /></Text></Table.Td>
                    <Table.Td><Text size="sm" className="nowrap"><Adopted e={e} /></Text></Table.Td>
                    <Table.Td><Text size="sm" className="nowrap">{foldText(e)}</Text></Table.Td>
                    <Table.Td><Anchor size="sm" className="nowrap" href={trialsOf(e.name)}>{progress(e)}</Anchor></Table.Td>
                    <Table.Td><Text size="sm">{built(e)}</Text></Table.Td>
                    <Table.Td><Text size="sm">{e.collectors.map((c) => c.name).join(', ')}</Text></Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
        ) : <Text c="dimmed">No Experimenters</Text>)}
      </Loaded>
    </>
  )
}

function Unfinished({ e }) {
  const rows = ['error', 'partial'].flatMap((s) => e.trials[s].map((name) => [name, s]))
  if (!rows.length) return null
  return (
    <Stack gap="xs" component="section">
      <Title order={2} size="h4">Unfinished Trials</Title>
      {rows.map(([name, state]) => (
        <Group key={name} gap="sm" wrap="nowrap">
          <Status value={state} /><Anchor size="sm" href={pathTo('trials', name)}>{name}</Anchor>
        </Group>
      ))}
    </Stack>
  )
}

function Collected({ c }) {
  return (
    <Paper withBorder p="md">
      <Title order={3} size="h5" mb="xs">{c.name}</Title>
      <Fields of={{
        Collector: <span className="number">{c.collector.startsWith('project.') ? <CodeLinks text={c.collector} /> : shortName(c.collector)}</span>,
        Matches: Object.keys(c.matches).length ? <Lines of={c.matches} /> : 'every Trial',
        Parameters: Object.keys(c.params).length > 0 && <Lines of={c.params} />,
        'Data version': c.data_version != null && `v${c.data_version}`,
        Collected: `${c.trials} Trials`,
      }}
      />
      {c.problems.map((p) => (
        <Stack key={`${p.trial}:${p.status}`} gap={4} mt="sm">
          <Group gap="sm" wrap="nowrap">
            <Status value={p.status} />
            <Text size="sm">
              <Anchor inherit href={pathTo('trials', p.trial)}>{p.trial}</Anchor>, {p.folds} {p.folds === 1 ? 'fold' : 'folds'}
              {p.type && `: ${p.type}: ${p.message}`}
            </Text>
          </Group>
          {p.traceback && <Code block>{p.traceback}</Code>}
        </Stack>
      ))}
    </Paper>
  )
}

function Nodes({ e }) {
  return (
    <Stack gap="xs" component="section">
      <Title order={2} size="h4">Nodes</Title>
      <Table verticalSpacing={4}>
        <Table.Thead>
          <Table.Tr><Table.Th>Node</Table.Th><Table.Th>Processor</Table.Th><Table.Th>Status</Table.Th><Table.Th ta="right">Folds built</Table.Th></Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {e.nodes.map((n) => (
            <Table.Tr key={n.name}>
              <Table.Td><Anchor size="sm" href={pathTo('pipeline', e.pipeline_version, n.name)}>{n.name}</Anchor></Table.Td>
              <Table.Td><Text size="sm" title={n.processor}>{shortName(n.processor)}</Text></Table.Td>
              <Table.Td><Status value={n.state} /></Table.Td>
              <Table.Td ta="right" className="number">{n.folds}/{e.folds}</Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
      {e.nodes.flatMap((n) => n.errors.map((f) => (
        <Stack key={`${n.name}-${f.outer_idx}-${f.inner_idx}`} gap={4}>
          <Text size="sm" c="red">{n.name}, fold {f.outer_idx}{e.folds !== e.outer_folds && `.${f.inner_idx}`}: {f.type}: {f.message}</Text>
          <Code block>{f.traceback}</Code>
        </Stack>
      )))}
    </Stack>
  )
}

export function ExperimenterPage({ name }) {
  const experimenter = useApi(`/api/experimenters/${encodeURIComponent(name)}`)
  return (
    <Loaded from={experimenter}>
      {(e) => (
        <Stack gap="lg">
          <Title order={1} size="h2">{e.name}</Title>
          <Fields of={{
            Title: e.title,
            Data: <Data e={e} />,
            Pipeline: e.pipeline_version != null && <Adopted e={e} />,
            Folds: foldText(e),
            'Outer split': e.splitters.sp && <span className="number wrap">{e.splitters.sp}</span>,
            'Inner split': e.splitters.sp_v && <span className="number wrap">{e.splitters.sp_v}</span>,
            'Split by': Object.keys(e.splitter_params).length > 0 && <Lines of={e.splitter_params} />,
            Trials: <Anchor inherit href={trialsOf(e.name)}>{progress(e)}</Anchor>,
          }}
          />
          <Unfinished e={e} />
          {e.collected.length > 0 && (
            <Stack gap="xs" component="section">
              <Title order={2} size="h4">Collectors</Title>
              {e.collected.map((c) => <Collected key={c.name} c={c} />)}
            </Stack>
          )}
          {e.nodes.length > 0 && <Nodes e={e} />}
          <MentionsOf target={refOf('exp', e.name)} />
        </Stack>
      )}
    </Loaded>
  )
}
