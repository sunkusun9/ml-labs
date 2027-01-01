import { Fragment } from 'react'
import { Anchor, Group, Stack, Table, Text, Title } from '@mantine/core'
import { useApi } from './api.js'
import { Fields, Loaded, MentionsOf, PageTitle } from './common.jsx'
import { pathTo, refHref, refOf } from './refs.js'
import { Source } from './Source.jsx'

const KINDS = [
  ['node', 'Nodes being edited'], ['grp', 'Groups being edited'], ['pipeline', 'Pipeline versions'],
  ['trial', 'Trials'], ['trial_grp', 'Trial groups'], ['collector', 'Collectors'],
  ['experimenter', 'Experimenters'], ['trainer', 'Trainers'], ['predictor', 'Predictors'],
  ['probe', 'Probes'], ['code', 'Code'],
]
const REFS = { trial: 'trial', collector: 'collector', experimenter: 'exp', trainer: 'trainer', predictor: 'predictor', probe: 'probe' }

function hrefOf({ kind, name }) {
  if (kind === 'pipeline') return pathTo('pipeline', name)
  if (kind === 'code') return pathTo('code', ...name.split('/'))
  return REFS[kind] && refHref(refOf(REFS[kind], name))
}

function labelOf({ kind, name }) {
  if (kind === 'pipeline') return `v${name}`
  return kind === 'code' ? name.replace('/', '/v') : name
}

function Users({ of }) {
  return of.map((u, i) => (
    <Fragment key={u.name}>
      {i > 0 && ', '}
      {hrefOf(u) ? <Anchor inherit href={hrefOf(u)}>{labelOf(u)}</Anchor> : labelOf(u)}
    </Fragment>
  ))
}

export function CodeList() {
  const code = useApi('/api/code')
  return (
    <>
      <PageTitle>Code</PageTitle>
      <Loaded from={code}>
        {(all) => (all.length ? (
          <Table highlightOnHover>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Module</Table.Th><Table.Th ta="right">Latest</Table.Th>
                <Table.Th ta="right">Uses</Table.Th><Table.Th ta="right">Of older versions</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {all.map((c) => (
                <Table.Tr key={c.name}>
                  <Table.Td><Anchor href={pathTo('code', c.name)}>{c.name}</Anchor></Table.Td>
                  <Table.Td ta="right" className="number">v{c.version}</Table.Td>
                  <Table.Td ta="right" className="number">{c.uses}</Table.Td>
                  <Table.Td ta="right" className="number">{c.outdated}</Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        ) : <Text c="dimmed">No code yet. Add a file with: project.code.set(&apos;name&apos;, &apos;file.py&apos;)</Text>)}
      </Loaded>
    </>
  )
}

export function CodePage({ name, version }) {
  const code = useApi(`/api/code/${encodeURIComponent(name)}${version ? `?version=${encodeURIComponent(version)}` : ''}`)
  return (
    <Loaded from={code}>
      {(c) => (
        <Stack gap="lg">
          <Title order={1} size="h2">{c.name} <Text span inherit c="dimmed" fw={400}>v{c.version}</Text></Title>
          <Stack gap="xs" component="section">
            <Title order={2} size="h4">Versions</Title>
            <Group gap="md">
              {c.versions.map((v) => (
                <Text key={v.version} size="sm">
                  <Anchor inherit fw={v.version === c.version ? 700 : undefined} href={pathTo('code', c.name, v.version)}
                    aria-current={v.version === c.version ? 'page' : undefined}>v{v.version}</Anchor>{' '}
                  <Text span inherit c="dimmed">{v.uses === 1 ? '1 use' : `${v.uses} uses`}</Text>
                </Text>
              ))}
            </Group>
          </Stack>
          <Stack gap="xs" component="section">
            <Title order={2} size="h4">Used by</Title>
            {c.used_by.length ? (
              <div>
                <Fields of={Object.fromEntries(KINDS.map(([kind, label]) => {
                  const users = c.used_by.filter((u) => u.kind === kind)
                  return [label, users.length ? <Users of={users} /> : null]
                }))} />
              </div>
            ) : <Text size="sm" c="dimmed">Nothing uses this version</Text>}
          </Stack>
          {c.imports.length > 0 && (
            <Stack gap="xs" component="section">
              <Title order={2} size="h4">Imports</Title>
              <Text size="sm"><Users of={c.imports.map((i) => ({ kind: 'code', name: `${i.name}/${i.version}` }))} /></Text>
            </Stack>
          )}
          <Stack gap="xs" component="section">
            <Title order={2} size="h4">Code</Title>
            <Source text={c.code} />
          </Stack>
          <MentionsOf target={refOf('code', c.name)} />
        </Stack>
      )}
    </Loaded>
  )
}
