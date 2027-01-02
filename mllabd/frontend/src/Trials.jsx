import { useState } from 'react'
import {
  Anchor, Badge, Code, Group, SegmentedControl, Stack, Switch, Table, Text, TextInput, Title,
  UnstyledButton,
} from '@mantine/core'
import { useSessionStorage } from '@mantine/hooks'
import { useApi } from './api.js'
import {
  Fields, Loaded, MentionsOf, PageTitle, shortName, specFields, Status, usePages, When,
} from './common.jsx'
import { builtOf, meansOf, seconds } from './format.js'
import { pathTo, refOf } from './refs.js'

const score = (value) => (value == null ? '' : value.toFixed(5))

function About({ e }) {
  return (
    <Group gap="lg" mb="md">
      <Text size="sm">Experimenter <Anchor inherit href={pathTo('experimenters', e.name)}>{e.name}</Anchor></Text>
      {e.title && <Text size="sm">{e.title}</Text>}
      <Text size="sm">Data <Anchor inherit href={pathTo('datasets', e.data_name, e.data_version)}>{e.data_name} v{e.data_version}</Anchor></Text>
      {e.pipeline_version != null && (
        <Text size="sm">Pipeline <Anchor inherit href={pathTo('pipeline', e.pipeline_version)}>v{e.pipeline_version}</Anchor></Text>
      )}
      {e.collectors.length > 0 && (
        <Text size="sm">Collectors {e.collectors.map((c) => c.name).join(', ')}</Text>
      )}
    </Group>
  )
}

function compare(a, b, { key, down }) {
  const [x, y] = [key(a), key(b)]
  if (x == null || y == null) return (x == null) - (y == null)
  const order = typeof x === 'string' ? x.localeCompare(y) : x - y
  return down ? -order : order
}

export function TrialList({ experimenter }) {
  const trials = useApi(`/api/trials?experimenter=${encodeURIComponent(experimenter)}`)
  const [search, setSearch] = useSessionStorage({ key: 'trials:search', defaultValue: '' })
  const [ran, setRan] = useSessionStorage({ key: 'trials:ran', defaultValue: true })
  const [sort, setSort] = useState(null)
  const paged = usePages('trials')
  return (
    <>
      <PageTitle>Trials</PageTitle>
      <Loaded from={trials}>
        {({ experimenters, experimenter: e, folds, trials: all }) => {
          const metrics = e?.metrics ?? []
          const complete = (t, m) => t.scores[m]?.folds >= folds
          const columns = {
            name: (t) => t.name,
            state: (t) => t.state,
            ...Object.fromEntries(metrics.map((m) => [`score:${m}`, (t) => (complete(t, m) ? t.scores[m].test : null)])),
            processor: (t) => shortName(t.processor),
            grp: (t) => t.grp,
            pipeline: (t) => t.pipeline_version,
          }
          const by = sort && columns[sort.column] ? sort
            : metrics.length ? { column: `score:${metrics[0]}`, down: true } : { column: 'name', down: false }
          const words = search.toLowerCase().split(/\s+/).filter(Boolean)
          const shown = all
            .filter((t) => !ran || !e || t.ran)
            .filter((t) => {
              const text = [t.name, t.processor, t.grp, t.desc].join(' ').toLowerCase()
              return words.every((w) => text.includes(w))
            })
            .sort((a, b) => compare(a, b, { key: columns[by.column], down: by.down }))
          const { rows, bar } = paged(shown, e?.name, ran, words, by.column, by.down)
          const head = (column, label, align) => (
            <Table.Th ta={align} aria-sort={by.column === column ? (by.down ? 'descending' : 'ascending') : undefined}>
              <UnstyledButton
                fz="sm" fw={600} className="nowrap"
                onClick={() => setSort({ column, down: by.column === column ? !by.down : column.startsWith('score:') })}
              >
                {label}{by.column === column && (by.down ? ' ↓' : ' ↑')}
              </UnstyledButton>
            </Table.Th>
          )
          return (
            <>
              {experimenters.length > 1 && (
                <SegmentedControl
                  mb="sm" value={e.name} data={experimenters} aria-label="Experimenter"
                  onChange={(name) => { window.location.hash = `#/trials?exp=${encodeURIComponent(name)}` }}
                />
              )}
              {e && <About e={e} />}
              <Group mb="sm">
                <TextInput
                  flex={1} value={search} onChange={(ev) => setSearch(ev.currentTarget.value)}
                  placeholder="Search names, processors, groups" aria-label="Search Trials"
                />
                {e && <Switch checked={ran} onChange={(ev) => setRan(ev.currentTarget.checked)} label="Only Trials run here" />}
                <Text size="sm" c="dimmed">{shown.length} of {all.length}</Text>
              </Group>
              <Table.ScrollContainer minWidth={760}>
                <Table highlightOnHover verticalSpacing={6}>
                  <Table.Thead>
                    <Table.Tr>
                      {head('name', 'Trial')}
                      {metrics.map((m) => <SortHead key={m}>{head(`score:${m}`, m, 'right')}</SortHead>)}
                      {e && head('state', 'Status')}
                      {head('processor', 'Processor')}
                      {head('grp', 'Group')}
                      {head('pipeline', 'Pipeline', 'right')}
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {rows.map((t) => (
                      <Table.Tr key={t.name}>
                        <Table.Td>
                          <Anchor href={pathTo('trials', t.name)} size="sm">{t.name}</Anchor>
                          {t.desc && <Text size="xs" c="dimmed" lineClamp={1}>{t.desc}</Text>}
                        </Table.Td>
                        {metrics.map((m) => (
                          <Table.Td key={m} ta="right" className="number nowrap">
                            {score(t.scores[m]?.test)}
                            {t.scores[m] && !complete(t, m) && <Text size="xs" c="dimmed">{t.scores[m].folds}/{folds} folds</Text>}
                          </Table.Td>
                        ))}
                        {e && (
                          <Table.Td>
                            <Group gap="xs" wrap="nowrap">
                              <Status value={t.state} />
                              {t.state !== 'done' && t.ran && <Text size="xs" c="dimmed" className="nowrap">{t.folds}/{folds}</Text>}
                              {t.reproducible === false && <Badge variant="outline" color="gray" tt="none" radius="sm">not reproducible</Badge>}
                            </Group>
                          </Table.Td>
                        )}
                        <Table.Td><Text size="sm" className="nowrap" title={t.processor}>{shortName(t.processor)}</Text></Table.Td>
                        <Table.Td><Text size="sm">{t.grp}</Text></Table.Td>
                        <Table.Td ta="right" className="number">{t.pipeline_version != null && `v${t.pipeline_version}`}</Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              </Table.ScrollContainer>
              {bar}
              {!shown.length && <Text c="dimmed" mt="md">No Trials</Text>}
            </>
          )
        }}
      </Loaded>
    </>
  )
}

const SortHead = ({ children }) => children

const foldsOf = (run) => (run.total == null ? `${builtOf(run)} folds` : `${builtOf(run)}/${run.total} folds`)

export function RunLine({ run }) {
  return (
    <Group gap="sm">
      <Anchor size="sm" href={pathTo('experimenters', run.experimenter)}>{run.experimenter}</Anchor>
      {meansOf(run).map((v, i) => v != null && (
        <Text key={run.metrics[i]} size="sm">{run.metrics[i]} <span className="number">{score(v)}</span></Text>
      ))}
      <Text size="sm" c="dimmed">{foldsOf(run)}</Text>
    </Group>
  )
}

function Run({ run }) {
  const errors = run.folds.filter((f) => f.error)
  const means = meansOf(run)
  const inner = run.folds.some((f) => f.inner_idx > 0)
  return (
    <Stack gap="xs" component="section">
      <Group gap="sm">
        <Title order={2} size="h4">
          <Anchor inherit href={pathTo('experimenters', run.experimenter)}>{run.experimenter}</Anchor>
        </Title>
        <Text size="sm" c="dimmed">{foldsOf(run)}</Text>
        {run.reproducible === false && <Badge variant="outline" color="gray" tt="none" radius="sm">not reproducible</Badge>}
      </Group>
      <Table.ScrollContainer minWidth={560}>
        <Table verticalSpacing={4}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Fold</Table.Th><Table.Th>Status</Table.Th>
              {run.metrics.map((m) => <Table.Th key={m} ta="right">{m}</Table.Th>)}
              <Table.Th ta="right">Fit time</Table.Th><Table.Th ta="right">Data</Table.Th>
              <Table.Th ta="right">Pipeline</Table.Th><Table.Th ta="right">Recorded</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {run.folds.map((f) => (
              <Table.Tr key={`${f.outer_idx}-${f.inner_idx}`}>
                <Table.Td className="number">{f.outer_idx}{inner && `.${f.inner_idx}`}</Table.Td>
                <Table.Td><Status value={f.status} /></Table.Td>
                {run.metrics.map((m) => <Table.Td key={m} ta="right" className="number">{score(f.scores[m])}</Table.Td>)}
                <Table.Td ta="right" className="number">{seconds(f.fit_time)}</Table.Td>
                <Table.Td ta="right" className="number">{f.data_version != null && `v${f.data_version}`}</Table.Td>
                <Table.Td ta="right" className="number">{f.pipeline_version != null && `v${f.pipeline_version}`}</Table.Td>
                <Table.Td ta="right"><When at={f.recorded_at} /></Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
          {run.folds.length > 1 && !inner && means.some((v) => v != null) && (
            <Table.Tfoot>
              <Table.Tr>
                <Table.Th>Mean</Table.Th><Table.Th />
                {means.map((v, i) => <Table.Th key={run.metrics[i]} ta="right" className="number">{score(v)}</Table.Th>)}
                <Table.Th colSpan={4} />
              </Table.Tr>
            </Table.Tfoot>
          )}
        </Table>
      </Table.ScrollContainer>
      {errors.map((f) => (
        <Stack key={`${f.outer_idx}-${f.inner_idx}`} gap={4}>
          <Text size="sm" c="red">Fold {f.outer_idx}: {f.error.type}: {f.error.message}</Text>
          <Code block>{f.error.traceback}</Code>
        </Stack>
      ))}
    </Stack>
  )
}

export function TrialPage({ name }) {
  const trial = useApi(`/api/trials/${encodeURIComponent(name)}`)
  return (
    <Loaded from={trial}>
      {(t) => (
        <Stack gap="lg">
          <Title order={1} size="h2">{t.name}</Title>
          <Fields of={{
            ...specFields(t),
            Group: t.grp,
            Tags: Array.isArray(t.tag) ? t.tag.join(', ') : t.tag,
            Pipeline: t.pipeline_version != null && <Anchor inherit href={pathTo('pipeline', t.pipeline_version)}>v{t.pipeline_version}</Anchor>,
            'Derived from': t.src_trial && <Anchor inherit href={pathTo('trials', t.src_trial)}>{t.src_trial}</Anchor>,
            'Promoted to': t.promoted.length > 0 && t.promoted.map((p) => (
              <div key={`${p.trainer}/${p.predictor}`}>
                <Anchor inherit href={pathTo('trainers', p.trainer)}>{p.trainer}</Anchor> as {p.predictor} ({p.status})
              </div>
            )),
          }}
          />
          {t.runs.length ? t.runs.map((r) => <Run key={r.experimenter} run={r} />) : <Text c="dimmed">Not run yet</Text>}
          <MentionsOf target={refOf('trial', t.name)} />
        </Stack>
      )}
    </Loaded>
  )
}
