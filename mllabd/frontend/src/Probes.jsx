import { lazy, Suspense, useState } from 'react'
import {
  Anchor, Box, Code, Group, Image, Loader, Modal, Paper, SegmentedControl, Stack, Table, Text, Title,
} from '@mantine/core'
import { useApi } from './api.js'
import { FollowSwitch, useChartSettings } from './ChartSettings.jsx'
import { Loaded, Markdown, Mentions, PageTitle, Problem, Status, usePages, When } from './common.jsx'
import { seconds } from './format.js'
import { readProbe, readRef, refHref } from './refs.js'
import { Sized } from './Sized.jsx'
import { Source } from './Source.jsx'
import { VISUALS } from './visuals.js'

const Chart = lazy(() => import('./Chart.jsx'))

const pathOf = (p) => `${encodeURIComponent(p.name)}/${p.number}`

export function Pairs({ of }) {
  return Object.entries(of).map(([key, text]) => (
    <Text key={key} size="sm" lineClamp={2} className="number">
      <Text span inherit c="dimmed">{key}</Text> {text}
    </Text>
  ))
}

function Results({ probe: p, onOpen }) {
  return Object.entries(p.values).map(([key, text]) => {
    const opens = p.opens[key]
    if (!opens) return <Pairs key={key} of={{ [key]: text }} />
    if (opens.kind === 'file') {
      return (
        <Text key={key} size="sm" className="number">
          <Text span inherit c="dimmed">{key}</Text>{' '}
          <Anchor inherit href={`${probeApi(p.name, p.number)}/files/${encodeURIComponent(opens.file)}`}>{opens.file}</Anchor>
        </Text>
      )
    }
    return (
      <Text key={key} size="sm" className="number">
        <Text span inherit c="dimmed">{key}</Text>{' '}
        <Anchor component="button" type="button" inherit onClick={() => onOpen({ probe: p, name: key })} aria-haspopup="dialog">
          {opens.kind}{opens.chart && ` · ${VISUALS[opens.chart]?.label ?? opens.chart}`}
        </Anchor>
      </Text>
    )
  })
}

function Opened({ probe: p, name }) {
  const base = probeApi(p.name, p.number)
  const value = useApi(`${base}/value?key=${encodeURIComponent(name)}`)
  return <Loaded from={value}>{(v) => <ValueBody base={base} value={v} />}</Loaded>
}

function ResultWindow({ of, onClose }) {
  return (
    <Modal
      opened={of != null} onClose={onClose} size={1000} transitionProps={{ duration: 0 }}
      title={of && (
        <Group gap="sm">
          <Text fw={600}>{of.name}</Text>
          <Anchor size="sm" href={`#/probes/${pathOf(of.probe)}`}>{of.probe.name}/{of.probe.number}</Anchor>
        </Group>
      )}
    >
      {of && <Opened probe={of.probe} name={of.name} />}
    </Modal>
  )
}

export function ProbeList({ name }) {
  const probes = useApi('/api/probes')
  const [opened, setOpened] = useState(null)
  const paged = usePages('probes')
  return (
    <>
      <ResultWindow of={opened} onClose={() => setOpened(null)} />
      <PageTitle right={name && <Anchor href="#/probes">All probes</Anchor>}>{name ?? 'Probes'}</PageTitle>
      <Loaded from={probes}>
        {(all) => {
          const shown = name ? all.filter((p) => p.name === name) : all
          if (!shown.length) return <Text c="dimmed">No probes</Text>
          const { rows, bar } = paged(shown, name)
          return (
            <>
              <Table.ScrollContainer minWidth={700}>
                <Table highlightOnHover verticalSpacing="xs">
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Status</Table.Th><Table.Th>Probe</Table.Th><Table.Th>Arguments</Table.Th>
                      <Table.Th>Results</Table.Th><Table.Th ta="right">Time</Table.Th><Table.Th ta="right">Started</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {rows.map((p) => (
                      <Table.Tr key={pathOf(p)}>
                        <Table.Td w={1}><Status value={p.status} /></Table.Td>
                        <Table.Td><Anchor href={`#/probes/${pathOf(p)}`}>{p.name}/{p.number}</Anchor></Table.Td>
                        <Table.Td><Pairs of={p.params} /></Table.Td>
                        <Table.Td><Results probe={p} onOpen={setOpened} /></Table.Td>
                        <Table.Td ta="right"><Text size="sm" className="number">{seconds(p.elapsed)}</Text></Table.Td>
                        <Table.Td w={150} ta="right"><When at={p.started_at} /></Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              </Table.ScrollContainer>
              {bar}
            </>
          )
        }}
      </Loaded>
    </>
  )
}

export const probeApi = (name, number) => `/api/probes/${encodeURIComponent(name)}/${encodeURIComponent(number)}`

function Value({ base, value: v }) {
  return (
    <Paper withBorder p="md">
      <Text fw={600} mb="xs">{v.key}</Text>
      <ValueBody base={base} value={v} />
    </Paper>
  )
}

function TableOrChart({ base, value: v }) {
  const settings = useChartSettings()
  const [shown, setShown] = useState(v.view && VISUALS[v.view.kind] ? 'Chart' : 'Table')
  return (
    <Stack gap="sm">
      {settings && (
        <SegmentedControl
          size="xs" w="fit-content" data={['Table', 'Chart']} value={shown} onChange={setShown}
          aria-label={`How to show ${v.key}`}
        />
      )}
      {shown === 'Table' ? (
        <>
          {v.view && !VISUALS[v.view.kind] && (
            <Text size="sm" c="dimmed">This result asks for the chart {v.view.kind}, which this mllabd does not have</Text>
          )}
          <Sized url={`${base}/value?key=${encodeURIComponent(v.key)}`} first={v} rows={v.rows} columns={v.columns}>
            {({ html, error }) => (error ? <Problem>{error}</Problem>
              : <div className="markdown scroll" dangerouslySetInnerHTML={{ __html: html }} />)}
          </Sized>
        </>
      ) : (
        <Suspense fallback={<Loader size="sm" />}>
          <Chart url={`${base}/data?key=${encodeURIComponent(v.key)}`} view={v.view} name={v.key} />
        </Suspense>
      )}
    </Stack>
  )
}

export function ValueBody({ base, value: v }) {
  const href = v.file && `${base}/files/${encodeURIComponent(v.file)}`
  return (
    <>
      {v.error && <Problem>{v.error}</Problem>}
      {v.text != null && <Text className="number wrap">{v.text}</Text>}
      {v.kind === 'figure' && <Image src={href} alt={v.key} w="auto" maw="100%" />}
      {v.html && <TableOrChart base={base} value={v} />}
      {href && v.kind !== 'figure' && !v.html && <Anchor href={href} download={v.kind === 'file' ? undefined : v.file}>{v.file}</Anchor>}
    </>
  )
}

export function Result({ text }) {
  const { name, number, key } = readProbe(readRef(text).target)
  const base = probeApi(name, number)
  const value = useApi(`${base}/value?key=${encodeURIComponent(key)}`)
  return (
    <Paper withBorder p="md" my="md">
      <Anchor href={refHref(text)} size="sm" className="number">{text}</Anchor>
      <Box mt="sm"><Loaded from={value}>{(v) => <ValueBody base={base} value={v} />}</Loaded></Box>
    </Paper>
  )
}

export const hasResults = (parts) => parts.some((p) => p.ref)

export function Written({ parts, refs }) {
  return (
    <FollowSwitch>
      <div>{parts.map((p, i) => (p.ref ? <Result key={i} text={p.ref} /> : <Markdown key={i} html={p.html} refs={refs} />))}</div>
    </FollowSwitch>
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
          <Stack gap="xs" component="section"><Title order={2} size="h4">Code</Title><Source text={p.code} /></Stack>
        </Stack>
      )}
    </Loaded>
  )
}
