import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { Anchor, Code, Group, Loader, Progress, Stack, Table, Text, Title } from '@mantine/core'
import { request, useApi } from './api.js'
import { Fields, Lines, Loaded, PageTitle, Problem, Status, When } from './common.jsx'
import { refHref } from './refs.js'
import { Source } from './Source.jsx'

const LIST_EVERY = 2000
const JOB_EVERY = 1000
const LOG_LIMIT = 500_000
const waiting = (job) => job.status === 'queued' || job.status === 'running'

const readable = (log) => log
  .replace(/\u001b\[[0-9;?]*[A-Za-z]/g, '')
  .replace(/[^\n]*\r(?!\n)/g, '')

function Took({ job }) {
  if (!job.started_at) return null
  const end = job.finished_at ? new Date(job.finished_at) : new Date()
  const s = Math.max(0, Math.round((end - new Date(job.started_at)) / 1000))
  const parts = [[Math.floor(s / 3600), 'h'], [Math.floor(s / 60) % 60, 'm'], [s % 60, 's']]
  const first = parts.findIndex(([n]) => n > 0)
  return (
    <Text size="sm" c="dimmed" className="number nowrap">
      {parts.slice(first < 0 ? 2 : first).map(([n, unit]) => `${n}${unit}`).join(' ')}
    </Text>
  )
}

export function JobList() {
  const jobs = useApi('/api/jobs')
  const { reload } = jobs
  useEffect(() => {
    const timer = setInterval(() => document.hidden || reload(), LIST_EVERY)
    return () => clearInterval(timer)
  }, [reload])
  return (
    <>
      <PageTitle>Jobs</PageTitle>
      <Loaded from={jobs}>
        {(all) => (all.length ? (
          <Table.ScrollContainer minWidth={600}>
            <Table highlightOnHover verticalSpacing="xs">
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Status</Table.Th><Table.Th>Job</Table.Th>
                  <Table.Th ta="right">Time</Table.Th><Table.Th ta="right">Asked</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {all.map((j) => (
                  <Table.Tr key={j.number}>
                    <Table.Td w={1}><Status value={j.status} /></Table.Td>
                    <Table.Td>
                      <Anchor href={`#/jobs/${j.number}`} lineClamp={2}>#{j.number} {j.title}</Anchor>
                      {j.error && <Text size="sm" c="dimmed" lineClamp={2}>{j.error.type}: {j.error.message}</Text>}
                    </Table.Td>
                    <Table.Td ta="right"><Took job={j} /></Table.Td>
                    <Table.Td w={150} ta="right"><When at={j.created_at} /></Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
        ) : <Text c="dimmed">No jobs</Text>)}
      </Loaded>
    </>
  )
}

function useJob(number) {
  const [state, setState] = useState({ job: null, log: '', cut: false, error: null })
  useEffect(() => {
    let current = true
    let timer
    let after = 0
    const ask = async () => {
      let wait = JOB_EVERY
      try {
        const job = await request(`/api/jobs/${encodeURIComponent(number)}?after=${after}`)
        if (!current) return
        const more = job.log_end > after
        after = job.log_end
        setState((s) => {
          const log = s.log + job.log
          return { job, log: log.slice(-LOG_LIMIT), cut: s.cut || log.length > LOG_LIMIT, error: null }
        })
        if (!waiting(job)) {
          if (!more) return
          wait = 0
        }
      } catch (e) {
        if (!current) return
        setState((s) => ({ ...s, error: e.message }))
      }
      timer = setTimeout(ask, wait)
    }
    ask()
    return () => { current = false; clearTimeout(timer) }
  }, [number])
  return state
}

function Running({ job }) {
  const { done, total, workers } = job.progress ?? {}
  return (
    <Stack gap="xs" component="section">
      <Group justify="space-between">
        <Title order={2} size="h4">Progress</Title>
        {total > 0 && <Text className="number">{done} / {total}</Text>}
      </Group>
      <Progress value={total ? (100 * done) / total : 100} animated={!total} striped={!total}
        aria-label="Progress" />
      {workers?.map((w, i) => <Text key={i} className="number">{w}</Text>)}
    </Stack>
  )
}

function Log({ text, cut }) {
  const box = useRef(null)
  const atEnd = useRef(true)
  useLayoutEffect(() => {
    if (atEnd.current && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [text])
  return (
    <Stack gap="xs" component="section">
      <Title order={2} size="h4">Log</Title>
      {cut && <Text size="sm" c="dimmed">Only the end is shown</Text>}
      {text ? (
        <Code block ref={box} className="log" tabIndex={0} onScroll={({ currentTarget: b }) => {
          atEnd.current = b.scrollHeight - b.scrollTop - b.clientHeight < 24
        }}>{readable(text)}</Code>
      ) : <Text c="dimmed">Nothing yet</Text>}
    </Stack>
  )
}

export function JobPage({ number }) {
  const { job, log, cut, error } = useJob(number)
  if (!job) return error ? <Problem>{error}</Problem> : <Loader size="sm" />
  const { args, result } = job
  return (
    <Stack gap="lg">
      {error && <Problem>{error}</Problem>}
      <div>
        <Title order={1} size="h2">#{job.number} {job.title}</Title>
        <Group mt="xs" gap="sm">
          <Status value={job.status} /><When at={job.started_at ?? job.created_at} /><Took job={job} />
        </Group>
      </div>
      {job.error && <Problem>{job.error.type}: {job.error.message}</Problem>}
      {job.status === 'running' && <Running job={job} />}
      {result?.probe && (
        <Stack gap="xs" component="section">
          <Title order={2} size="h4">Results</Title>
          <Lines of={result.values} />
          <Anchor href={refHref(`@${result.probe}`)} size="sm">@{result.probe}</Anchor>
        </Stack>
      )}
      <Log text={log} cut={cut} />
      {args.experimenter && (
        <div><Fields of={{
          Experimenter: <Anchor size="sm" href={`#/experimenters/${encodeURIComponent(args.experimenter)}`}>{args.experimenter}</Anchor>,
          Trials: args.trials?.join(', '),
          Nodes: args.nodes?.join(', '),
          Rebuild: args.rebuild && 'yes',
          Workers: args.n_jobs,
          GPU: args.gpu?.join(', '),
        }} /></div>
      )}
      {args.code && (
        <Stack gap="xs" component="section"><Title order={2} size="h4">Code</Title><Source text={args.code} /></Stack>
      )}
    </Stack>
  )
}
