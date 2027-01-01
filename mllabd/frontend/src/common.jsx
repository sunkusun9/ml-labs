import { useMemo } from 'react'
import { Alert, Anchor, Badge, Group, Loader, Stack, Table, Text, Title } from '@mantine/core'
import { useApi } from './api.js'
import { pathTo, refHref } from './refs.js'

const STATUS_COLORS = {
  open: 'blue', supported: 'green', rejected: 'red', inconclusive: 'gray',
  running: 'blue', done: 'green', error: 'red', partial: 'yellow', not_started: 'gray',
  mismatched: 'orange', not_built: 'gray', empty: 'yellow',
  built: 'green', trained: 'green', init: 'gray', retired: 'gray',
  confirmed: 'green', tentative: 'yellow', overturned: 'red',
  queued: 'gray', failed: 'red', stopped: 'yellow', interrupted: 'yellow',
}

function localTime(at) {
  return new Date(at).toLocaleString('sv-SE', { dateStyle: 'short', timeStyle: 'short' })
}

function prepare(html, refs) {
  const known = refs.filter((r) => /^@[a-z]+:./.test(r)).sort((a, b) => b.length - a.length)
    .map((r) => r.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  const page = new DOMParser().parseFromString(html, 'text/html')
  for (const heading of page.querySelectorAll('h2')) {
    heading.textContent = heading.textContent.replace(
      /\((\d{4}-\d\d-\d\dT[\d:]+\+00:00)\)$/, (_, at) => `· ${localTime(at)}`)
  }
  if (!known.length) return page.body.innerHTML
  const pattern = new RegExp(`(${known.join('|')})`)
  const walker = page.createTreeWalker(page.body, NodeFilter.SHOW_TEXT)
  const texts = []
  while (walker.nextNode()) {
    if (!walker.currentNode.parentElement.closest('a, code')) texts.push(walker.currentNode)
  }
  for (const text of texts) {
    const pieces = text.data.split(pattern)
    if (pieces.length === 1) continue
    text.replaceWith(...pieces.map((piece, i) => {
      if (i % 2 === 0) return piece
      const link = page.createElement('a')
      link.className = 'ref'
      link.setAttribute('href', refHref(piece))
      link.textContent = piece
      return link
    }))
  }
  return page.body.innerHTML
}

export function Markdown({ html, refs }) {
  const prepared = useMemo(() => prepare(html, refs), [html, refs])
  return <article className="markdown" dangerouslySetInnerHTML={{ __html: prepared }} />
}

export function Status({ value }) {
  return (
    <Badge color={STATUS_COLORS[value] ?? 'gray'} variant="light" tt="none" radius="sm" w={108}>
      {value.replace('_', ' ')}
    </Badge>
  )
}

export function When({ at, label }) {
  if (!at) return null
  return (
    <Text component="time" dateTime={at} size="sm" c="dimmed" className="number nowrap">
      {label} {localTime(at)}
    </Text>
  )
}

export function PageTitle({ children, right }) {
  return (
    <Group justify="space-between" mb="md">
      <Title order={1} size="h2">{children}</Title>
      {right}
    </Group>
  )
}

export function Problem({ children }) {
  return <Alert color="red" role="alert">{children}</Alert>
}

export function Loaded({ from, children }) {
  if (from.error) return <Problem>{from.error}</Problem>
  return from.data ? children(from.data) : <Loader size="sm" />
}

export function MentionsOf({ target }) {
  const issues = useApi(`/api/issues?ref=${encodeURIComponent(target)}`)
  const findings = useApi(`/api/findings?ref=${encodeURIComponent(target)}`)
  return issues.data && findings.data ? <Mentions issues={issues.data} findings={findings.data} /> : null
}

export function Fields({ of }) {
  const shown = Object.entries(of).filter(([, value]) => value != null && value !== '' && value !== false)
  return (
    <Table withRowBorders={false} verticalSpacing={4} w="auto" className="fields">
      <Table.Tbody>
        {shown.map(([key, value]) => (
          <Table.Tr key={key}>
            <Table.Td valign="top"><Text size="sm" c="dimmed" className="nowrap">{key}</Text></Table.Td>
            <Table.Td><Text size="sm" component="div">{value}</Text></Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  )
}

export function CodeLinks({ text }) {
  return String(text).split(/(\bproject\.[a-z][a-z0-9_]*\.v[1-9][0-9]*\.\w+)/).map((piece, i) => {
    if (i % 2 === 0) return piece
    const [, name, version] = piece.split('.')
    return <Anchor key={i} inherit href={pathTo('code', name, version.slice(1))}>{piece}</Anchor>
  })
}

export function Lines({ of }) {
  const entries = Object.entries(of)
  if (!entries.length) return null
  return entries.map(([key, text]) => (
    <div key={key} className="number wrap"><Text span inherit c="dimmed">{key}</Text> <CodeLinks text={text} /></div>
  ))
}

export function specFields(spec) {
  return {
    Processor: <span className="number"><CodeLinks text={spec.processor} /></span>,
    Method: spec.method && <span className="number">{spec.method}</span>,
    Adapter: spec.adapter && <span className="number wrap"><CodeLinks text={spec.adapter} /></span>,
    Parameters: Object.keys(spec.params).length ? <Lines of={spec.params} /> : null,
    Inputs: Object.keys(spec.edges).length ? <Lines of={spec.edges} /> : null,
    Description: spec.desc,
  }
}

export const shortName = (processor) => processor?.split('.').pop()

export function size(bytes) {
  const units = ['B', 'KB', 'MB', 'GB']
  let i = 0
  while (bytes >= 1000 && i < units.length - 1) {
    bytes /= 1000
    i += 1
  }
  return `${i && bytes < 10 ? bytes.toFixed(1) : Math.round(bytes)} ${units[i]}`
}

export const seconds =(elapsed) => (
  elapsed == null ? '' : `${elapsed < 10 ? elapsed.toFixed(2) : Math.round(elapsed)} s`)

export function Mentions({ issues, findings }) {
  return (
    <>
      <FindingsAbout of={findings} />
      <IssuesAbout of={issues} />
    </>
  )
}

function FindingsAbout({ of }) {
  if (!of.length) return null
  return (
    <Stack gap="xs" component="section">
      <Title order={2} size="h4">Findings</Title>
      {of.map((f) => (
        <Group key={f.id} gap="sm" wrap="nowrap">
          <Status value={f.status} />
          <Anchor href={`#/findings/${f.id}`} size="sm">{f.conclusion}</Anchor>
        </Group>
      ))}
    </Stack>
  )
}

function IssuesAbout({ of: issues }) {
  if (!issues.length) return null
  return (
    <Stack gap="xs" component="section">
      <Title order={2} size="h4">Mentioned in</Title>
      {issues.map((i) => (
        <Group key={i.id} gap="sm" wrap="nowrap">
          <Status value={i.status} />
          <Anchor href={`#/issues/${i.id}`} size="sm">#{i.id} {i.title}</Anchor>
        </Group>
      ))}
    </Stack>
  )
}
