import { useMemo } from 'react'
import { Alert, Anchor, Badge, Group, Loader, Stack, Text, Title } from '@mantine/core'

const STATUS_COLORS = {
  open: 'blue', supported: 'green', rejected: 'red', inconclusive: 'gray',
  running: 'blue', done: 'green', error: 'red',
}

export function refHref(ref) {
  const [, kind, braced, plain] = ref.match(/^@([a-z]+):(?:\{(.+)\}|(.+))$/)
  const target = braced ?? plain
  if (kind === 'issue') return `#/issues/${target}`
  if (kind === 'probe') return `#/probes/${target.split('/').map(encodeURIComponent).join('/')}`
  if (kind === 'file') {
    const [id, name = ''] = target.split('/')
    return `/api/issues/${id}/files/${encodeURIComponent(name)}`
  }
  return `#/issues?ref=${encodeURIComponent(ref)}`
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
      {value}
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

export function Mentions({ issues }) {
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
