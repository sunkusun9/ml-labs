import { useState } from 'react'
import {
  Anchor, Button, CloseButton, FileButton, Group, Paper, Select, SegmentedControl, Stack, Table,
  Text, Textarea, TextInput, Title,
} from '@mantine/core'
import { useSessionStorage } from '@mantine/hooks'
import { post, useApi } from './api.js'
import { SettingsSwitch } from './ChartSettings.jsx'
import { Loaded, Mentions, PageTitle, Problem, Status, usePages, When } from './common.jsx'
import { hasResults, Written } from './Probes.jsx'

const CLOSED = ['supported', 'rejected', 'inconclusive']

const FILTERS = {
  all: () => true,
  open: (i) => i.status === 'open',
  closed: (i) => i.status !== 'open',
}

export function IssueList({ refTo }) {
  const [filter, setFilter] = useSessionStorage({ key: 'issues:filter', defaultValue: 'all' })
  const [search, setSearch] = useState('')
  const issues = useApi(`/api/issues?ref=${encodeURIComponent(refTo)}`)
  const paged = usePages('issues')
  return (
    <>
      <PageTitle right={<Button component="a" href="#/issues/new">New issue</Button>}>Issues</PageTitle>
      {refTo && (
        <Group mb="md" gap="xs">
          <Text size="sm">Mentioning <span className="number">{refTo}</span></Text>
          <CloseButton component="a" href="#/issues" size="sm" aria-label="Show every issue" />
        </Group>
      )}
      <Loaded from={issues}>
        {(all) => {
          const words = search.toLowerCase().split(/\s+/).filter(Boolean)
          const shown = all.filter(FILTERS[filter]).filter((i) => {
            const text = `#${i.id} ${i.title}`.toLowerCase()
            return words.every((w) => text.includes(w))
          })
          const { rows, bar } = paged(shown, refTo, filter, words)
          return (
            <>
              <Group mb="sm">
                <SegmentedControl
                  value={filter} onChange={setFilter}
                  data={[
                    { value: 'all', label: `All ${all.length}` },
                    { value: 'open', label: `Open ${all.filter(FILTERS.open).length}` },
                    { value: 'closed', label: `Closed ${all.filter(FILTERS.closed).length}` },
                  ]}
                />
                <TextInput
                  value={search} onChange={(e) => setSearch(e.currentTarget.value)}
                  placeholder="Search titles" aria-label="Search titles" flex={1}
                />
              </Group>
              <Table highlightOnHover>
                <Table.Tbody>
                  {rows.map((i) => (
                    <Table.Tr key={i.id}>
                      <Table.Td w={1}><Status value={i.status} /></Table.Td>
                      <Table.Td w={1} ta="right"><Text size="sm" c="dimmed" className="number nowrap">#{i.id}</Text></Table.Td>
                      <Table.Td><Anchor href={`#/issues/${i.id}`}>{i.title}</Anchor></Table.Td>
                      <Table.Td w={150} visibleFrom="sm" ta="right"><When at={i.created} /></Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
              {bar}
              {!shown.length && <Text c="dimmed" mt="md">No issues</Text>}
            </>
          )
        }}
      </Loaded>
    </>
  )
}

function Composer({ draft, label, actions, send, withTitle = false }) {
  const [title, setTitle, clearTitle] = useSessionStorage({ key: `${draft}:title`, defaultValue: '' })
  const [text, setText, clearText] = useSessionStorage({ key: `${draft}:text`, defaultValue: '' })
  const [files, setFiles] = useState([])
  const [action, setAction] = useState(actions[0].value)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const chosen = actions.find((a) => a.value === action) ?? actions[0]

  const attach = (added) => setFiles((now) => [
    ...now, ...added.map((file) => ({ key: crypto.randomUUID(), file, name: file.name.replace(/[\s/\\()<>[\]{}]+/g, '_') })),
  ])
  const paste = (e) => {
    const images = [...e.clipboardData.files]
    if (!images.length || e.clipboardData.types.includes('text/plain')) return
    e.preventDefault()
    const stamp = new Date().toISOString().replace(/\D/g, '').slice(0, 14)
    attach(images.map((f, i) => new File([f], `pasted-${stamp}${i ? `-${i}` : ''}.${f.type.split('/')[1]}`, { type: f.type })))
  }
  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const done = await send(chosen, { title, text, files })
      clearTitle()
      clearText()
      setFiles([])
      setAction(actions[0].value)
      done()
    } catch (problem) {
      setError(problem.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Paper withBorder p="md" component="form" onSubmit={submit}>
      <Stack gap="sm">
        {withTitle && (
          <TextInput label="Title" required value={title} onChange={(e) => setTitle(e.currentTarget.value)} />
        )}
        <Textarea
          label={label} autosize minRows={5} value={text} onPaste={paste}
          onChange={(e) => setText(e.currentTarget.value)}
          description="Markdown. Link records with @trial:name, @issue:3, @data:name. @probe:name/key on a line of its own shows a result of a probe, such as a chart, and {{probe:name/key}} writes its value into the text. Paste an image to attach it."
        />
        {files.map((f) => (
          <Group key={f.key} gap="xs">
            <TextInput
              size="xs" flex={1} value={f.name} aria-label="File name"
              onChange={(e) => {
                const name = e.currentTarget.value
                setFiles((now) => now.map((x) => (x.key === f.key ? { ...x, name } : x)))
              }}
            />
            <CloseButton
              size="sm" aria-label={`Remove ${f.name}`}
              onClick={() => setFiles((now) => now.filter((x) => x.key !== f.key))}
            />
          </Group>
        ))}
        {error && <Problem>{error}</Problem>}
        <Group justify="space-between">
          <FileButton onChange={attach} multiple>
            {(props) => <Button {...props} variant="default">Attach files</Button>}
          </FileButton>
          <Group gap="xs">
            {actions.length > 1 && (
              <Select
                data={actions.map(({ value, label: name }) => ({ value, label: name }))}
                value={chosen.value} onChange={setAction} allowDeselect={false} aria-label="Action"
              />
            )}
            <Button type="submit" loading={busy}>{actions.length > 1 ? 'Save' : chosen.label}</Button>
          </Group>
        </Group>
      </Stack>
    </Paper>
  )
}

export function IssueNew() {
  const send = async (_, { title, text, files }) => {
    const { id } = await post('/api/issues', { title, text }, files)
    return () => { window.location.hash = `#/issues/${id}` }
  }
  return (
    <>
      <PageTitle>New issue</PageTitle>
      <Composer draft="issue:new" label="Description" withTitle send={send} actions={[{ value: 'add', label: 'Create issue' }]} />
    </>
  )
}

function actionsFor(status) {
  const note = { value: 'note', label: 'Add a note' }
  if (status !== 'open') return [note, { value: 'reopen', label: 'Reopen' }]
  return [note, ...CLOSED.map((s) => ({ value: s, label: `Close as ${s}` }))]
}

export function IssuePage({ id }) {
  const issue = useApi(`/api/issues/${encodeURIComponent(id)}`)
  const send = async ({ value }, { text, files }) => {
    const closing = CLOSED.includes(value)
    await post(`/api/issues/${id}/${closing ? 'close' : value}`, { text, status: closing ? value : '' }, files)
    return issue.reload
  }
  return (
    <Loaded from={issue}>
      {(i) => (
        <Stack gap="lg">
          <div>
            <Title order={1} size="h2"><Text span inherit c="dimmed" fw={400}>#{i.id}</Text> {i.title}</Title>
            <Group mt="xs" gap="sm">
              <Status value={i.status} />
              <When at={i.created} label="opened" />
              <When at={i.closed} label="closed" />
              {hasResults(i.parts) && <SettingsSwitch />}
            </Group>
          </div>
          <Written parts={i.parts} refs={i.refs} />
          <Mentions issues={i.mentioned_by} findings={i.findings} />
          <Composer key={i.status} draft={`issue:${i.id}`} label="Write" send={send} actions={actionsFor(i.status)} />
        </Stack>
      )}
    </Loaded>
  )
}
