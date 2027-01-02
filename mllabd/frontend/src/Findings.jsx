import { useState } from 'react'
import { Anchor, Badge, Group, SegmentedControl, Select, Stack, Table, Text, TextInput, Title } from '@mantine/core'
import { useSessionStorage } from '@mantine/hooks'
import { useApi } from './api.js'
import { SettingsSwitch } from './ChartSettings.jsx'
import { Loaded, Mentions, PageTitle, Status, usePages, When } from './common.jsx'
import { hasResults, Written } from './Probes.jsx'

const STATUSES = ['confirmed', 'tentative', 'overturned']

function Tags({ of }) {
  return of.map((t) => <Badge key={t} variant="default" tt="none" radius="sm" fw={400}>{t}</Badge>)
}

export function FindingList() {
  const [status, setStatus] = useSessionStorage({ key: 'findings:status', defaultValue: 'all' })
  const [tag, setTag] = useSessionStorage({ key: 'findings:tag', defaultValue: null })
  const [search, setSearch] = useState('')
  const findings = useApi('/api/findings')
  const paged = usePages('findings')
  return (
    <>
      <PageTitle>Findings</PageTitle>
      <Loaded from={findings}>
        {(all) => {
          const tags = [...new Set(all.flatMap((f) => f.tags))].sort()
          const chosen = tags.includes(tag) ? tag : null
          const words = search.toLowerCase().split(/\s+/).filter(Boolean)
          const found = all.filter((f) => {
            const text = `${f.id} ${f.conclusion}`.toLowerCase()
            return (!chosen || f.tags.includes(chosen)) && words.every((w) => text.includes(w))
          })
          const shown = found.filter((f) => status === 'all' || f.status === status)
          const { rows, bar } = paged(shown, status, chosen, words)
          return (
            <>
              <Group mb="sm">
                <SegmentedControl
                  value={status} onChange={setStatus}
                  data={[
                    { value: 'all', label: `All ${found.length}` },
                    ...STATUSES.map((s) => ({
                      value: s, label: `${s[0].toUpperCase()}${s.slice(1)} ${found.filter((f) => f.status === s).length}`,
                    })),
                  ]}
                />
                <Select
                  data={tags} value={chosen} onChange={setTag} clearable w={170}
                  placeholder="Any tag" aria-label="Tag"
                />
                <TextInput
                  value={search} onChange={(e) => setSearch(e.currentTarget.value)}
                  placeholder="Search conclusions" aria-label="Search conclusions" flex={1} miw={160}
                />
              </Group>
              <Table highlightOnHover>
                <Table.Tbody>
                  {rows.map((f) => (
                    <Table.Tr key={f.id}>
                      <Table.Td w={1}><Status value={f.status} /></Table.Td>
                      <Table.Td w={1} ta="right"><Text size="sm" c="dimmed" className="number nowrap">{f.id}</Text></Table.Td>
                      <Table.Td><Anchor href={`#/findings/${f.id}`}>{f.conclusion}</Anchor></Table.Td>
                      <Table.Td w={190} visibleFrom="sm"><Group gap={4} justify="flex-end"><Tags of={f.tags} /></Group></Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
              {bar}
              {!shown.length && <Text c="dimmed" mt="md">No findings</Text>}
            </>
          )
        }}
      </Loaded>
    </>
  )
}

export function FindingPage({ id }) {
  const finding = useApi(`/api/findings/${encodeURIComponent(id)}`)
  return (
    <Loaded from={finding}>
      {(f) => (
        <Stack gap="lg">
          <div>
            <Title order={1} size="h2"><Text span inherit c="dimmed" fw={400}>{f.id}</Text> {f.conclusion}</Title>
            <Group mt="xs" gap="sm">
              <Status value={f.status} /><Tags of={f.tags} /><When at={f.updated} label="updated" />
              {hasResults(f.parts) && <SettingsSwitch />}
            </Group>
          </div>
          {f.parts.length > 0 && <Written parts={f.parts} refs={f.refs} />}
          <Mentions issues={f.mentioned_by} findings={f.findings} />
        </Stack>
      )}
    </Loaded>
  )
}
