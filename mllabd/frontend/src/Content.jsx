import { useEffect, useRef, useState } from 'react'
import {
  Anchor, Box, Flex, Group, NavLink, Paper, Stack, Tabs, Text, TextInput, Title,
} from '@mantine/core'
import { useDebouncedValue } from '@mantine/hooks'
import { useApi } from './api.js'
import { FollowSwitch, SettingsSwitch } from './ChartSettings.jsx'
import { Fields, Lines, Loaded, Markdown, PageTitle, Problem, shortName, Status } from './common.jsx'
import { Pairs, probeApi, Result, ValueBody } from './Probes.jsx'
import { pathTo, readProbe, readRef, refHref } from './refs.js'
import { Source } from './Source.jsx'
import { RunLine } from './Trials.jsx'

function Card({ text, right, children }) {
  return (
    <Paper withBorder p="md">
      <Group justify="space-between" gap="sm">
        <Anchor href={refHref(text)} size="sm" className="number">{text}</Anchor>
        {right}
      </Group>
      {children && <Stack gap="sm" mt="sm">{children}</Stack>}
    </Paper>
  )
}

function ProbeCard({ text, name, number }) {
  const base = probeApi(name, number)
  const probe = useApi(base)
  return (
    <Card text={text} right={probe.data && probe.data.status !== 'done' && <Status value={probe.data.status} />}>
      <Loaded from={probe}>
        {(p) => {
          const plain = p.values.filter((v) => v.kind === 'plain')
          const large = p.values.filter((v) => v.kind !== 'plain')
          return (
            <>
              {Object.keys(p.params).length > 0 && <div><Pairs of={p.params} /></div>}
              {p.error && <Problem>{p.error.type}: {p.error.message}</Problem>}
              <Tabs defaultValue={large.length ? 'value:0' : plain.length ? 'plain' : 'code'} keepMounted={false}>
                <Tabs.List>
                  {large.map((v, i) => <Tabs.Tab key={v.key} value={`value:${i}`}>{v.key}</Tabs.Tab>)}
                  {plain.length > 0 && <Tabs.Tab value="plain">{large.length ? 'Other results' : 'Results'}</Tabs.Tab>}
                  <Tabs.Tab value="code">Code</Tabs.Tab>
                </Tabs.List>
                {large.map((v, i) => (
                  <Tabs.Panel key={v.key} value={`value:${i}`} pt="sm">
                    <ValueBody base={base} value={v} />
                  </Tabs.Panel>
                ))}
                <Tabs.Panel value="plain" pt="sm">
                  <Lines of={Object.fromEntries(plain.map((v) => [v.key, v.text]))} />
                </Tabs.Panel>
                <Tabs.Panel value="code" pt="sm"><Source text={p.code} className="scroll" /></Tabs.Panel>
              </Tabs>
            </>
          )
        }}
      </Loaded>
    </Card>
  )
}

function TrialCard({ text, name }) {
  const trial = useApi(`/api/trials/${encodeURIComponent(name)}`)
  return (
    <Card text={text}>
      <Loaded from={trial}>
        {(t) => (
          <>
            <div>
              <Fields of={{
                Processor: shortName(t.processor),
                Parameters: Object.keys(t.params).length > 0 && <Lines of={t.params} />,
                Description: t.desc,
              }}
              />
            </div>
            {t.runs.length ? <div>{t.runs.map((r) => <RunLine key={r.experimenter} run={r} />)}</div>
              : <Text size="sm" c="dimmed">Not run yet</Text>}
          </>
        )}
      </Loaded>
    </Card>
  )
}

function CodeCard({ text, name, version }) {
  const code = useApi(`/api/code/${encodeURIComponent(name)}?version=${version}`)
  return <Card text={text}><Loaded from={code}>{(c) => <Source text={c.code} className="scroll" />}</Loaded></Card>
}

function Reference({ text }) {
  const { kind, target, owner, item } = readRef(text)
  if (kind === 'probe' && item) {
    const { number, key } = readProbe(target)
    return key ? <Result text={text} /> : <ProbeCard text={text} name={owner} number={number} />
  }
  if (kind === 'trial') return <TrialCard text={text} name={target} />
  if (kind === 'code' && item) return <CodeCard text={text} name={owner} version={item.slice(1)} />
  return <Card text={text} />
}

function Block({ block: b, problems, marked }) {
  const ref = useRef(null)
  useEffect(() => {
    if (!marked) return undefined
    const moved = ['wheel', 'touchstart', 'pointerdown', 'keydown']
    const follow = new ResizeObserver(() => ref.current.scrollIntoView({ block: 'start' }))
    const stop = () => {
      follow.disconnect()
      moved.forEach((m) => window.removeEventListener(m, stop))
    }
    moved.forEach((m) => window.addEventListener(m, stop, { passive: true }))
    follow.observe(document.body)
    return stop
  }, [marked])
  return (
    <div ref={ref} className={marked ? 'marked' : undefined}>
      {problems.map((p) => <Problem key={p.problem}>{p.problem}</Problem>)}
      {b.kind === 'text' && <Markdown html={b.html} refs={b.refs} />}
      {b.kind === 'ref' && !problems.length && <Reference text={b.text} />}
      {b.kind === 'code' && <Source text={b.text.split('\n').slice(1, -1).join('\n')} numbers={false} />}
    </div>
  )
}

function Section({ name, block, problems, before, after }) {
  const section = useApi(`/api/content/read?html=true&name=${encodeURIComponent(name)}`)
  return (
    <Loaded from={section}>
      {(s) => (
        <Stack gap="lg">
          <div>
            <Title order={2} size="h3"><Text span inherit c="dimmed" fw={400}>{s.number}</Text> {s.title}</Title>
            <Text c="dimmed" mt={4}>{s.summary}</Text>
            {s.blocks.some((b) => b.kind === 'ref' && readRef(b.text).kind === 'probe') && <Group mt="xs"><SettingsSwitch /></Group>}
          </div>
          <FollowSwitch>
            {s.blocks.map((b) => (
              <Block
                key={b.block} block={b} marked={b.block === block}
                problems={problems.filter((p) => p.block === b.block)}
              />
            ))}
          </FollowSwitch>
          {!s.blocks.length && <Text c="dimmed">No text in this section</Text>}
          <Group justify="space-between" mt="md">
            {before ? <Anchor size="sm" href={pathTo('content', before.name)}>← {before.number} {before.title}</Anchor> : <span />}
            {after && <Anchor size="sm" href={pathTo('content', after.name)}>{after.number} {after.title} →</Anchor>}
          </Group>
        </Stack>
      )}
    </Loaded>
  )
}

function Toc({ sections, name, problems }) {
  return sections.map((s) => (
    <NavLink
      key={s.name} href={pathTo('content', s.name)} active={s.name === name} title={s.summary}
      py={4} pl={12 + (s.depth - 1) * 16}
      label={<><Text span inherit c="dimmed">{s.number}</Text> {s.title}</>}
      rightSection={problems.some((p) => p.name === s.name) && <Text c="red" size="xs">Problem</Text>}
    />
  ))
}

function Hits({ words }) {
  const hits = useApi(`/api/content/search?words=${encodeURIComponent(words)}`)
  return (
    <Loaded from={hits}>
      {(all) => (all.length ? all.map((h) => (
        <NavLink
          key={`${h.name}/${h.block}`} py={4} label={h.title}
          href={h.block ? pathTo('content', h.name, h.block) : pathTo('content', h.name)}
          description={h.block
            ? h.lines.slice(0, 3).map((l) => <Text key={l.line} inherit truncate>{l.text}</Text>)
            : 'Title or summary'}
        />
      )) : <Text size="sm" c="dimmed" p="xs">Nothing found</Text>)}
    </Loaded>
  )
}

export function ContentPage({ name: asked, block }) {
  const toc = useApi('/api/content/toc')
  const check = useApi('/api/content/check')
  const [search, setSearch] = useState('')
  const [words] = useDebouncedValue(search.trim(), 250)
  const problems = check.data ?? []
  return (
    <Loaded from={toc}>
      {({ title, sections }) => {
        const name = asked ?? sections[0]?.name
        const at = sections.findIndex((s) => s.name === name)
        const places = words ? <Hits words={words} /> : <Toc sections={sections} name={name} problems={problems} />
        const input = (
          <TextInput
            mb="xs" value={search} onChange={(e) => setSearch(e.currentTarget.value)}
            placeholder="Search" aria-label="Search the content"
          />
        )
        return (
          <>
            <PageTitle>{title || 'Content'}</PageTitle>
            {problems.filter((p) => !p.name).map((p) => <Box key={p.problem} mb="sm"><Problem>{p.problem}</Problem></Box>)}
            {!sections.length ? (
              <Text c="dimmed">No content yet. It is written with the mllabs content command or project.content.</Text>
            ) : (
              <Flex gap="xl" direction={{ base: 'column', sm: 'row' }} align="stretch">
                <Box hiddenFrom="sm">{input}<details key={`${name}/${block}`} open={Boolean(words)}><summary>Sections</summary>{places}</details></Box>
                <Box w={250} flex="none" visibleFrom="sm"><nav className="toc" aria-label="Sections">{input}{places}</nav></Box>
                <Box flex={1} miw={0}>
                  <Section
                    key={name} name={name} block={Number(block)} before={sections[at - 1]}
                    after={at < 0 ? undefined : sections[at + 1]}
                    problems={problems.filter((p) => p.name === name)}
                  />
                </Box>
              </Flex>
            )}
          </>
        )
      }}
    </Loaded>
  )
}
