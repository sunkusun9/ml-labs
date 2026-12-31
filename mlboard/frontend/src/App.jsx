import { useEffect, useState } from 'react'
import { AppShell, Burger, Group, NavLink, Text } from '@mantine/core'
import { useDisclosure } from '@mantine/hooks'
import { useApi } from './api.js'
import { Problem } from './common.jsx'
import { IssueList, IssueNew, IssuePage } from './Issues.jsx'
import { ProbeList, ProbePage } from './Probes.jsx'

const SECTIONS = [['issues', 'Issues'], ['probes', 'Probes']]

function readRoute() {
  const [path, query] = (window.location.hash.slice(1) || '/issues').split('?')
  return {
    parts: path.split('/').filter(Boolean).map(decodeURIComponent),
    query: new URLSearchParams(query),
  }
}

function useRoute(onChange) {
  const [route, setRoute] = useState(readRoute)
  useEffect(() => {
    const update = () => {
      setRoute(readRoute())
      onChange()
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [onChange])
  return route
}

function Page({ parts: [section, first, second], query }) {
  if (section === 'issues' && first === 'new') return <IssueNew />
  if (section === 'issues' && first) return <IssuePage key={first} id={first} />
  if (section === 'issues') return <IssueList refTo={query.get('ref') ?? ''} />
  if (section === 'probes' && second) return <ProbePage name={first} number={second} />
  if (section === 'probes') return <ProbeList name={first} />
  return <Problem>No such page</Problem>
}

export default function App() {
  const [opened, { toggle, close }] = useDisclosure()
  const route = useRoute(close)
  const { data: project } = useApi('/api/project')
  useEffect(() => {
    if (project) document.title = `${project.name} · mlboard`
  }, [project])
  return (
    <AppShell
      header={{ height: { base: 48, sm: 0 } }}
      navbar={{ width: 200, breakpoint: 'sm', collapsed: { mobile: !opened } }}
      padding="lg"
    >
      <AppShell.Header hiddenFrom="sm">
        <Group h="100%" px="md">
          <Burger opened={opened} onClick={toggle} size="sm" aria-label="Menu" />
          <Text fw={700}>mlboard</Text>
        </Group>
      </AppShell.Header>
      <AppShell.Navbar p="sm">
        <Text fw={700} size="lg" px="sm" visibleFrom="sm">mlboard</Text>
        <Text size="sm" c="dimmed" px="sm" mb="md" truncate title={project?.path}>{project?.name}</Text>
        {SECTIONS.map(([key, label]) => (
          <NavLink key={key} href={`#/${key}`} label={label} active={route.parts[0] === key} />
        ))}
      </AppShell.Navbar>
      <AppShell.Main><div className="page"><Page {...route} /></div></AppShell.Main>
    </AppShell>
  )
}
