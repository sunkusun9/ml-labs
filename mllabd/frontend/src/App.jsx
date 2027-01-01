import { Component, useEffect, useState } from 'react'
import { Anchor, AppShell, Burger, Button, Group, NavLink, Text } from '@mantine/core'
import { useDisclosure } from '@mantine/hooks'
import { useApi } from './api.js'
import { Loaded, Markdown, PageTitle, Problem } from './common.jsx'
import { IssueList, IssueNew, IssuePage } from './Issues.jsx'
import { ArtifactList, ArtifactPage } from './Artifacts.jsx'
import { CodeList, CodePage } from './Code.jsx'
import { ContentPage } from './Content.jsx'
import { DatasetList, DatasetPage } from './Datasets.jsx'
import { EnvironmentPage } from './Environment.jsx'
import { ExperimenterList, ExperimenterPage } from './Experimenters.jsx'
import { FileWindow } from './FileWindow.jsx'
import { FindingList, FindingPage } from './Findings.jsx'
import { JobList, JobPage } from './Jobs.jsx'
import { PipelinePage } from './Pipeline.jsx'
import { ProbeList, ProbePage } from './Probes.jsx'
import { readRoute } from './refs.js'
import { TrainerList, TrainerPage } from './Trainers.jsx'
import { TrialList, TrialPage } from './Trials.jsx'

const SECTIONS = [
  ['issues', 'Issues'], ['findings', 'Findings'], ['content', 'Content'], ['artifacts', 'Artifacts'], ['jobs', 'Jobs'], ['probes', 'Probes'], ['trials', 'Trials'],
  ['experimenters', 'Experimenters'], ['trainers', 'Trainers'],
  ['pipeline', 'Pipeline'], ['code', 'Code'], ['datasets', 'Datasets'], ['environment', 'Environment'],
]

const routeNow = () => readRoute(window.location.hash)

class Boundary extends Component {
  state = { error: null }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidUpdate(before) {
    if (this.state.error && before.route !== this.props.route) this.setState({ error: null })
  }

  render() {
    if (!this.state.error) return this.props.children
    return (
      <Problem>
        <p>This page could not be shown: {this.state.error.message}</p>
        <Button size="xs" variant="default" onClick={() => window.location.reload()}>Load again</Button>
      </Problem>
    )
  }
}

function useRoute(onChange) {
  const [route, setRoute] = useState(routeNow)
  useEffect(() => {
    const update = () => {
      setRoute(routeNow())
      onChange()
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [onChange])
  return route
}

function AboutPage() {
  const project = useApi('/api/project')
  return (
    <Loaded from={project}>
      {(p) => (
        <>
          <PageTitle>{p.name}</PageTitle>
          {p.html ? <Markdown html={p.html} refs={[]} />
            : <Text c="dimmed">No description yet. Write one with: mllabs describe -m "..."</Text>}
          <Text size="sm" c="dimmed" mt="lg" className="number wrap">{p.path}</Text>
        </>
      )}
    </Loaded>
  )
}

function Page({ parts: [section, first, second], query }) {
  if (section === 'issues' && first === 'new') return <IssueNew />
  if (section === 'issues' && first) return <IssuePage key={first} id={first} />
  if (section === 'issues') return <IssueList refTo={query.get('ref') ?? ''} />
  if (section === 'findings' && first) return <FindingPage key={first} id={first} />
  if (section === 'findings') return <FindingList />
  if (section === 'content') return <ContentPage name={first} block={second} />
  if (section === 'artifacts' && first) return <ArtifactPage key={first} id={first} version={second} />
  if (section === 'artifacts') return <ArtifactList />
  if (section === 'jobs' && first) return <JobPage key={first} number={first} />
  if (section === 'jobs') return <JobList />
  if (section === 'probes' && second) return <ProbePage name={first} number={second} />
  if (section === 'probes') return <ProbeList name={first} />
  if (section === 'trials' && first) return <TrialPage name={first} />
  if (section === 'trials') return <TrialList experimenter={query.get('exp') ?? ''} />
  if (section === 'experimenters' && first) return <ExperimenterPage name={first} />
  if (section === 'experimenters') return <ExperimenterList />
  if (section === 'pipeline') return <PipelinePage version={first} node={second} />
  if (section === 'code' && first) return <CodePage name={first} version={second} />
  if (section === 'code') return <CodeList />
  if (section === 'datasets' && first) return <DatasetPage name={first} version={second} />
  if (section === 'datasets') return <DatasetList />
  if (section === 'trainers' && first) return <TrainerPage name={first} />
  if (section === 'trainers') return <TrainerList />
  if (section === 'environment') return <EnvironmentPage />
  if (section === 'about') return <AboutPage />
  return <Problem>No such page</Problem>
}

export default function App() {
  const [opened, { toggle, close }] = useDisclosure()
  const route = useRoute(close)
  const { data: project } = useApi('/api/project')
  useEffect(() => {
    if (project) document.title = `${project.name} · mllabd`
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
          <Text fw={700}>mllabd</Text>
        </Group>
      </AppShell.Header>
      <AppShell.Navbar p="sm">
        <Text fw={700} size="lg" px="sm" visibleFrom="sm">mllabd</Text>
        <Anchor href="#/about" size="sm" c="dimmed" px="sm" mb="md" truncate title={project?.path}>{project?.name}</Anchor>
        {SECTIONS.map(([key, label]) => (
          <NavLink key={key} href={`#/${key}`} label={label} active={route.parts[0] === key} />
        ))}
      </AppShell.Navbar>
      <AppShell.Main>
        <div className="page"><Boundary route={route}><Page {...route} /></Boundary></div>
        <Boundary route={route}><FileWindow /></Boundary>
      </AppShell.Main>
    </AppShell>
  )
}
