import { Button, Stack, Text } from '@mantine/core'
import { useApi } from './api.js'
import { Fields, Lines, Loaded, PageTitle } from './common.jsx'

const gb = (mb) => (mb == null ? '?' : `${(mb / 1024).toFixed(1)} GB`)

function Gpu({ of }) {
  return (
    <div>
      {of.id}: {of.name}{' '}
      <Text span inherit c="dimmed" className="number">
        {gb(of.used_mb)} of {gb(of.memory_mb)} used, {of.busy_percent ?? '?'}% busy
      </Text>
    </div>
  )
}

export function EnvironmentPage() {
  const env = useApi('/api/env')
  return (
    <>
      <PageTitle right={<Button variant="default" onClick={env.reload}>Refresh</Button>}>Environment</PageTitle>
      <Loaded from={env}>
        {({ cpu, memory, gpus, packages, system, python }) => (
          <Stack gap="lg">
            <div><Fields of={{
              CPU: `${cpu.threads} threads${cpu.threads === cpu.machine_threads ? '' : ` of ${cpu.machine_threads}`}`,
              Memory: memory && `${memory.available_gb} GB available of ${memory.total_gb} GB`,
              GPU: gpus.length ? gpus.map((g, i) => <Gpu key={i} of={g} />) : 'none found',
              System: system,
              Python: python,
              Packages: <Lines of={packages} />,
            }} /></div>
          </Stack>
        )}
      </Loaded>
    </>
  )
}
