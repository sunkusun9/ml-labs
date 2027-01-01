import { Anchor, Group, Paper, Stack, Table, Text, Title } from '@mantine/core'
import { useApi } from './api.js'
import { Fields, Loaded, MentionsOf, PageTitle, Problem, specFields, Status } from './common.jsx'
import { pathTo, refOf } from './refs.js'

function Bindings({ t }) {
  return (
    <Group gap="lg">
      <Text size="sm">Data <Anchor inherit href={pathTo('datasets', t.data_name, t.data_version)}>{t.data_name} v{t.data_version}</Anchor></Text>
      {t.pipeline_version != null && (
        <Text size="sm">Pipeline <Anchor inherit href={pathTo('pipeline', t.pipeline_version)}>v{t.pipeline_version}</Anchor></Text>
      )}
    </Group>
  )
}

export function TrainerList() {
  const trainers = useApi('/api/trainers')
  return (
    <>
      <PageTitle>Trainers</PageTitle>
      <Loaded from={trainers}>
        {(all) => (all.length ? (
          <Stack>
            {all.map((t) => (
              <Paper key={t.name} withBorder p="md">
                <Group justify="space-between" mb="xs">
                  <Title order={2} size="h4"><Anchor inherit href={pathTo('trainers', t.name)}>{t.name}</Anchor></Title>
                  <Bindings t={t} />
                </Group>
                {t.predictors.length ? (
                  <Table verticalSpacing={6}>
                    <Table.Thead>
                      <Table.Tr><Table.Th w={130}>Status</Table.Th><Table.Th>Predictor</Table.Th><Table.Th>From Trial</Table.Th></Table.Tr>
                    </Table.Thead>
                    <Table.Tbody>
                      {t.predictors.map((p) => (
                        <Table.Tr key={p.name}>
                          <Table.Td><Status value={p.status} /></Table.Td>
                          <Table.Td><Text size="sm">{p.name}</Text></Table.Td>
                          <Table.Td>{p.src_trial && <Anchor size="sm" href={pathTo('trials', p.src_trial)}>{p.src_trial}</Anchor>}</Table.Td>
                        </Table.Tr>
                      ))}
                    </Table.Tbody>
                  </Table>
                ) : <Text size="sm" c="dimmed">No Predictors</Text>}
              </Paper>
            ))}
          </Stack>
        ) : <Text c="dimmed">No Trainers</Text>)}
      </Loaded>
    </>
  )
}

export function TrainerPage({ name }) {
  const trainers = useApi('/api/trainers')
  return (
    <Loaded from={trainers}>
      {(all) => {
        const t = all.find((x) => x.name === name)
        if (!t) return <Problem>No Trainer {name}</Problem>
        return (
          <Stack gap="lg">
            <div><Title order={1} size="h2" mb="xs">{t.name}</Title><Bindings t={t} /></div>
            {t.predictors.map((p) => (
              <Paper key={p.name} withBorder p="md">
                <Group mb="xs"><Status value={p.status} /><Title order={2} size="h4">{p.name}</Title></Group>
                <Fields of={{
                  'From Trial': p.src_trial && (
                    <><Anchor inherit href={pathTo('trials', p.src_trial)}>{p.src_trial}</Anchor>{p.src_experimenter && ` in ${p.src_experimenter}`}</>
                  ),
                  ...specFields(p),
                  Pipeline: p.pipeline_version != null && `v${p.pipeline_version}`,
                }}
                />
              </Paper>
            ))}
            <MentionsOf target={refOf('trainer', t.name)} />
          </Stack>
        )
      }}
    </Loaded>
  )
}
