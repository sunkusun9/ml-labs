import { useEffect, useState } from 'react'
import { Button, Group, Image, Modal, Stack, Text } from '@mantine/core'
import { useApi } from './api.js'
import { Loaded, Markdown, size } from './common.jsx'
import { languageOf, Source } from './Source.jsx'

const FILE = /^\/api\/(issues\/\d+|probes\/[^/]+\/\d+|artifacts\/\d+\/\d+)\/files\/[^/]+$/
const NO_REFS = []

function Csv({ file: f }) {
  const [names, ...rows] = f.rows
  if (!names) return <Text c="dimmed">The file is empty</Text>
  const more = [f.n_rows > rows.length && `${rows.length} rows`, f.n_columns > names.length && `${names.length} columns`].filter(Boolean)
  return (
    <>
      <Text size="sm" c="dimmed">
        {!f.cut && `${f.n_rows} rows and ${f.n_columns} columns`}
        {more.length > 0 && `${f.cut ? 'The' : ', the'} table has the first ${more.join(' and ')}`}
      </Text>
      <div className="markdown values">
        <table>
          <thead><tr>{names.map((name, i) => <th key={i}>{name}</th>)}</tr></thead>
          <tbody>
            {rows.map((row, i) => <tr key={i}>{row.map((cell, j) => <td key={j}>{cell}</td>)}</tr>)}
          </tbody>
        </table>
      </div>
    </>
  )
}

function Output({ output: o }) {
  if (o.kind === 'image') return <Image src={o.src} alt="Output of the cell" w="auto" maw="100%" />
  if (o.kind === 'table') return <div className="markdown scroll" dangerouslySetInnerHTML={{ __html: o.html }} />
  return (
    <>
      <pre className={`scroll output ${o.kind === 'error' ? 'output-error' : ''}`}>{o.text}</pre>
      {o.cut && <Text size="sm" c="dimmed">Only the start of this output is shown</Text>}
    </>
  )
}

function Notebook({ file: f }) {
  return (
    <Stack gap="md">
      {f.cells.map((c, i) => {
        if (c.kind === 'markdown') return <Markdown key={i} html={c.html} refs={NO_REFS} />
        if (c.kind === 'raw') return <pre key={i} className="output">{c.text}</pre>
        return (
          <Stack key={i} gap="xs">
            <Source text={c.text} language={languageOf(f.language) ?? f.language} numbers={false} />
            {c.outputs.map((o, j) => <Output key={j} output={o} />)}
          </Stack>
        )
      })}
    </Stack>
  )
}

function Body({ file: f, href }) {
  switch (f.kind) {
    case 'image': return <Image src={href} alt={f.name} w="auto" maw="100%" />
    case 'notebook': return <Notebook file={f} />
    case 'table': return <Csv file={f} />
    case 'markdown': return <Markdown html={f.html} refs={NO_REFS} />
    case 'text': return f.text ? <Source text={f.text} language={languageOf(f.name)} /> : <Text c="dimmed">The file is empty</Text>
    default: return <Text>This file is not text, so it can only be downloaded.</Text>
  }
}

function Shown({ href }) {
  const file = useApi(`${href}/view`)
  return (
    <Loaded from={file}>
      {(f) => (
        <Stack gap="sm">
          <Group justify="space-between">
            <Text size="sm" c="dimmed" className="number">{size(f.size)}{f.cut && ', only the start of the file is shown'}</Text>
            <Button component="a" href={href} download={f.name} size="xs" variant="default">Download</Button>
          </Group>
          <Body file={f} href={href} />
        </Stack>
      )}
    </Loaded>
  )
}

export function FileWindow() {
  const [href, setHref] = useState(null)
  useEffect(() => {
    const open = (e) => {
      if (e.defaultPrevented || e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return
      const link = e.target.closest?.('a[href]')
      const to = link?.getAttribute('href')
      if (!to || link.hasAttribute('download') || !FILE.test(to)) return
      e.preventDefault()
      setHref(to)
    }
    const close = () => setHref(null)
    document.addEventListener('click', open)
    window.addEventListener('hashchange', close)
    return () => {
      document.removeEventListener('click', open)
      window.removeEventListener('hashchange', close)
    }
  }, [])
  return (
    <Modal
      opened={href != null} onClose={() => setHref(null)} size={1000} transitionProps={{ duration: 0 }}
      title={href && <Text fw={600} className="wrap">{decodeURIComponent(href.split('/').pop())}</Text>}
    >
      {href && <Shown key={href} href={href} />}
    </Modal>
  )
}
