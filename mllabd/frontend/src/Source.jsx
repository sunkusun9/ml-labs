import { useEffect, useState } from 'react'

const LANGUAGE_OF = {
  py: 'python', pyi: 'python', sh: 'bash', bash: 'bash', zsh: 'bash', json: 'json', yaml: 'yaml', yml: 'yaml',
  toml: 'ini', ini: 'ini', cfg: 'ini', sql: 'sql', r: 'r', js: 'javascript', jsx: 'javascript', css: 'css',
  html: 'xml', htm: 'xml', svg: 'xml', xml: 'xml', dockerfile: 'dockerfile',
}

export const languageOf = (name) => LANGUAGE_OF[name.toLowerCase().split('.').pop()]

export function Source({ text, language = 'python', numbers = true, className = '' }) {
  const [colored, setColored] = useState({})
  useEffect(() => {
    if (!language) return undefined
    let current = true
    import('./highlight.js').then(
      ({ highlight }) => current && setColored({ text, language, html: highlight(text, language) }),
      () => {},
    )
    return () => { current = false }
  }, [text, language])
  const html = colored.text === text && colored.language === language ? colored.html : null
  const lines = text.replace(/\n$/, '').split('\n').length
  return (
    <div className={`source ${className}`} tabIndex={0} role="group" aria-label="Code">
      {numbers && (
        <pre className="source-numbers" aria-hidden="true">{Array.from({ length: lines }, (_, i) => i + 1).join('\n')}</pre>
      )}
      {html == null ? <pre><code>{text}</code></pre>
        : <pre><code dangerouslySetInnerHTML={{ __html: html }} /></pre>}
    </div>
  )
}
