const PLAIN = /^[A-Za-z0-9_](?:[A-Za-z0-9_./-]*[A-Za-z0-9_])?$/

export function refOf(kind, target) {
  return PLAIN.test(target) ? `@${kind}:${target}` : `@${kind}:{${target}}`
}

export function pathTo(...parts) {
  return `#/${parts.map(encodeURIComponent).join('/')}`
}

function decoded(part) {
  try {
    return decodeURIComponent(part)
  } catch {
    return part
  }
}

export function readRoute(hash) {
  const [path, query] = (hash.slice(1) || '/issues').split('?')
  return {
    parts: path.split('/').filter(Boolean).map(decoded),
    query: new URLSearchParams(query),
  }
}

export function refPattern(refs) {
  const known = refs.filter((r) => /^@[a-z]+:./.test(r)).flatMap((r) => {
    const { kind, target } = readRef(r)
    return [`@${kind}:{${target}}`, `@${kind}:${target}`]
  })
  if (!known.length) return null
  const texts = known.sort((a, b) => b.length - a.length).map((r) => r.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  return new RegExp(`(${texts.join('|')})`)
}

export function readRef(ref) {
  const [, kind, braced, plain] = ref.match(/^@([a-z]+):(?:\{(.+)\}|(.+))$/)
  const target = braced ?? plain
  const [owner, ...rest] = target.split('/')
  return { kind, target, owner, item: rest.join('/') }
}

export function readProbe(target) {
  const [name, second, ...rest] = target.split('/')
  if (/^[1-9][0-9]*$/.test(second)) return { name, number: second, key: rest.join('/') || null }
  return { name, number: null, key: [second, ...rest].join('/') || null }
}

export function refHref(ref) {
  const { kind, target, owner, item } = readRef(ref)
  const [, name, version] = target.match(/^(.+?)(?:\/v(\d+))?$/)
  switch (kind) {
    case 'issue': return pathTo('issues', target)
    case 'finding': return pathTo('findings', target)
    case 'probe': {
      const { number } = readProbe(target)
      return number ? pathTo('probes', owner, number) : pathTo('probes', owner)
    }
    case 'section': return pathTo('content', target)
    case 'artifact': return version ? pathTo('artifacts', name, `v${version}`) : pathTo('artifacts', name)
    case 'trial': return pathTo('trials', target)
    case 'exp':
    case 'collector': return pathTo('experimenters', owner)
    case 'pipeline': return pathTo('pipeline', target.slice(1))
    case 'node': return version ? pathTo('pipeline', version, name) : pathTo('pipeline')
    case 'data': return version ? pathTo('datasets', name, version) : pathTo('datasets', name)
    case 'code': return version ? pathTo('code', name, version) : pathTo('code', name)
    case 'trainer':
    case 'predictor': return pathTo('trainers', owner)
    case 'file': return `/api/issues/${owner}/files/${encodeURIComponent(item)}`
    default: return `#/issues?ref=${encodeURIComponent(ref)}`
  }
}
