import assert from 'node:assert/strict'
import { test } from 'node:test'
import { readProbe, readRoute, refHref, refOf, refPattern } from '../src/refs.js'

test('a reference to a probe names a run and one of its results', () => {
  assert.deepEqual(readProbe('p'), { name: 'p', number: null, key: null })
  assert.deepEqual(readProbe('p/2'), { name: 'p', number: '2', key: null })
  assert.deepEqual(readProbe('p/2/a b/c'), { name: 'p', number: '2', key: 'a b/c' })
  assert.deepEqual(readProbe('p/a'), { name: 'p', number: null, key: 'a' })
})

test('every reference leads to its page', () => {
  for (const [ref, href] of [
    ['@issue:3', '#/issues/3'], ['@finding:3', '#/findings/3'], ['@trial:b16', '#/trials/b16'],
    ['@probe:p', '#/probes/p'], ['@probe:p/2', '#/probes/p/2'], ['@probe:p/2/a', '#/probes/p/2'],
    ['@section:eda', '#/content/eda'], ['@exp:cv', '#/experimenters/cv'], ['@collector:cv/auc', '#/experimenters/cv'],
    ['@trainer:full', '#/trainers/full'], ['@predictor:full/b16', '#/trainers/full'],
    ['@pipeline:v3', '#/pipeline/3'], ['@node:std/v3', '#/pipeline/3/std'], ['@node:std', '#/pipeline'],
    ['@data:d/v1', '#/datasets/d/1'], ['@code:r', '#/code/r'], ['@code:r/v2', '#/code/r/2'],
    ['@artifact:3', '#/artifacts/3'], ['@artifact:3/v1', '#/artifacts/3/v1'],
    ['@file:{3/a b.csv}', '/api/issues/3/files/a%20b.csv'],
  ]) assert.equal(refHref(ref), href, ref)
})

test('a name that is not plain is written in braces', () => {
  assert.equal(refOf('trial', 'b16'), '@trial:b16')
  assert.equal(refOf('file', '3/그림 1.png'), '@file:{3/그림 1.png}')
  assert.equal(refHref(refOf('trial', '트리')), `#/trials/${encodeURIComponent('트리')}`)
})

test('references are found in a text, in braces or not, the longest first', () => {
  const found = (text, refs) => text.split(refPattern(refs)).filter((_, i) => i % 2)
  assert.deepEqual(found('@trial:{b16}s and @trial:b16.', ['@trial:b16']), ['@trial:{b16}', '@trial:b16'])
  assert.deepEqual(found('@trial:b1 @trial:b16', ['@trial:b1', '@trial:b16']), ['@trial:b1', '@trial:b16'])
  assert.deepEqual(found('@file:{3/a (1).csv}', ['@file:{3/a (1).csv}']), ['@file:{3/a (1).csv}'])
  assert.equal(refPattern([]), null)
  assert.equal(refPattern(['@x:']), null)
})

test('an address is read, also one that is not valid', () => {
  assert.deepEqual(readRoute('').parts, ['issues'])
  assert.deepEqual(readRoute('#/trials/%ED%95%9C').parts, ['trials', '한'])
  assert.deepEqual(readRoute('#/trials/50%').parts, ['trials', '50%'])
  assert.equal(readRoute('#/trials?exp=cv').query.get('exp'), 'cv')
})
