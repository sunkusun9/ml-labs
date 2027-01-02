import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  builtOf, COLUMN_STEPS, meansOf, pageOf, readableLog, ROW_STEPS, seconds, size, stepsFor, took,
} from '../src/format.js'

test('a list is cut into pages, and a page that is gone becomes the last one', () => {
  const rows = Array.from({ length: 61 }, (_, i) => i)
  assert.deepEqual(pageOf(rows, 1), { page: 1, pages: 3, start: 0, rows: rows.slice(0, 30) })
  assert.deepEqual(pageOf(rows, 3), { page: 3, pages: 3, start: 60, rows: [60] })
  assert.deepEqual(pageOf(rows.slice(0, 60), 3), { page: 2, pages: 2, start: 30, rows: rows.slice(30, 60) })
  assert.deepEqual(pageOf([], 2), { page: 1, pages: 1, start: 0, rows: [] })
})

test('a table offers a larger size only while there is more to show', () => {
  assert.deepEqual(stepsFor(30, ROW_STEPS), [30])
  assert.deepEqual(stepsFor(31, ROW_STEPS), [30, 100])
  assert.deepEqual(stepsFor(100, ROW_STEPS), [30, 100])
  assert.deepEqual(stepsFor(5000, ROW_STEPS), [30, 100, 300, 1000])
  assert.deepEqual(stepsFor(3000, COLUMN_STEPS), [30, 100, 300])
})

test('a mean needs every fold', () => {
  const fold = (auc) => ({ status: 'built', scores: { auc } })
  const run = { metrics: ['auc'], total: 2, folds: [fold(0.5), fold(1)] }
  assert.deepEqual(meansOf(run), [0.75])
  assert.deepEqual(meansOf({ ...run, total: 4 }), [null])
  assert.deepEqual(meansOf({ ...run, total: null }), [0.75])
  assert.deepEqual(meansOf({ ...run, folds: [fold(0.5), fold(null)] }), [null])
  assert.equal(builtOf({ folds: [fold(1), { status: 'error', scores: {} }] }), 1)
})

test('sizes and times', () => {
  assert.deepEqual([0, 999, 1000, 12_345, 2e9, 5e12].map(size), ['0 B', '999 B', '1.0 KB', '12 KB', '2.0 GB', '5000 GB'])
  assert.deepEqual([null, 0.1234, 12.6].map(seconds), ['', '0.12 s', '13 s'])
  const job = { started_at: '2027-01-01T00:00:00+00:00', finished_at: '2027-01-01T01:00:05+00:00' }
  assert.equal(took(job), '1h 0m 5s')
  assert.equal(took({ ...job, finished_at: null }, new Date('2027-01-01T00:00:00Z')), '0s')
  assert.equal(took({ ...job, finished_at: null }, new Date('2026-12-31T23:59:59Z')), '0s')
})

test('a log shows what a terminal would leave', () => {
  assert.equal(readableLog('a\n10%\r50%\rdone\nb\r\n\u001b[31mred\u001b[0m'), 'a\ndone\nb\r\nred')
})
