import { afterEach, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import { configAutosave } from './config-autosave'
afterEach(() => vi.useRealTimers())
it('serializes delayed saves and flushes the latest change made during an in-flight request', async () => {
  vi.useFakeTimers(); let value = 1
  const writes: number[] = [], finish: (() => void)[] = []
  const saver = configAutosave(() => { writes.push(value); return new Promise<void>(resolve => finish.push(resolve)) }, vi.fn())
  saver.changed(); await vi.advanceTimersByTimeAsync(350)
  value = 2; saver.changed(); const flushed = saver.flush()
  expect(writes).toEqual([1])
  finish[0]!(); await flushPromises()
  expect(writes).toEqual([1, 2])
  finish[1]!(); await flushed
  expect(saver.dirty()).toBe(false)
})
it('retains dirty state after a failed save so close or retry can persist the same edit', async () => {
  vi.useFakeTimers(); let fail = true
  const saver = configAutosave(async () => { if (fail) throw Error('offline') }, vi.fn())
  saver.changed(); await expect(saver.flush()).rejects.toThrow('offline')
  expect(saver.dirty()).toBe(true)
  fail = false; await saver.flush()
  expect(saver.dirty()).toBe(false)
})
