import { describe, expect, it } from 'vitest'
import { createEtaTracker, formatFinish, formatRemaining } from './annotation-eta'

describe('annotation-eta', () => {
  it('computes EWMA rate per phase and resets baseline on phase switch', () => {
    const tracker = createEtaTracker()
    expect(tracker.sample('tagging', 0, 1000)).toBe(0)
    // dt <= 0.2s should be ignored
    expect(tracker.sample('tagging', 2, 1100)).toBe(0)
    // dt = 1.0s, dc = 5 => inst = 5.0
    expect(tracker.sample('tagging', 5, 2000)).toBeCloseTo(5.0, 4)
    // dt = 1.0s, dc = 10 => inst = 10.0 => 0.3 * 10 + 0.7 * 5 = 6.5
    expect(tracker.sample('tagging', 15, 3000)).toBeCloseTo(6.5, 4)
    expect(tracker.rate('tagging')).toBeCloseTo(6.5, 4)

    // Switching phase resets baseline for the new phase
    expect(tracker.sample('vlm', 0, 4000)).toBe(0)
    expect(tracker.sample('vlm', 2, 5000)).toBeCloseTo(2.0, 4)
    expect(tracker.rate('vlm')).toBeCloseTo(2.0, 4)

    tracker.reset()
    expect(tracker.rate('tagging')).toBe(0)
    expect(tracker.rate('vlm')).toBe(0)
  })

  it('formats remaining seconds and finish clock cleanly', () => {
    expect(formatRemaining(0)).toBe('待估算…')
    expect(formatRemaining(-5)).toBe('待估算…')
    expect(formatRemaining(Number.NaN)).toBe('待估算…')
    expect(formatRemaining(12.2)).toBe('约 13 秒')
    expect(formatRemaining(81.1)).toBe('约 1 分 22 秒')

    const base = new Date(2026, 0, 1, 10, 5, 0).getTime()
    expect(formatFinish(0, base)).toBe('--:--')
    expect(formatFinish(120, base)).toBe('10:07')
  })
})
