export interface EtaTracker {
  sample(phase: string, count: number, nowMs?: number): number
  rate(phase: string): number
  reset(): void
}

interface PhaseSample {
  lastCount: number
  lastAt: number
  ewmaRate: number
}

const ALPHA = 0.3
const MIN_DT_SEC = 0.2

export function createEtaTracker(): EtaTracker {
  const phases = new Map<string, PhaseSample>()
  let activePhase = ''

  function sample(phase: string, count: number, nowMs = Date.now()): number {
    if (!phase) return 0
    if (activePhase !== phase) {
      activePhase = phase
      phases.set(phase, { lastCount: count, lastAt: nowMs, ewmaRate: 0 })
      return 0
    }
    const prev = phases.get(phase)
    if (!prev) {
      phases.set(phase, { lastCount: count, lastAt: nowMs, ewmaRate: 0 })
      return 0
    }
    const dc = count - prev.lastCount
    const dtSec = (nowMs - prev.lastAt) / 1000
    if (dc > 0 && dtSec > MIN_DT_SEC) {
      const inst = dc / dtSec
      prev.ewmaRate = prev.ewmaRate > 0 ? ALPHA * inst + (1 - ALPHA) * prev.ewmaRate : inst
      prev.lastCount = count
      prev.lastAt = nowMs
    }
    return prev.ewmaRate
  }

  function rate(phase: string): number {
    return phases.get(phase)?.ewmaRate ?? 0
  }

  function reset(): void {
    phases.clear()
    activePhase = ''
  }

  return { sample, rate, reset }
}

export function formatRemaining(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return '待估算…'
  if (sec < 60) return `约 ${Math.ceil(sec)} 秒`
  const m = Math.floor(sec / 60)
  const s = Math.ceil(sec % 60)
  return s === 60 ? `约 ${m + 1} 分 0 秒` : `约 ${m} 分 ${s} 秒`
}

export function formatFinish(sec: number, nowMs = Date.now()): string {
  if (!Number.isFinite(sec) || sec <= 0) return '--:--'
  const d = new Date(nowMs + sec * 1000)
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}
