<script setup lang="ts">
import { computed, onMounted, onUnmounted, reactive, ref, shallowRef, watch } from 'vue'
import {
  AlertTriangle,
  ArrowUpRight,
  ChevronDown,
  Download,
  Eye,
  EyeOff,
  Maximize2,
  Radio,
  RefreshCw,
  ZoomIn,
  ZoomOut,
} from '@lucide/vue'
import { api, jobUrl } from '@/services/api'
import { useEditorStore } from '@/stores/editor'
import { cn } from '@/lib/utils'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Separator } from '@/components/ui/separator'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'

const props = defineProps<{ job: string, eventsOnly: boolean }>()
const emit = defineEmits<{ inspect: [] }>()
const store = useEditorStore()

type Row = { type: string, cursor: number, tsMs: number, [key: string]: any }
type Run = { runId: string, start: number, status: string, [key: string]: any }

const phases: Record<string, string> = {
  preflight: '环境检查',
  cache_latents: '图像缓存',
  cache_text: '文本缓存',
  init: '加载模型',
  training: '训练初始化',
  validation: '验证',
  generating: '采样初始化',
  data_wait: '等待数据',
  prepare: '准备输入',
  forward: '前向',
  loss: '损失',
  backward: '反向',
  optimizer: '优化器',
  idle: '更新完成',
  save: '保存权重',
  save_state: '保存状态',
  preview: '训练预览',
  park_raw: '暂存 RAW',
  turbo: '加载 Turbo',
  adapter: '挂载 LoRA',
  denoise: '去噪',
  park_dit: '暂存 DiT',
  vae: 'VAE 解码',
  restore_dit: '恢复 DiT',
  release_turbo: '释放 Turbo',
  restore_raw: '恢复 RAW',
  write: '写图',
  text: '文本编码',
  load_dit: '加载底模',
  completed: '完成',
  failed: '失败',
  stopped: '已停止',
  running: '运行中',
  interrupted: '中断',
  stopping: '停止中',
  wait_fwd: '前向等待',
  wait_bwd: '反向等待',
  h2d: '权重传输',
  submit_wait: '其中 · CPU 等待块交换',
}
const phase = (s?: string) => (s ? phases[s] || s : '等待上报')

const base = jobUrl(props.job, '/perf')
const runs = ref<Run[]>([])
const id = ref('')
const compareId = ref('')
const meta = ref<Run>()
const compare = computed(() => runs.value.find(r => r.runId === compareId.value))
const matched = computed(() => {
  const other = compare.value?.buckets ?? []
  return (meta.value?.buckets ?? [])
    .map((a: any) => ({ a, b: other.find((b: any) => b.bucket === a.bucket) }))
    .filter(({ a, b }: any) => a.bucket && b)
})

const MIN_SPAN_MS = 10000
const MAX_ROWS = 30000
const PRESET_SPANS = [0, 60000, 300000, 900000, 1800000, 3600000]
const spanMs = ref(0)
const viewStart = ref<number | null>(null)
const followLive = ref(true)
const rows = shallowRef<Row[]>([])
const selected = ref<number>()
const gpu = ref(-1)
const error = ref('')
const busy = ref(false)
const clock = ref(Date.now())
const capped = ref(false)
const fullLoaded = ref(false)
const loadedRange = ref<{ from: number, to: number } | null>(null)

// DAW UI state
const dockTab = ref<'snapshot' | 'step' | 'phase' | 'compare'>('snapshot')
const blocksOpen = ref(false)
const hiddenTracks = reactive<Record<string, boolean>>({})
const rulerEl = ref<HTMLElement | null>(null)
const minimapEl = ref<HTMLElement | null>(null)
const rulerWidth = ref(1000)
const hoverTip = ref<{ visible: boolean, x: number, y: number, text: string }>({
  visible: false,
  x: 0,
  y: 0,
  text: '',
})

const fmt = (n: any, suffix = '', scale = 1, digits = 1) =>
  Number.isFinite(n) ? (n / scale).toFixed(digits) + suffix : '—'
const sec = (n: any) => fmt(n, ' s', 1000, 2)
const gib = (n: any) => fmt(n, ' GiB', 2 ** 30, 2)
const time = (t: number) => new Date(t).toLocaleTimeString('zh-CN', { hour12: false })
const fmtSpan = (ms: number) => {
  if (ms <= 0) return '全部时段'
  if (ms < 60000) return `${Math.round(ms / 1000)} 秒`
  if (ms < 3600000) return `${(ms / 60000).toFixed(ms % 60000 === 0 ? 0 : 1)} 分钟`
  return `${(ms / 3600000).toFixed(ms % 3600000 === 0 ? 0 : 1)} 小时`
}
const label = (r: Run) =>
  `${new Date(r.start).toLocaleString('zh-CN', { hour12: false })} · ${r.kind === 'training' ? '训练' : '采样'} · ${phase(r.status)}`

let abort: AbortController | undefined
let seq = 0
let cursor = 0
let rangeTimer: ReturnType<typeof setTimeout> | undefined
let rulerObserver: ResizeObserver | undefined

const frozenEnd = ref<number>()
const liveEnd = computed(() => {
  if (meta.value?.end != null) return meta.value.end
  const lastTs = rows.value.at(-1)?.tsMs
  if (meta.value?.status === 'interrupted') return lastTs ?? clock.value
  return Math.max(clock.value, lastTs ?? 0)
})
const runStart = computed(() => meta.value?.start ?? rows.value[0]?.tsMs ?? 0)
const runEnd = computed(() =>
  Math.max(runStart.value + 1000, followLive.value ? liveEnd.value : (frozenEnd.value ?? liveEnd.value)),
)
const totalSpan = computed(() => Math.max(1000, runEnd.value - runStart.value))
const effectiveSpan = computed(() => {
  if (spanMs.value <= 0 || spanMs.value >= totalSpan.value) return totalSpan.value
  return Math.max(Math.min(MIN_SPAN_MS, totalSpan.value), Math.min(totalSpan.value, spanMs.value))
})
const maxViewStart = computed(() => Math.max(runStart.value, runEnd.value - effectiveSpan.value))
const isFullView = computed(() => effectiveSpan.value >= totalSpan.value)
const left = computed(() => {
  if (isFullView.value) return runStart.value
  if (followLive.value || viewStart.value == null) return maxViewStart.value
  return Math.min(maxViewStart.value, Math.max(runStart.value, viewStart.value))
})
const right = computed(() => (isFullView.value ? runEnd.value : Math.min(runEnd.value, left.value + effectiveSpan.value)))
const at = computed(() => {
  const t = selected.value ?? right.value
  return Math.min(right.value, Math.max(left.value, t))
})
const scrubStep = computed(() => (effectiveSpan.value <= 60000 ? 200 : 1000))
const presetValue = computed(() => (PRESET_SPANS.includes(spanMs.value) ? spanMs.value : -1))
const overviewLeftPct = computed(() => ((left.value - runStart.value) / totalSpan.value) * 100)
const overviewWidthPct = computed(() => Math.max(1.2, ((right.value - left.value) / totalSpan.value) * 100))
const overviewRightPct = computed(() => Math.min(100, overviewLeftPct.value + overviewWidthPct.value))
const fraction = (t: number) => Math.min(1, Math.max(0, (t - left.value) / Math.max(1, right.value - left.value)))
const runFraction = (t: number) => Math.min(1, Math.max(0, (t - runStart.value) / totalSpan.value))

function pauseLive() {
  if (followLive.value) {
    frozenEnd.value = liveEnd.value
    followLive.value = false
  }
}

function merge(items: Row[]) {
  const fresh = items.filter(e => e.cursor > cursor)
  if (!fresh.length) return
  cursor = fresh[fresh.length - 1].cursor
  const all = rows.value.concat(fresh)
  if (all.length > MAX_ROWS) {
    capped.value = true
    fullLoaded.value = false
  }
  rows.value = all.length > MAX_ROWS ? all.slice(-MAX_ROWS) : all
  if (rows.value.length) {
    loadedRange.value = { from: rows.value[0].tsMs, to: rows.value[rows.value.length - 1].tsMs }
  }
}

async function fetchRange(run: Run, current: number, signal: AbortSignal, fromMs: number, toMs?: number) {
  let next = 0
  const collected: Row[] = []
  const query = props.eventsOnly
    ? '&type=alert'
    : `&fromMs=${Math.max(0, Math.floor(fromMs))}${toMs != null ? `&toMs=${Math.ceil(toMs)}` : ''}`
  const target = run.cursor || 0
  while (next < target && current === seq && collected.length < MAX_ROWS) {
    const result = await api(`${base}/${id.value}/events?afterCursor=${next}&limit=1000${query}`, { signal })
    if (current !== seq) return null
    if (result.events?.length) collected.push(...result.events)
    next = Math.max(next, result.nextCursor)
    if (!result.hasMore) break
  }
  return { collected, next, hitCap: collected.length >= MAX_ROWS && next < target }
}

async function loadWindow(fromMs: number, toMs: number) {
  const run = meta.value
  if (!run || props.eventsOnly) return
  const current = ++seq
  abort?.abort()
  abort = new AbortController()
  const signal = abort.signal
  busy.value = true
  error.value = ''
  try {
    const res = await fetchRange(run, current, signal, Math.max(0, fromMs - 5000), toMs + 1)
    if (!res || current !== seq) return
    rows.value = res.collected
    cursor = res.next
    capped.value = res.hitCap
    fullLoaded.value = false
    loadedRange.value = { from: fromMs, to: toMs }
  } catch (e: any) {
    if (!signal.aborted) error.value = e.message
  } finally {
    if (current === seq) busy.value = false
  }
}

function ensureWindowLoaded() {
  if (props.eventsOnly || fullLoaded.value || !meta.value) return
  const r = loadedRange.value
  if (r && left.value >= r.from - 5000 && right.value <= r.to + 5000) return
  clearTimeout(rangeTimer)
  rangeTimer = setTimeout(() => { void loadWindow(left.value, right.value) }, 160)
}

async function load(reset = true) {
  const current = ++seq
  abort?.abort()
  abort = new AbortController()
  const signal = abort.signal
  if (reset) {
    cursor = 0
    rows.value = []
    capped.value = false
    fullLoaded.value = false
    loadedRange.value = null
  }
  busy.value = true
  error.value = ''
  try {
    const list = await api<Run[]>(`${base}/runs`, { signal })
    if (current !== seq) return
    runs.value = list
    if (!id.value) id.value = list[0]?.runId || ''
    const run = list.find(r => r.runId === id.value)
    if (!run) return
    if (!reset && run.cursor < cursor && meta.value?.runId === run.runId) return
    meta.value = run
    const target = run.cursor || 0
    if (props.eventsOnly) {
      const query = '&type=alert'
      while (cursor < target && current === seq) {
        const result = await api(`${base}/${id.value}/events?afterCursor=${cursor}&limit=1000${query}`, { signal })
        if (current !== seq) return
        merge(result.events)
        cursor = Math.max(cursor, result.nextCursor)
        if (!result.hasMore) break
      }
      fullLoaded.value = cursor >= target
      return
    }
    if (reset) {
      if (target <= MAX_ROWS) {
        while (cursor < target && current === seq) {
          const result = await api(`${base}/${id.value}/events?afterCursor=${cursor}&limit=1000&fromMs=0`, { signal })
          if (current !== seq) return
          merge(result.events)
          cursor = Math.max(cursor, result.nextCursor)
          if (!result.hasMore) break
        }
        fullLoaded.value = !capped.value
      } else if (!isFullView.value) {
        const res = await fetchRange(run, current, signal, Math.max(0, left.value - 5000), right.value + 1)
        if (!res || current !== seq) return
        rows.value = res.collected
        cursor = res.next
        capped.value = res.hitCap
        fullLoaded.value = false
        loadedRange.value = { from: left.value, to: right.value }
      } else {
        cursor = Math.max(0, target - MAX_ROWS)
        capped.value = cursor > 0
        while (cursor < target && current === seq) {
          const result = await api(`${base}/${id.value}/events?afterCursor=${cursor}&limit=1000`, { signal })
          if (current !== seq) return
          merge(result.events)
          cursor = Math.max(cursor, result.nextCursor)
          if (!result.hasMore) break
        }
        fullLoaded.value = false
      }
    } else {
      if (!fullLoaded.value && !followLive.value) return
      while (cursor < target && current === seq) {
        const result = await api(`${base}/${id.value}/events?afterCursor=${cursor}&limit=1000`, { signal })
        if (current !== seq) return
        merge(result.events)
        cursor = Math.max(cursor, result.nextCursor)
        if (!result.hasMore) break
      }
    }
  } catch (e: any) {
    if (!signal.aborted) error.value = e.message
  } finally {
    if (current === seq) busy.value = false
  }
}

function switchRun(value: string) {
  id.value = value
  compareId.value = ''
  selected.value = frozenEnd.value = undefined
  spanMs.value = 0
  viewStart.value = null
  followLive.value = true
  gpu.value = -1
  meta.value = undefined
  void load()
}

watch(() => props.eventsOnly, () => void load())
watch(() => store.perfDelta, (msg) => {
  if (!msg || msg.job !== props.job || busy.value) return
  if (msg.meta.runId !== id.value) {
    if (!id.value || !runs.value.some(r => r.runId === msg.meta.runId)) switchRun(msg.meta.runId)
    return
  }
  meta.value = msg.meta
  const r = runs.value.find(item => item.runId === id.value)
  if (r) Object.assign(r, msg.meta)
  if (!followLive.value && !fullLoaded.value) return
  if (msg.events[0]?.cursor > cursor + 1) {
    if (!msg.meta.storageError) {
      void load(false)
      return
    }
    merge([{ type: 'gap', cursor: msg.events[0].cursor - 1, tsMs: msg.events[0].tsMs, reason: '历史记录不完整，已恢复实时监控' }])
  }
  if (props.eventsOnly) {
    merge(msg.events.filter((e: Row) => e.type === 'alert'))
    cursor = msg.meta.cursor
  } else {
    merge(msg.events)
  }
})
watch(() => store.connected, (ok) => {
  if (ok && followLive.value) void load(false)
})

let tick = 0
const timer = setInterval(() => {
  clock.value = Date.now()
  if (++tick % 10 === 0 && !busy.value && followLive.value && (store.running || meta.value?.status === 'running')) {
    void load(false)
  }
}, 1000)

onMounted(() => {
  if (typeof ResizeObserver !== 'undefined' && rulerEl.value) {
    rulerWidth.value = rulerEl.value.clientWidth || 1000
    rulerObserver = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width
      if (w && w > 0) rulerWidth.value = w
    })
    rulerObserver.observe(rulerEl.value)
  }
})
onUnmounted(() => {
  clearInterval(timer)
  clearTimeout(rangeTimer)
  rulerObserver?.disconnect()
  abort?.abort()
  seq++
})
void load()

// ===== Derived Telemetry =====
const visible = computed(() => rows.value.filter(e => e.tsMs >= left.value && e.tsMs <= right.value))
const resources = computed(() => visible.value.filter(e => e.type === 'resource'))
const allResources = computed(() => rows.value.filter(e => e.type === 'resource'))
const gpuIds = computed(() => Array.from(new Set<number>(resources.value.flatMap(e => (e.gpus || []).map((g: any) => g.index)))))
const device = (e?: Row) => e?.gpus?.find((g: any) => g.index === (gpu.value < 0 ? e.primary : gpu.value))

function latest(kind: string, until = at.value) {
  for (let i = rows.value.length - 1; i >= 0; i--) {
    const e = rows.value[i]
    if (e.type === kind && e.tsMs <= until) return e
  }
}

const sample = computed(() => latest('resource'))
const card = computed(() => device(sample.value))
const stale = computed(
  () => followLive.value && meta.value?.status === 'running'
    && (!store.connected || (sample.value && at.value - sample.value.tsMs > 4000)),
)
const stage = computed(() => latest('stage'))
const step = computed(() => latest('step'))
const alloc = computed(() => latest('allocator'))
const progress = computed(() => latest('progress'))

const phaseStats = computed(() => {
  const s = stage.value
  if (!s) return
  const end = rows.value.find(e => e.type === 'stage' && e.cursor > s.cursor)
  const frames = rows.value.filter(e => e.type === 'resource')
  function observations(stamp: (row: Row) => number, amount: (row: Row) => number | undefined) {
    let before: number | undefined
    let after: number | undefined
    let high: number | undefined
    let last = 0
    let n = 0
    for (const frame of frames) {
      const t = stamp(frame)
      const v = amount(frame)
      if (!t || t <= last || v == null || !Number.isFinite(v)) continue
      last = t
      if (t < s!.tsMs) {
        if (t >= s!.tsMs - 4000) before = v
      } else if (!end || t < end.tsMs) {
        high = Math.max(high ?? 0, v)
        n++
      } else {
        if (t < end.tsMs + 4000) after = v
        break
      }
    }
    return `${[before, high, after].map(v => fmt(v, '', 1, 2)).join(' / ')} GiB · ${n} 点`
  }
  return {
    duration: sec((end?.tsMs ?? right.value) - s.tsMs),
    gpu: observations(e => e.gpuTs, e => (device(e)?.memUsed == null ? undefined : device(e).memUsed / 1024)),
    process: observations(e => e.process?.tsMs, e => (e.process?.sharedBytes == null ? undefined : e.process.sharedBytes / 2 ** 30)),
  }
})

const stepStart = computed(() => {
  const s = stage.value
  if (s && (latest('gap')?.cursor ?? 0) > s.cursor) return
  return s && ['data_wait', 'prepare', 'forward', 'loss', 'backward', 'optimizer'].includes(s.phase)
    ? rows.value.find(e => e.type === 'stage' && e.phase === 'data_wait' && e.step === s.step)?.tsMs
    : undefined
})
const timing = computed(() => (step.value ? rows.value.find(e => e.type === 'gpu' && e.measuredStep === step.value?.step) : undefined))
const alerts = computed(() => rows.value.filter(e => ['alert', 'gap', 'oom'].includes(e.type)).reverse())
const activeAlerts = computed(() => alerts.value.filter(a => a.on))
const swapAdjustments = computed(() => rows.value.filter(e => e.type === 'block_swap_adjust'))
const visibleSwapAdjustments = computed(() => swapAdjustments.value.filter(e => e.tsMs >= left.value && e.tsMs <= right.value))
const stepRows = computed(() => visible.value.filter(e => e.type === 'step'))
const stages = computed(() =>
  visible.value.filter(e => e.type === 'stage' && !['prepare', 'idle', 'optimizer', 'loss', 'backward', 'forward'].includes(e.phase)),
)
const allStages = computed(() =>
  rows.value.filter(e => e.type === 'stage' && !['prepare', 'idle', 'optimizer', 'loss', 'backward', 'forward'].includes(e.phase)),
)
const stageColor = (p: string) => (p === 'data_wait' ? '#25879a' : p === 'vae' ? '#bd85e2' : '#dd954a')

const timeline = computed(() =>
  stages.value.map((e, i) => ({
    x: fraction(e.tsMs) * 1000,
    w: Math.max(0.8, (fraction(stages.value[i + 1]?.tsMs ?? right.value) - fraction(e.tsMs)) * 1000),
    phase: e.phase,
    color: stageColor(e.phase),
  })),
)
const minimapStages = computed(() =>
  allStages.value.map((e, i) => ({
    x: runFraction(e.tsMs) * 1000,
    w: Math.max(1, (runFraction(allStages.value[i + 1]?.tsMs ?? runEnd.value) - runFraction(e.tsMs)) * 1000),
    color: stageColor(e.phase),
  })),
)

// Miniature multi-track paths inside the Audition Overview Minimap
const minimapTracks = computed(() => {
  const src = allResources.value
  const defs: [string, number, (e: Row) => number | undefined][] = [
    ['#2dd4bf', 11, e => (device(e)?.memUsed == null ? undefined : device(e).memUsed / 1024)],
    ['#c084fc', 17, e => (e.process?.sharedBytes == null ? undefined : e.process.sharedBytes / 2 ** 30)],
    ['#60a5fa', 23, e => device(e)?.pcieRxMBps],
    ['#fb7185', 29, e => device(e)?.powerDraw],
  ]
  return defs.map(([color, baseY, get]) => {
    let max = 0
    for (const e of src) {
      const v = get(e)
      if (v != null && Number.isFinite(v)) max = Math.max(max, v)
    }
    let d = ''
    let started = false
    let lastBucket = -1
    for (const e of src) {
      const v = get(e)
      if (v == null || !Number.isFinite(v)) {
        started = false
        continue
      }
      const x = Math.round(runFraction(e.tsMs) * 500) * 2
      if (x === lastBucket) continue
      lastBucket = x
      const y = +(baseY - (v / Math.max(max, 0.001)) * 4.5).toFixed(1)
      d += `${started ? 'L' : 'M'}${x} ${y}`
      started = true
    }
    return { color, d }
  })
})

const selectedStep = computed(() => stage.value?.step || step.value?.step || '—')
const peak = computed(() => resources.value.reduce((a, e) => Math.max(a, device(e)?.memUsed ?? -1), -1))
const pct = computed(() => fraction(at.value) * 100)

// Dynamic Time Ruler Ticks
const rulerTicks = computed(() => {
  const w = Math.max(300, rulerWidth.value)
  const span = Math.max(1000, right.value - left.value)
  const steps = [1000, 2000, 5000, 10000, 15000, 30000, 60000, 120000, 300000, 600000, 1800000]
  const targetTicks = Math.max(4, Math.floor(w / 115))
  const major = steps.find(s => span / s <= targetTicks) || 1800000
  const minor = major / 5
  const first = Math.ceil(left.value / minor) * minor
  const out: { x: number, major: boolean, label: string }[] = []
  for (let t = first; t <= right.value; t += minor) {
    const x = fraction(t) * w
    const isMajor = Math.abs(t % major) < 50
    out.push({
      x,
      major: isMajor,
      label: isMajor && x > 26 && x < w - 42 ? time(t) : '',
    })
  }
  return out
})

const tracks = computed(() => {
  const defs: [string, string, string, Row[], (e: Row) => number | undefined][] = [
    ['训练步', 's', '#38bdf8', stepRows.value, e => e.wallMs / 1000],
    ['整卡显存', 'GiB', '#2dd4bf', resources.value, e => (device(e)?.memUsed == null ? undefined : device(e).memUsed / 1024)],
    ['进程共享', 'GiB', '#c084fc', resources.value, e => (e.process?.sharedBytes == null ? undefined : e.process.sharedBytes / 2 ** 30)],
    ['PCIe RX', 'MB/s', '#60a5fa', resources.value, e => device(e)?.pcieRxMBps],
    ['PCIe TX', 'MB/s', '#f59e0b', resources.value, e => device(e)?.pcieTxMBps],
    ['功耗', 'W', '#fb7185', resources.value, e => device(e)?.powerDraw],
    ['利用率', '%', '#84cc16', resources.value, e => device(e)?.util],
  ]
  return defs.map(([name, unit, color, source, get]) => {
    let max = 0
    let last: number | undefined
    let prev = 0
    let points = ''
    let area = ''
    let index = -1
    let minY = 0
    let maxY = 0
    let areaOpen = false
    let lastX = 0
    for (const e of source) {
      const v = get(e)
      if (v != null && Number.isFinite(v)) max = Math.max(max, v)
    }
    for (const e of source) {
      const v = get(e)
      if (e.tsMs <= at.value) last = v
      if (v == null || !Number.isFinite(v)) {
        if (areaOpen && unit !== 's') {
          area += `L${lastX} 42Z`
          areaOpen = false
        }
        prev = 0
        continue
      }
      const x = Math.round(fraction(e.tsMs) * 1000)
      const y = 39 - Math.round((v / Math.max(max, 0.001)) * 34)
      if (x === index && prev) {
        minY = Math.min(minY, y)
        maxY = Math.max(maxY, y)
      } else {
        if (prev && minY !== maxY) points += `L${index} ${minY}V${maxY}`
        const breakLine = !prev || e.tsMs - prev > 3200 || unit === 's'
        points += `${breakLine ? 'M' : 'L'}${x} ${unit === 's' ? 40 : y}V${y}`
        if (unit !== 's') {
          if (breakLine) {
            if (areaOpen) area += `L${lastX} 42Z`
            area += `M${x} 42L${x} ${y}`
            areaOpen = true
          } else {
            area += `L${x} ${y}`
          }
        }
        index = x
        lastX = x
        minY = maxY = y
      }
      prev = e.tsMs
    }
    if (prev && minY !== maxY) points += `L${index} ${minY}V${maxY}`
    if (areaOpen && unit !== 's') area += `L${lastX} 42Z`
    return { name, unit, color, points, area, max, last }
  })
})

// ===== Range, Zoom, Pan & Audition Minimap Interactions =====
function setWindowBounds(nextLeft: number, nextRight: number) {
  pauseLive()
  const total = totalSpan.value
  const span = Math.max(Math.min(MIN_SPAN_MS, total), Math.min(total, Math.round(nextRight - nextLeft)))
  if (span >= total) {
    spanMs.value = 0
    viewStart.value = runStart.value
  } else {
    const maxStart = Math.max(runStart.value, runEnd.value - span)
    spanMs.value = span
    viewStart.value = Math.min(maxStart, Math.max(runStart.value, Math.round(nextLeft)))
  }
  ensureWindowLoaded()
}

function setRange(nextSpan: number, anchorTs?: number, anchorRatio = 0.5) {
  pauseLive()
  const total = totalSpan.value
  if (nextSpan <= 0 || nextSpan >= total) {
    spanMs.value = 0
    viewStart.value = runStart.value
  } else {
    const clampedSpan = Math.max(Math.min(MIN_SPAN_MS, total), Math.min(total, Math.round(nextSpan)))
    const anchor = anchorTs ?? at.value
    const maxStart = Math.max(runStart.value, runEnd.value - clampedSpan)
    spanMs.value = clampedSpan
    viewStart.value = Math.min(maxStart, Math.max(runStart.value, Math.round(anchor - clampedSpan * anchorRatio)))
  }
  ensureWindowLoaded()
}

function zoom(factor: number, anchorTs?: number, anchorRatio = 0.5) {
  const cur = effectiveSpan.value
  const next = Math.round(cur * factor)
  if (factor > 1 && next >= totalSpan.value) setRange(0)
  else setRange(next, anchorTs, anchorRatio)
}

function onPresetChange(ev: Event) {
  const val = Number((ev.target as HTMLSelectElement).value)
  if (val < 0) return
  if (val === 0) {
    spanMs.value = 0
    viewStart.value = runStart.value
    ensureWindowLoaded()
    return
  }
  if (followLive.value) {
    spanMs.value = val
    viewStart.value = null
    ensureWindowLoaded()
  } else {
    setRange(val, at.value, 0.5)
  }
}

function onRangeInput(ev: Event) {
  pauseLive()
  const nextLeft = Number((ev.target as HTMLInputElement).value)
  const prevOffset = at.value - left.value
  viewStart.value = Math.min(maxViewStart.value, Math.max(runStart.value, nextLeft))
  if (selected.value != null) {
    selected.value = Math.min(right.value, Math.max(left.value, viewStart.value + prevOffset))
  }
  ensureWindowLoaded()
}

// Audition Minimap Drag / Resize Handles / Click / Wheel
let mmDrag: { mode: 'pan' | 'left' | 'right', startX: number, origL: number, origR: number, width: number } | null = null

function onMinimapPointerDown(ev: PointerEvent) {
  if (ev.button !== 0 || !minimapEl.value) return
  const rect = minimapEl.value.getBoundingClientRect()
  const target = ev.target as HTMLElement
  const mode = target.dataset.mmHandle as 'pan' | 'left' | 'right' | undefined
  if (mode) {
    mmDrag = { mode, startX: ev.clientX, origL: left.value, origR: right.value, width: Math.max(1, rect.width) }
    minimapEl.value.setPointerCapture?.(ev.pointerId)
  } else {
    if (isFullView.value) return
    pauseLive()
    const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / Math.max(1, rect.width)))
    const centerTs = runStart.value + ratio * totalSpan.value
    const nextLeft = Math.round(centerTs - effectiveSpan.value / 2)
    viewStart.value = Math.min(maxViewStart.value, Math.max(runStart.value, nextLeft))
    if (selected.value != null && (selected.value < left.value || selected.value > right.value)) {
      selected.value = Math.round(centerTs)
    }
    ensureWindowLoaded()
  }
}

function onMinimapPointerMove(ev: PointerEvent) {
  if (!mmDrag) return
  const dt = ((ev.clientX - mmDrag.startX) / mmDrag.width) * totalSpan.value
  const minS = Math.min(MIN_SPAN_MS, totalSpan.value)
  if (mmDrag.mode === 'pan') {
    if (isFullView.value) return
    setWindowBounds(mmDrag.origL + dt, mmDrag.origR + dt)
  } else if (mmDrag.mode === 'left') {
    const nl = Math.min(mmDrag.origR - minS, Math.max(runStart.value, mmDrag.origL + dt))
    setWindowBounds(nl, mmDrag.origR)
  } else if (mmDrag.mode === 'right') {
    const nr = Math.max(mmDrag.origL + minS, Math.min(runEnd.value, mmDrag.origR + dt))
    setWindowBounds(mmDrag.origL, nr)
  }
}

function onMinimapPointerUp() {
  mmDrag = null
}

function onMinimapWheel(ev: WheelEvent) {
  if (!meta.value || !minimapEl.value) return
  const rect = minimapEl.value.getBoundingClientRect()
  const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / Math.max(1, rect.width)))
  const anchor = runStart.value + ratio * totalSpan.value
  const viewRatio = Math.min(1, Math.max(0, (anchor - left.value) / Math.max(1, right.value - left.value)))
  zoom(ev.deltaY < 0 ? 0.65 : 1.5, anchor, viewRatio)
}

// Ruler Scrubbing
let rulerScrubbing = false
function scrubAtElement(el: Element, clientX: number) {
  pauseLive()
  const rect = el.getBoundingClientRect()
  const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)))
  selected.value = left.value + Math.round(ratio * (right.value - left.value))
}
function onRulerPointerDown(ev: PointerEvent) {
  if (ev.button !== 0) return
  rulerScrubbing = true
  ;(ev.currentTarget as Element).setPointerCapture?.(ev.pointerId)
  scrubAtElement(ev.currentTarget as Element, ev.clientX)
}
function onRulerPointerMove(ev: PointerEvent) {
  if (!rulerScrubbing) return
  scrubAtElement(ev.currentTarget as Element, ev.clientX)
}
function onRulerPointerUp() {
  rulerScrubbing = false
}

function onScrub(ev: Event) {
  pauseLive()
  selected.value = Number((ev.target as HTMLInputElement).value)
}

function onWheel(ev: WheelEvent) {
  if (!meta.value) return
  const rect = (ev.currentTarget as Element).getBoundingClientRect()
  const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / Math.max(1, rect.width)))
  const anchor = left.value + ratio * (right.value - left.value)
  zoom(ev.deltaY < 0 ? 0.6 : 1.6, anchor, ratio)
}

let dragState: { startX: number, startLeft: number, width: number, moved: boolean } | null = null
function onPointerDown(ev: PointerEvent) {
  if (ev.button !== 0) return
  const rect = (ev.currentTarget as Element).getBoundingClientRect()
  dragState = { startX: ev.clientX, startLeft: left.value, width: Math.max(1, rect.width), moved: false }
}
function onPointerMove(ev: PointerEvent, trackName?: string, trackUnit?: string) {
  const rect = (ev.currentTarget as Element).getBoundingClientRect()
  const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / Math.max(1, rect.width)))
  const ts = left.value + ratio * (right.value - left.value)
  if (trackName) {
    hoverTip.value = {
      visible: true,
      x: Math.min(window.innerWidth - 190, ev.clientX + 12),
      y: Math.max(8, ev.clientY - 30),
      text: `${time(ts)} · ${trackName}${trackUnit ? ` (${trackUnit})` : ''}`,
    }
  }
  if (!dragState || isFullView.value) return
  const dx = ev.clientX - dragState.startX
  if (!dragState.moved && Math.abs(dx) < 4) return
  dragState.moved = true
  pauseLive()
  const deltaMs = Math.round((-dx / dragState.width) * effectiveSpan.value)
  viewStart.value = Math.min(maxViewStart.value, Math.max(runStart.value, dragState.startLeft + deltaMs))
  ensureWindowLoaded()
}
function onPointerUp() {
  if (dragState?.moved) {
    setTimeout(() => { dragState = null }, 0)
  } else {
    dragState = null
  }
}
function onTrackLeave() {
  hoverTip.value.visible = false
  onPointerUp()
}
function point(ev: MouseEvent) {
  if (dragState?.moved) return
  scrubAtElement(ev.currentTarget as Element, ev.clientX)
}

function inspect(e: Row) {
  pauseLive()
  const span = Math.min(totalSpan.value, 240000)
  selected.value = e.tsMs
  setRange(span, e.tsMs, 0.5)
  emit('inspect')
}
function jumpFirstAlert() {
  const target = activeAlerts.value[0] || alerts.value[0]
  if (target) inspect(target)
}
function resetRange() {
  spanMs.value = 0
  viewStart.value = runStart.value
  ensureWindowLoaded()
}
function live() {
  followLive.value = true
  selected.value = frozenEnd.value = undefined
  viewStart.value = null
  void load()
}
function toggleTrack(name: string) {
  hiddenTracks[name] = !hiddenTracks[name]
}
function exportUrl(format: string) {
  return `${base}/${id.value}/export?format=${format}&fromMs=${left.value}&toMs=${right.value + 1}`
}
</script>

<template>
  <section class="performance flex flex-col flex-1 min-h-0 overflow-hidden rounded-lg border bg-card text-card-foreground" @keydown.esc="live">
    <!-- Top Run & Export Toolbar -->
    <header class="flex flex-wrap items-center gap-2 border-b bg-card px-3 py-2 shrink-0">
      <select
        aria-label="历史运行"
        class="perf-native-select max-w-[300px]"
        :value="id"
        @change="switchRun(($event.target as HTMLSelectElement).value)"
      >
        <option v-for="r in runs" :key="r.runId" :value="r.runId">{{ label(r) }}</option>
      </select>

      <select
        v-if="meta && !eventsOnly"
        aria-label="GPU"
        v-model.number="gpu"
        class="perf-native-select w-[132px]"
      >
        <option :value="-1">任务 GPU {{ meta.primary ?? '—' }}</option>
        <option v-for="n in gpuIds" :key="n" :value="n">GPU {{ n }}</option>
      </select>

      <Button variant="outline" size="xs" @click="load(false)">
        <RefreshCw :class="cn(busy && 'animate-spin')" />
        刷新
      </Button>

      <template v-if="meta">
        <Separator orientation="vertical" class="h-4" />
        <Button as="a" variant="outline" size="xs" :href="exportUrl('csv')">
          <Download />
          CSV
        </Button>
        <Button as="a" variant="outline" size="xs" :href="exportUrl('jsonl')">
          <Download />
          JSONL
        </Button>
      </template>

      <span v-if="busy" class="text-xs text-muted-foreground">读取中…</span>

      <div v-if="meta" class="ml-auto flex flex-wrap items-center gap-2 text-xs text-muted-foreground font-mono">
        <span>{{ id.slice(0, 8) }} · {{ meta.settings?.mode === 'detail' ? '详细' : '轻量' }} · 交换 {{ meta.settings?.swap ?? '—' }} 块 · PID {{ meta.pid ?? '—' }}</span>
        <Badge :variant="meta.status === 'failed' ? 'destructive' : meta.status === 'running' ? 'default' : 'secondary'">
          {{ phase(meta.status) }}
        </Badge>
      </div>
    </header>

    <!-- Error / Empty Banners -->
    <div v-if="error || meta?.storageError" class="px-3 pt-2 shrink-0">
      <Alert variant="destructive" class="py-2">
        <AlertTriangle />
        <AlertTitle class="text-xs">监控异常</AlertTitle>
        <AlertDescription class="text-xs">{{ error || meta?.storageError }}</AlertDescription>
      </Alert>
    </div>

    <div v-if="!meta && !busy" class="flex flex-1 items-center justify-center p-8 text-center">
      <div class="max-w-md flex flex-col items-center gap-2">
        <p class="text-sm font-medium text-foreground">暂无性能记录</p>
        <p class="text-xs text-muted-foreground leading-relaxed">
          请在资源栏选择「轻量」或「详细」，保存任务后启动训练或采样。已有进程不会补录。
        </p>
      </div>
    </div>

    <!-- Events-Only Mode -->
    <div v-else-if="meta && eventsOnly" class="flex-1 min-h-0 overflow-y-auto p-3 flex flex-col gap-2">
      <div class="flex items-center justify-between">
        <h3 class="text-sm font-semibold">诊断事件 · {{ alerts.length }}</h3>
        <Badge v-if="meta.alerts?.length" variant="destructive">
          {{ meta.status === 'running' ? '当前告警' : '结束时告警' }} · {{ meta.alerts.join(' / ') }}
        </Badge>
      </div>
      <p v-if="!alerts.length" class="text-xs text-muted-foreground py-4">当前已加载范围内没有诊断事件。</p>
      <button
        v-for="e in alerts"
        :key="e.cursor"
        class="event flex items-center gap-3 rounded-md border bg-background px-3 py-2 text-left text-xs transition-colors hover:border-primary hover:bg-accent"
        @click="inspect(e)"
      >
        <time class="font-mono text-muted-foreground shrink-0">{{ time(e.tsMs) }}</time>
        <Badge :variant="e.on ? 'destructive' : 'secondary'" class="font-mono shrink-0">
          {{ e.code || e.type }}{{ e.code !== 'SWAP' && e.on === false ? ' 恢复' : '' }}
        </Badge>
        <span class="font-medium shrink-0">{{ phase(e.phase) }}</span>
        <span class="text-muted-foreground truncate flex-1">{{ e.reason || '显存分配失败' }}</span>
        <ArrowUpRight class="size-3.5 text-primary shrink-0" />
      </button>
    </div>

    <!-- Direction A: Audition DAW Multitrack Workbench -->
    <template v-else-if="meta">
      <!-- Compact KPI & Alert Strip -->
      <section class="perf-kpi-strip border-b bg-card shrink-0">
        <div class="perf-kpi-cell">
          <div class="flex items-center justify-between gap-2 text-xs text-muted-foreground">
            <span>选中阶段</span>
            <span class="font-mono">{{ stage ? sec(at - stage.tsMs) : '—' }}</span>
          </div>
          <div class="flex items-baseline gap-2">
            <strong class="text-sm font-semibold text-foreground">{{ phase(stage?.phase || meta.phase) }}</strong>
            <span v-if="sample" class="text-xs text-muted-foreground font-mono">距采样 {{ sec(at - sample.tsMs) }}</span>
          </div>
        </div>

        <div class="perf-kpi-cell">
          <div class="flex items-center justify-between gap-2 text-xs text-muted-foreground">
            <span>已完成 / 当前步</span>
            <span class="font-mono">{{ step?.bucket || '—' }}</span>
          </div>
          <div class="flex items-baseline gap-2 font-mono">
            <strong class="text-sm font-semibold text-foreground">{{ step?.step ?? '—' }} / {{ selectedStep }}</strong>
            <span v-if="step?.wallMs != null" class="text-xs text-muted-foreground">{{ sec(step.wallMs) }}</span>
          </div>
        </div>

        <div class="perf-kpi-cell">
          <div class="flex items-center justify-between gap-2 text-xs text-muted-foreground">
            <span>P50 / P95 · {{ meta.n || 0 }} 步</span>
            <span class="font-mono">P99 {{ sec(meta.p99) }}</span>
          </div>
          <div class="flex items-baseline gap-2 font-mono">
            <strong class="text-sm font-semibold text-foreground">{{ sec(meta.p50) }}</strong>
            <span class="text-xs text-muted-foreground">P95 {{ sec(meta.p95) }} · 最长 {{ sec(meta.max) }}</span>
          </div>
        </div>

        <div class="perf-kpi-cell">
          <div class="flex items-center justify-between gap-2 text-xs text-muted-foreground">
            <span>窗口整卡峰值</span>
            <span>按秒观测</span>
          </div>
          <div class="flex items-baseline gap-2 font-mono">
            <strong class="text-sm font-semibold text-foreground">{{ peak < 0 ? '—' : fmt(peak, ' GiB', 1024, 2) }}</strong>
          </div>
        </div>

        <button
          v-if="meta.alerts?.length"
          type="button"
          class="perf-alert-chip flex items-center gap-2 border-l px-3 py-1.5 text-xs font-medium text-destructive transition-colors"
          @click="jumpFirstAlert"
        >
          <AlertTriangle class="size-3.5 shrink-0" />
          <span>{{ meta.status === 'running' ? '当前告警' : '结束时告警' }} · {{ meta.alerts.join(' / ') }}</span>
          <ArrowUpRight class="size-3.5 shrink-0" />
        </button>
      </section>

      <!-- Contextual Runtime Notices -->
      <div v-if="capped || stale || (stepStart && !stale) || stage?.phase === 'denoise'" class="flex flex-wrap items-center gap-x-4 gap-y-1 border-b bg-muted/40 px-3 py-1.5 text-xs shrink-0">
        <span v-if="capped" class="font-medium text-destructive">当前窗口超过 30,000 条记录上限，放大或拖动范围可查看其他时段，完整范围可导出。</span>
        <span v-if="stale" class="font-medium text-destructive">监控数据未更新，当前显示最后一次快照。暂时无法判断本步耗时。</span>
        <span v-if="stepStart && !stale" class="text-muted-foreground">当前更新已持续 <b class="font-mono text-foreground">{{ sec(at - stepStart) }}</b> · 阶段以主机最后上报为准</span>
        <span v-if="stage?.phase === 'denoise'" class="text-muted-foreground">第 {{ stage.image }} 组 · 去噪 <b class="font-mono text-foreground">{{ progress && progress.tsMs >= stage.tsMs ? progress.index : 0 }} / {{ stage.total }}</b></span>
      </div>

      <!-- Audition Overview Minimap + Time Ruler Header -->
      <div class="perf-audition-bar border-b bg-card shrink-0">
        <div class="flex flex-col justify-center border-r px-3 py-1.5">
          <div class="font-mono text-base font-bold leading-tight text-primary">{{ time(at) }}</div>
          <div class="font-mono text-[11px] text-muted-foreground">窗口 {{ fmtSpan(effectiveSpan) }}</div>
        </div>

        <div class="flex flex-col min-w-0">
          <!-- Overview Minimap Navigator with Resizable Handles -->
          <div
            ref="minimapEl"
            class="perf-minimap"
            title="拖动选区平移 · 拖动左右手柄缩放 · 滚轮以光标为锚点缩放"
            @pointerdown="onMinimapPointerDown"
            @pointermove="onMinimapPointerMove"
            @pointerup="onMinimapPointerUp"
            @pointercancel="onMinimapPointerUp"
            @wheel.prevent="onMinimapWheel"
          >
            <svg class="perf-minimap-svg" viewBox="0 0 1000 32" preserveAspectRatio="none">
              <rect
                v-for="(s, i) in minimapStages"
                :key="'ms-' + i"
                :x="s.x"
                y="1"
                :width="s.w"
                height="4"
                :fill="s.color"
                opacity="0.85"
              />
              <path
                v-for="(mt, i) in minimapTracks"
                :key="'mt-' + i"
                :d="mt.d"
                fill="none"
                :stroke="mt.color"
                stroke-width="1.2"
                opacity="0.85"
              />
              <line
                v-for="a in activeAlerts"
                :key="'ma-' + a.cursor"
                :x1="runFraction(a.tsMs) * 1000"
                y1="0"
                :x2="runFraction(a.tsMs) * 1000"
                y2="32"
                stroke="#f87171"
                stroke-width="2"
              />
              <line
                v-for="m in swapAdjustments"
                :key="'msw-' + m.cursor"
                :x1="runFraction(m.tsMs) * 1000"
                y1="0"
                :x2="runFraction(m.tsMs) * 1000"
                y2="32"
                stroke="#f59e0b"
                stroke-width="2"
              />
            </svg>
            <div class="perf-mm-mask left-0" :style="{ width: overviewLeftPct + '%' }" />
            <div class="perf-mm-mask right-0" :style="{ width: Math.max(0, 100 - overviewRightPct) + '%' }" />
            <div
              class="perf-mm-win"
              data-mm-handle="pan"
              :style="{ left: overviewLeftPct + '%', width: overviewWidthPct + '%' }"
            >
              <div class="perf-mm-handle left" data-mm-handle="left" title="拖动左边界缩放" />
              <div class="perf-mm-handle right" data-mm-handle="right" title="拖动右边界缩放" />
            </div>
            <div class="perf-mm-playhead" :style="{ left: (runFraction(at) * 100) + '%' }" />
          </div>

          <!-- Dynamic Time Ruler -->
          <div
            ref="rulerEl"
            class="perf-ruler"
            title="点击或拖动标尺移动游标"
            @pointerdown="onRulerPointerDown"
            @pointermove="onRulerPointerMove"
            @pointerup="onRulerPointerUp"
            @pointercancel="onRulerPointerUp"
            @wheel.prevent="onWheel"
          >
            <svg class="size-full block">
              <template v-for="(tk, idx) in rulerTicks" :key="idx">
                <line
                  :x1="tk.x"
                  :y1="tk.major ? 10 : 16"
                  :x2="tk.x"
                  y2="22"
                  stroke="var(--border)"
                  :stroke-width="tk.major ? 1.2 : 1"
                />
                <text
                  v-if="tk.label"
                  :x="tk.x + 3"
                  y="11"
                  fill="var(--muted-foreground)"
                  font-size="10.5"
                  class="font-mono"
                >{{ tk.label }}</text>
              </template>
            </svg>
            <svg
              v-if="pct >= 0 && pct <= 100"
              class="perf-ruler-cap"
              :style="{ left: pct + '%' }"
              viewBox="0 0 12 12"
            >
              <polygon points="0,0 12,0 6,11" fill="var(--destructive)" />
            </svg>
          </div>
        </div>
      </div>

      <!-- Synchronized Multitrack Viewport -->
      <div class="perf-tracks-scroll flex-1 min-h-0 overflow-y-auto overflow-x-hidden">
        <!-- Stage Lane -->
        <div class="perf-track-row perf-stage-row">
          <div class="perf-track-head">
            <span class="perf-track-accent bg-primary" />
            <span class="text-xs font-medium text-foreground whitespace-nowrap">阶段</span>
            <span class="ml-auto text-xs font-mono font-medium text-foreground truncate">{{ phase(stage?.phase || meta.phase) }}</span>
          </div>
          <div class="perf-track-lane">
            <svg
              viewBox="0 0 1000 16"
              preserveAspectRatio="none"
              @click="point"
              @wheel.prevent="onWheel"
              @pointerdown="onPointerDown"
              @pointermove="onPointerMove($event, '阶段')"
              @pointerup="onPointerUp"
              @pointerleave="onTrackLeave"
            >
              <rect
                v-for="(s, i) in timeline"
                :key="i"
                :x="s.x"
                y="1"
                :width="s.w"
                height="14"
                rx="1.5"
                :fill="s.color"
              >
                <title>{{ phase(s.phase) }}</title>
              </rect>
              <path
                v-for="m in visibleSwapAdjustments"
                :key="'ssw-' + m.cursor"
                :d="'M' + (1000 * fraction(m.tsMs)) + ' 0v16'"
                stroke="#f59e0b"
                stroke-width="2"
                vector-effect="non-scaling-stroke"
              >
                <title>OOM 自动调整 Blocks to Swap：{{ m.fromBlocks }} → {{ m.toBlocks }}</title>
              </path>
              <path :d="'M' + (10 * pct) + ' 0v16'" stroke="var(--destructive)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
            </svg>
          </div>
        </div>

        <!-- Telemetry Metric Tracks -->
        <div
          v-for="t in tracks"
          :key="t.name"
          :class="cn('perf-track-row', hiddenTracks[t.name] && 'opacity-40')"
        >
          <div class="perf-track-head">
            <span class="perf-track-accent" :style="{ background: t.color }" />
            <Button
              variant="ghost"
              size="icon-xs"
              class="size-5 shrink-0 text-muted-foreground"
              :aria-label="'切换 ' + t.name + ' 显示'"
              @click="toggleTrack(t.name)"
            >
              <EyeOff v-if="hiddenTracks[t.name]" />
              <Eye v-else />
            </Button>
            <div class="flex items-baseline justify-between gap-2 min-w-0 flex-1">
              <span class="text-xs font-medium text-foreground whitespace-nowrap">{{ t.name }}</span><span class="font-mono text-xs font-semibold text-foreground whitespace-nowrap">{{ fmt(t.last, ' ' + t.unit) }}</span>
            </div>
          </div>
          <div class="perf-track-lane">
            <svg
              viewBox="0 0 1000 42"
              preserveAspectRatio="none"
              :aria-label="t.name"
              @click="point"
              @wheel.prevent="onWheel"
              @pointerdown="onPointerDown"
              @pointermove="onPointerMove($event, t.name, t.unit)"
              @pointerup="onPointerUp"
              @pointerleave="onTrackLeave"
            >
              <line x1="0" y1="14" x2="1000" y2="14" stroke="var(--border)" stroke-dasharray="2 4" opacity="0.55" vector-effect="non-scaling-stroke" />
              <line x1="0" y1="28" x2="1000" y2="28" stroke="var(--border)" stroke-dasharray="2 4" opacity="0.55" vector-effect="non-scaling-stroke" />
              <path v-if="!hiddenTracks[t.name] && t.area" :d="t.area" :fill="t.color" opacity="0.12" />
              <path
                v-if="!hiddenTracks[t.name]"
                :d="t.points"
                fill="none"
                :stroke="t.color"
                :stroke-width="t.unit === 's' ? 2.1 : 1.6"
                vector-effect="non-scaling-stroke"
              />
              <path
                v-for="a in activeAlerts.filter(a => a.tsMs >= left && a.tsMs <= right)"
                :key="a.cursor"
                :d="'M' + (1000 * fraction(a.tsMs)) + ' 0v42'"
                stroke="#f87171"
                stroke-dasharray="3 3"
                vector-effect="non-scaling-stroke"
              />
              <path
                v-for="m in visibleSwapAdjustments"
                :key="'tsw-' + m.cursor"
                :d="'M' + (1000 * fraction(m.tsMs)) + ' 0v42'"
                stroke="#f59e0b"
                stroke-width="1.8"
                stroke-dasharray="4 2"
                vector-effect="non-scaling-stroke"
              >
                <title>OOM 自动调整 Blocks to Swap：{{ m.fromBlocks }} → {{ m.toBlocks }}</title>
              </path>
              <path :d="'M' + (10 * pct) + ' 0v42'" stroke="var(--destructive)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
            </svg>
          </div>
        </div>
      </div>

      <!-- Transport, Zoom & Accessible Keyboard Scrubbing Bar -->
      <div class="flex flex-wrap items-center justify-between gap-2 border-y bg-card px-3 py-1.5 text-xs shrink-0">
        <div class="flex flex-wrap items-center gap-1.5">
          <select aria-label="时间窗口" class="perf-native-select h-6 py-0 text-xs w-[108px]" :value="presetValue" @change="onPresetChange">
            <option :value="0">全部时段</option>
            <option :value="60000">1 分钟</option>
            <option :value="300000">5 分钟</option>
            <option :value="900000">15 分钟</option>
            <option :value="1800000">30 分钟</option>
            <option :value="3600000">60 分钟</option>
            <option v-if="presetValue === -1" :value="-1">缩放 {{ fmtSpan(effectiveSpan) }}</option>
          </select>
          <Button variant="outline" size="xs" aria-label="放大时间范围" :disabled="effectiveSpan <= MIN_SPAN_MS" @click="zoom(0.5)">
            <ZoomIn />
            放大 +
          </Button>
          <Button variant="outline" size="xs" aria-label="缩小时间范围" :disabled="isFullView" @click="zoom(2)">
            <ZoomOut />
            缩小 -
          </Button>
          <Button variant="outline" size="xs" aria-label="显示全部时段" :disabled="isFullView" @click="resetRange">
            <Maximize2 />
            全部
          </Button>
          <Button variant="default" size="xs" @click="live">
            <Radio />
            返回最新
          </Button>
        </div>

        <div class="flex flex-wrap items-center gap-3 text-muted-foreground">
          <label class="flex items-center gap-1.5">
            <span>游标</span>
            <input
              aria-label="选中时间"
              type="range"
              class="perf-mini-range w-24"
              :min="left"
              :max="right"
              :step="scrubStep"
              :value="at"
              @input="onScrub"
            >
          </label>
          <label class="flex items-center gap-1.5">
            <span>平移</span>
            <input
              aria-label="显示范围"
              type="range"
              class="perf-mini-range w-24"
              :min="runStart"
              :max="maxViewStart"
              :step="1000"
              :value="left"
              :disabled="isFullView"
              @input="onRangeInput"
            >
          </label>
          <span class="hidden xl:inline-flex items-center gap-2.5">
            <span><i class="perf-dot" style="background:#25879a" />训练</span>
            <span><i class="perf-dot" style="background:#bd85e2" />解码</span>
            <span><i class="perf-dot" style="background:#dd954a" />其他</span>
            <span><i class="perf-dot" style="background:#f87171" />告警</span>
            <span><i class="perf-dot" style="background:#f59e0b" />自动换块</span>
          </span>
          <span class="font-mono">{{ time(left) }} — {{ time(right) }}</span>
        </div>
      </div>

      <!-- Bottom Docked Inspector (shadcn-vue Tabs) -->
      <section class="perf-dock shrink-0 bg-card flex flex-col min-h-0">
        <Tabs v-model="dockTab" class="flex flex-col flex-1 min-h-0 gap-0">
          <div class="flex items-center justify-between gap-2 border-b px-3 py-1.5 shrink-0">
            <TabsList class="h-7">
              <TabsTrigger value="snapshot" class="text-xs px-2.5 py-0.5">资源快照 &amp; 分配器</TabsTrigger>
              <TabsTrigger value="step" class="text-xs px-2.5 py-0.5">步骤耗时 &amp; GPU 区间</TabsTrigger>
              <TabsTrigger value="phase" class="text-xs px-2.5 py-0.5">选中阶段统计</TabsTrigger>
              <TabsTrigger value="compare" class="text-xs px-2.5 py-0.5">历史运行对比</TabsTrigger>
            </TabsList>
            <span class="text-[11px] text-muted-foreground hidden md:inline">
              全程 {{ time(runStart) }} — {{ time(runEnd) }} · 滚轮缩放 / 拖拽平移 / 缩略条手柄缩放
            </span>
          </div>

          <div class="flex-1 min-h-0 overflow-y-auto p-3">
            <!-- Tab 1: Resource Snapshot & Allocator -->
            <TabsContent value="snapshot" class="mt-0">
              <div class="grid grid-cols-1 gap-2.5 lg:grid-cols-3">
                <Card class="gap-2 py-3 shadow-none">
                  <CardHeader class="px-3 pb-0">
                    <CardTitle class="text-xs font-semibold flex items-center justify-between">
                      <span>资源快照 · GPU {{ card?.index ?? '—' }}</span>
                      <span class="font-mono font-normal text-muted-foreground">{{ sample ? time(sample.tsMs) : '—' }}</span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent class="px-3 flex flex-col gap-1 text-xs">
                    <div class="perf-kv"><span>可用 RAM / CPU</span><b>{{ gib(sample?.ramAvailableBytes) }} · {{ fmt(sample?.cpu, '%') }}</b></div>
                    <div class="perf-kv"><span>输出卷剩余</span><b>{{ gib(sample?.outputFreeBytes) }}</b></div>
                    <div class="perf-kv"><span>进程专用显存</span><b>{{ gib(sample?.process?.dedicatedBytes) }}</b></div>
                    <div class="perf-kv"><span>进程共享显存</span><b>{{ gib(sample?.process?.sharedBytes) }}</b></div>
                    <div class="perf-kv"><span>进程工作集 RSS</span><b>{{ gib(sample?.process?.rssBytes) }}</b></div>
                    <p class="mt-1 text-[11px] text-muted-foreground leading-snug">
                      进程内存跨适配器合计；结合共享显存增量、高利用率功耗骤降与 PCIe 吞吐判定 WDDM 换页（R08）。
                    </p>
                  </CardContent>
                </Card>

                <Card class="gap-2 py-3 shadow-none">
                  <CardHeader class="px-3 pb-0">
                    <CardTitle class="text-xs font-semibold flex items-center justify-between">
                      <span>PyTorch 分配器</span>
                      <span class="font-mono font-normal text-muted-foreground">{{ alloc ? time(alloc.tsMs) : '—' }}</span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent class="px-3 flex flex-col gap-1 text-xs">
                    <div class="perf-kv"><span>活跃张量</span><b>{{ gib(alloc?.allocatedBytes) }}</b></div>
                    <div class="perf-kv"><span>预留显存</span><b>{{ gib(alloc?.reservedBytes) }}</b></div>
                    <div class="perf-kv"><span>分裂块内未用</span><b>{{ gib(alloc?.inactiveSplitBytes) }}</b></div>
                    <div class="perf-kv"><span>累计峰值</span><b>{{ gib(alloc?.peakAllocatedBytes) }}</b></div>
                    <div class="perf-kv"><span>重试 / OOM 增量</span><b>{{ alloc?.retryDelta ?? '—' }} / {{ alloc?.oomDelta ?? '—' }}</b></div>
                  </CardContent>
                </Card>

                <Card class="gap-2 py-3 shadow-none">
                  <CardHeader class="px-3 pb-0">
                    <CardTitle class="text-xs font-semibold flex items-center justify-between">
                      <span>当前游标硬件通道</span>
                      <span class="font-mono font-normal text-primary">Step {{ selectedStep }}</span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent class="px-3 flex flex-col gap-1 text-xs">
                    <div class="perf-kv"><span>PCIe 读取 (RX)</span><b>{{ fmt(card?.pcieRxMBps, ' MB/s') }}</b></div>
                    <div class="perf-kv"><span>PCIe 写入 (TX)</span><b>{{ fmt(card?.pcieTxMBps, ' MB/s') }}</b></div>
                    <div class="perf-kv"><span>GPU 功耗</span><b>{{ fmt(card?.powerDraw, ' W') }}</b></div>
                    <div class="perf-kv"><span>GPU 利用率</span><b>{{ fmt(card?.util, ' %') }}</b></div>
                    <div class="perf-kv"><span>近期稳定更新</span><b>P99 {{ sec(meta.p99) }} · 最长 {{ sec(meta.max) }}</b></div>
                  </CardContent>
                </Card>
              </div>
            </TabsContent>

            <!-- Tab 2: Step Host & GPU Interval Timing -->
            <TabsContent value="step" class="mt-0">
              <div class="grid grid-cols-1 gap-2.5 lg:grid-cols-2">
                <Card class="gap-2 py-3 shadow-none">
                  <CardHeader class="px-3 pb-0">
                    <CardTitle class="text-xs font-semibold flex items-center justify-between">
                      <span>最近完成步 {{ step?.step ?? '—' }}</span>
                      <span class="font-mono font-normal text-muted-foreground">主机墙钟 {{ sec(step?.wallMs) }}</span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent class="px-3 flex flex-col gap-1 text-xs">
                    <div v-for="(v, k) in step?.hostMs" :key="k" class="perf-kv">
                      <span>{{ phase(String(k)) }}</span>
                      <b>{{ fmt(v, ' ms') }}</b>
                    </div>
                    <p v-if="!step?.hostMs" class="text-muted-foreground">暂无步骤主机耗时记录。</p>
                    <details v-if="step?.hostBlocks?.length">
                      <summary>CPU 逐块等待 ({{ step.hostBlocks.length }})</summary>
                      <div v-for="(b, i) in step.hostBlocks" :key="i">{{ phase(b[0]) }} · Block {{ b[1] }} · {{ b[2] }} ms</div>
                    </details>
                    <p class="mt-1 text-[11px] text-muted-foreground">
                      微步 {{ step?.micro ?? '—' }} · 文本 token {{ step?.textTokens ?? '—' }} · 完成间隔 {{ sec(step?.cadenceMs) }}
                    </p>
                  </CardContent>
                </Card>

                <Card class="gap-2 py-3 shadow-none">
                  <CardHeader class="px-3 pb-0">
                    <CardTitle class="text-xs font-semibold flex items-center justify-between">
                      <span>GPU 区间 · {{ timing ? '已采集' : step?.pending ? '等待结果' : '未抽样' }}</span>
                      <span class="font-mono font-normal text-muted-foreground">等待 {{ timing?.waits ?? '—' }} 次 · H2D {{ gib(timing?.transferBytes) }}</span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent class="px-3 flex flex-col gap-1 text-xs">
                    <div v-for="(v, k) in timing?.gpuMs" :key="k" class="perf-kv">
                      <span>{{ phase(String(k)) }}</span>
                      <b>{{ fmt(v, ' ms') }}</b>
                    </div>
                    <p class="mt-1 text-[11px] text-muted-foreground">复制与计算可重叠。</p>
                    <Collapsible v-if="timing?.blocks?.length" v-model:open="blocksOpen" class="mt-1">
                      <CollapsibleTrigger as-child>
                        <Button variant="ghost" size="xs" class="px-1.5 h-6 text-primary">
                          <ChevronDown :class="cn('transition-transform', blocksOpen && 'rotate-180')" />
                          逐块明细 ({{ timing.blocks.length }})
                        </Button>
                      </CollapsibleTrigger>
                      <CollapsibleContent class="mt-1.5 grid grid-cols-2 gap-x-4 gap-y-0.5 font-mono text-[11px] text-muted-foreground">
                        <div v-for="(b, i) in timing.blocks" :key="i">{{ b[0] }} · Block {{ b[1] }} · {{ b[2] }} ms</div>
                      </CollapsibleContent>
                    </Collapsible>
                  </CardContent>
                </Card>
              </div>
            </TabsContent>

            <!-- Tab 3: Selected Phase Boundary Stats -->
            <TabsContent value="phase" class="mt-0">
              <Card v-if="phaseStats" class="gap-2 py-3 shadow-none">
                <CardHeader class="px-3 pb-0">
                  <CardTitle class="text-xs font-semibold flex items-center justify-between">
                    <span>{{ phase(stage?.phase) }} · {{ phaseStats.duration }}</span>
                    <CardDescription class="text-xs">进入前 / 阶段内最高观测 / 结束后</CardDescription>
                  </CardTitle>
                </CardHeader>
                <CardContent class="px-3 flex flex-col gap-1.5 text-xs">
                  <div class="perf-kv"><span>整卡显存</span><b>{{ phaseStats.gpu }}</b></div>
                  <div class="perf-kv"><span>进程共享</span><b>{{ phaseStats.process }}</b></div>
                  <p class="mt-1 text-[11px] text-muted-foreground">相邻边界取 4 秒内的样本，短阶段可能没有采到峰值。</p>
                </CardContent>
              </Card>
              <p v-else class="text-xs text-muted-foreground py-3">当前游标位置暂无阶段统计数据。</p>
            </TabsContent>

            <!-- Tab 4: Run Comparison -->
            <TabsContent value="compare" class="mt-0">
              <Card class="gap-2.5 py-3 shadow-none">
                <CardHeader class="px-3 pb-0">
                  <CardTitle class="text-xs font-semibold flex flex-wrap items-center justify-between gap-2">
                    <span>运行对比</span>
                    <select v-model="compareId" aria-label="对比运行" class="perf-native-select h-7 text-xs max-w-[320px]">
                      <option value="">选择另一条记录</option>
                      <option v-for="r in runs.filter(r => r.runId !== id)" :key="r.runId" :value="r.runId">{{ label(r) }}</option>
                    </select>
                  </CardTitle>
                </CardHeader>
                <CardContent class="px-3 flex flex-col gap-1.5 text-xs">
                  <template v-if="compare">
                    <div v-for="r in [meta, compare]" :key="r.runId" class="perf-kv">
                      <span>{{ r.runId.slice(0, 8) }} · 交换 {{ r.settings?.swap }} · 锁页 {{ r.settings?.pinned ? '开' : '关' }} · {{ r.settings?.backward }}</span>
                      <b>P50 {{ sec(r.p50) }} / P95 {{ sec(r.p95) }} · {{ r.n }} 步</b>
                    </div>
                    <p class="text-[11px] text-muted-foreground">最近至多 100 个稳定更新。请确认输入和运行条件一致。</p>
                    <Separator class="my-1" />
                    <div class="font-medium text-foreground">相同分辨率桶 · 最近至多 35 步 P50</div>
                    <p v-if="!matched.length" class="text-muted-foreground">暂无可比的分辨率桶</p>
                    <div v-for="m in matched" :key="m.a.bucket" class="perf-kv">
                      <span>{{ m.a.bucket }}</span>
                      <b>本次 {{ sec(m.a.p50) }}（{{ m.a.n }} 步） / 对照 {{ sec(m.b.p50) }}（{{ m.b.n }} 步）</b>
                    </div>
                  </template>
                  <p v-else class="text-muted-foreground">从右上角选择另一条历史记录，对比 P50 / P95 与相同分辨率桶耗时。</p>
                </CardContent>
              </Card>
            </TabsContent>
          </div>
        </Tabs>
      </section>
    </template>

    <!-- Floating Hover Readout Tooltip -->
    <div
      v-if="hoverTip.visible"
      class="perf-hover-tip font-mono"
      :style="{ left: hoverTip.x + 'px', top: hoverTip.y + 'px' }"
    >
      {{ hoverTip.text }}
    </div>
  </section>
</template>

<style scoped>
.performance {
  font-variant-numeric: tabular-nums;
}
.perf-native-select {
  width: auto;
  min-height: 28px;
  height: 28px;
  padding: 0 24px 0 8px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--background);
  color: var(--foreground);
  font-size: 12px;
  line-height: 1.2;
}
.perf-kpi-strip {
  display: flex;
  align-items: stretch;
  overflow-x: auto;
}
.perf-kpi-cell {
  flex: 1 1 0;
  min-width: 155px;
  padding: 6px 12px;
  border-right: 1px solid color-mix(in srgb, var(--border) 60%, transparent);
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 2px;
}
.perf-kpi-cell:last-child {
  border-right: 0;
}
.perf-alert-chip {
  flex: 0 0 auto;
  background: color-mix(in srgb, var(--destructive) 12%, transparent);
  cursor: pointer;
}
.perf-alert-chip:hover {
  background: color-mix(in srgb, var(--destructive) 20%, transparent);
}

/* Audition Minimap + Ruler */
.perf-audition-bar {
  display: grid;
  grid-template-columns: 204px minmax(0, 1fr);
}
.perf-minimap {
  position: relative;
  height: 32px;
  background: color-mix(in srgb, var(--background) 85%, var(--muted));
  border-bottom: 1px solid var(--border);
  cursor: pointer;
  user-select: none;
  overflow: hidden;
}
.perf-minimap-svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  pointer-events: none;
}
.perf-mm-mask {
  position: absolute;
  top: 0;
  bottom: 0;
  background: color-mix(in srgb, var(--background) 62%, transparent);
  pointer-events: none;
}
.perf-mm-win {
  position: absolute;
  top: 2px;
  bottom: 2px;
  min-width: 14px;
  border: 1.5px solid var(--primary);
  border-radius: 3px;
  background: color-mix(in srgb, var(--primary) 14%, transparent);
  cursor: grab;
}
.perf-mm-win:active {
  cursor: grabbing;
  background: color-mix(in srgb, var(--primary) 22%, transparent);
}
.perf-mm-handle {
  position: absolute;
  top: -1px;
  bottom: -1px;
  width: 9px;
  cursor: ew-resize;
  display: flex;
  align-items: center;
  justify-content: center;
}
.perf-mm-handle::after {
  content: "";
  width: 3px;
  height: 14px;
  border-radius: 2px;
  background: var(--primary);
}
.perf-mm-handle.left { left: -5px; }
.perf-mm-handle.right { right: -5px; }
.perf-mm-playhead {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 1.5px;
  background: var(--destructive);
  pointer-events: none;
  z-index: 4;
}

.perf-ruler {
  position: relative;
  height: 22px;
  background: color-mix(in srgb, var(--muted) 55%, var(--card));
  cursor: ew-resize;
  user-select: none;
  overflow: hidden;
}
.perf-ruler-cap {
  position: absolute;
  top: 0;
  width: 11px;
  height: 11px;
  transform: translateX(-5.5px);
  pointer-events: none;
  z-index: 5;
}

/* Multitrack Rows */
.perf-tracks-scroll {
  scrollbar-width: thin;
  background: var(--background);
}
.perf-track-row {
  display: grid;
  grid-template-columns: 204px minmax(0, 1fr);
  border-bottom: 1px solid color-mix(in srgb, var(--border) 60%, transparent);
}
.perf-track-head {
  position: relative;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px 4px 12px;
  border-right: 1px solid var(--border);
  background: var(--card);
  min-width: 0;
}
.perf-track-accent {
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 3px;
}
.perf-track-lane {
  min-width: 0;
  cursor: crosshair;
  user-select: none;
}
.perf-track-lane svg {
  display: block;
  width: 100%;
  height: 44px;
}
.perf-stage-row .perf-track-lane svg {
  height: 20px;
}

/* Transport Mini Sliders */
.perf-mini-range {
  min-height: 0 !important;
  height: 14px;
  padding: 0 !important;
  border: 0 !important;
  background: transparent !important;
  accent-color: var(--primary);
  cursor: pointer;
}
.perf-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 2px;
  margin-right: 4px;
  vertical-align: -1px;
}

/* Bottom Dock */
.perf-dock {
  flex: 0 0 218px;
  min-height: 185px;
  max-height: 38%;
}
.perf-kv {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
}
.perf-kv > span {
  color: var(--muted-foreground);
}
.perf-kv > b {
  font-family: "Cascadia Mono", Consolas, "JetBrains Mono", ui-monospace, monospace;
  font-weight: 500;
  text-align: right;
}

.perf-hover-tip {
  position: fixed;
  z-index: 60;
  pointer-events: none;
  padding: 4px 8px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--foreground);
  font-size: 11px;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
  white-space: nowrap;
}

@media (max-width: 900px) {
  .perf-audition-bar,
  .perf-track-row {
    grid-template-columns: 152px minmax(0, 1fr);
  }
  .perf-dock {
    flex: 0 0 auto;
    max-height: none;
  }
}
</style>
