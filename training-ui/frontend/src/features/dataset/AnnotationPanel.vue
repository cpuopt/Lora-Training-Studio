<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { api } from '@/services/api'
import { useEditorStore } from '@/stores/editor'
import ToggleSwitch from '@/components/ui/ToggleSwitch.vue'
import SegmentedControl from '@/components/ui/SegmentedControl.vue'
import NumberStepper from '@/components/ui/NumberStepper.vue'
import CaptionerConfig from './CaptionerConfig.vue'
import DatasetAssetManager from './DatasetAssetManager.vue'
import { configAutosave } from './config-autosave'
import { createEtaTracker, formatFinish, formatRemaining } from './annotation-eta'

const store = useEditorStore()
// App keys the cached editor panels by project. In-flight saves keep this scope.
const project = store.name!
const disabled = computed(() => store.loading || store.saving || (booru.value && store.running))
const directory = ref('')
const datasetPath = computed(() => directory.value.trim())
const directoryStats = ref<{ images: number; tagged: number; described: number; unreadable: number } | null>(null)
const inspecting = ref(false), inspectionError = ref(''), scanRevision = ref(0)
const previewDirectory = ref(''), previewOpen = ref(false)
const booru = ref(true), nl = ref(false), recursive = ref(false), general = ref(.35), character = ref(.85), maxTags = ref(50)
const replaceUnderscores = ref(false)
const job = ref<any>(null), items = ref<any[]>([]), error = ref(''), pending = ref(true)
const loaded = ref(false), restoringJob = ref(true), saveMessage = ref('')
const modelStatus = ref<any>(null), captionerConfig = ref<InstanceType<typeof CaptionerConfig> | null>(null)
const runtimeProfile = ref('cpu'), useGpu = ref(false), gpuId = ref(0), vlmConcurrency = ref(1)
const booruOpen = ref(false), vlmOpen = ref(true), telOpen = ref(true), logsOpen = ref(false)
const logFilter = ref('all')

const currentEnvironment = computed(() => modelStatus.value?.environments?.find((e: any) => e.profile === runtimeProfile.value) || { installed: modelStatus.value?.installed })
const environmentOptions = computed(() => {
  const envs = modelStatus.value?.environments || [{ profile: 'cpu', label: 'CPU', installed: modelStatus.value?.installed }]
  return envs.map((e: any) => ({
    value: e.profile,
    label: `${e.label}${e.installed ? '' : '（未安装）'}`,
    disabled: !e.installed,
  }))
})
function changeRuntime() { useGpu.value = runtimeProfile.value !== 'cpu' }
const running = computed(() => job.value?.status === 'running')
let timer: ReturnType<typeof setTimeout> | undefined, disposed = false
const etaTracker = createEtaTracker()
const etaVersion = ref(0)

const storageKey = `anima-annotation-project:${project}`
const query = `?${new URLSearchParams({ project })}`
const settingsUrl = `/api/annotations/settings${query}`
function taggingOptions() { return { booru: booru.value, nl: nl.value, recursive: recursive.value, replace_underscores: replaceUnderscores.value, general_threshold: general.value, character_threshold: character.value, max_tags: maxTags.value, runtime_profile: runtimeProfile.value, use_gpu: useGpu.value, gpu_id: gpuId.value, vlm_concurrency: vlmConcurrency.value } }
function settingsPayload() { return { directory: directory.value.trim(), tagging: taggingOptions() } }
function reportSaveFailure(e: unknown) {
  if (!disposed) saveMessage.value = `配置尚未保存：${e instanceof Error ? e.message : String(e)}`
}
const autosave = configAutosave(async () => {
  if (!disposed) saveMessage.value = '正在保存配置…'
  await api(settingsUrl, { method: 'PUT', body: settingsPayload() })
  if (!disposed) saveMessage.value = '配置已自动保存'
}, reportSaveFailure)
watch(settingsPayload, () => { if (loaded.value) { saveMessage.value = '配置待保存…'; autosave.changed() } }, { flush: 'sync' })

watch([datasetPath, recursive, loaded, scanRevision], ([path, includeSubdirectories, ready], _previous, onCleanup) => {
  if (previewDirectory.value !== path) previewDirectory.value = ''
  inspectionError.value = ''
  directoryStats.value = null
  inspecting.value = !!path && ready
  if (!inspecting.value) return

  const controller = new AbortController()
  const timer = setTimeout(async () => {
    try {
      const stats = await api('/api/annotations/inspect', { method: 'POST', body: { directory: path, recursive: includeSubdirectories }, signal: controller.signal })
      if (controller.signal.aborted) return
      directoryStats.value = stats
      previewDirectory.value = path
    } catch (e: any) {
      if (!controller.signal.aborted) inspectionError.value = e.message
    } finally {
      if (!controller.signal.aborted) inspecting.value = false
    }
  }, 300)
  onCleanup(() => { clearTimeout(timer); controller.abort() })
})

watch([() => job.value?.id, () => job.value?.status], ([, status]) => {
  if (status && status !== 'running' && loaded.value) scanRevision.value++
})

function sampleJobEta(j: any) {
  if (!j?.phase) return
  const count = j.phase === 'tagging' ? (j.tagged || 0) : j.phase === 'vlm' ? (j.vlm_processed || 0) : 0
  etaTracker.sample(j.phase, count, Date.now())
  etaVersion.value++
}

async function poll() {
  if (!job.value?.id || disposed) return
  try {
    let offset = items.value.length
    let result = await api(`/api/annotations/jobs/${job.value.id}?offset=${offset}`)
    while (!disposed) {
      items.value.push(...result.items)
      job.value = { ...result, items: undefined }
      sampleJobEta(job.value)
      offset = result.next
      if (offset >= result.count) break
      result = await api(`/api/annotations/jobs/${job.value.id}?offset=${offset}`)
    }
    if (running.value && !disposed) timer = setTimeout(poll, 1000)
  } catch (e: any) { error.value = e.message; if (!disposed) timer = setTimeout(poll, 3000) }
}
async function start() {
  pending.value = true; error.value = ''
  try {
    if (!loaded.value) throw Error('请先读取项目打标配置')
    const targetDirectory = directory.value.trim()
    if (!targetDirectory) throw Error('请输入数据集路径')
    const captioner = captionerConfig.value
    await autosave.flush().catch(e => { reportSaveFailure(e); throw e })
    if (nl.value) {
      if (!captioner) throw Error('Captioner 配置尚未读取')
      const missing = captioner.summary?.missingPlaceholders || []
      if (missing.length) {
        vlmOpen.value = true
        throw Error(`请先填写提示词占位符：${missing.map((name: string) => `{${name}}`).join('、')}`)
      }
      await captioner.save()
    }
    const result = await api('/api/annotations/jobs', { method: 'POST', body: { directory: targetDirectory, project, ...taggingOptions() } })
    clearTimeout(timer); items.value = []; etaTracker.reset(); job.value = result; localStorage.setItem(storageKey, result.id)
    sampleJobEta(job.value)
    await poll()
  } catch (e: any) { error.value = e.message } finally { pending.value = false }
}
async function cancel() { try { await api(`/api/annotations/jobs/${job.value.id}/cancel`, { method: 'POST' }) } catch (e: any) { error.value = e.message } }
async function loadPreferences() {
  pending.value = true; loaded.value = false; error.value = ''
  try {
    const [status, config] = await Promise.all([api('/api/annotations/models'), api(settingsUrl)])
    if (disposed) return
    modelStatus.value = status
    directory.value = config.directory || ''
    const options = config.tagging || {}
    booru.value = options.booru ?? true; nl.value = options.nl ?? false; recursive.value = options.recursive ?? false
    general.value = options.general_threshold ?? .35; character.value = options.character_threshold ?? .85; maxTags.value = options.max_tags ?? 50
    replaceUnderscores.value = options.replace_underscores ?? false
    vlmConcurrency.value = options.vlm_concurrency ?? 1
    runtimeProfile.value = options.runtime_profile || status.profile || 'cpu'; useGpu.value = options.use_gpu ?? runtimeProfile.value !== 'cpu'; gpuId.value = options.gpu_id ?? 0
    loaded.value = true
  } catch (e: any) { error.value = e.message }
  finally { pending.value = false }
}
onMounted(async () => {
  try {
    const saved = localStorage.getItem(storageKey)
    if (saved) {
      const previous = await api(`/api/annotations/jobs/${saved}`)
      if (disposed) return
      job.value = previous; sampleJobEta(job.value); void poll()
    }
  } catch { localStorage.removeItem(storageKey) }
  finally { restoringJob.value = false }
})
onMounted(loadPreferences)
function pageHide() {
  if (loaded.value && autosave.dirty()) void fetch(settingsUrl, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settingsPayload()), keepalive: true }).catch(() => {})
}
function saveAllSettings(event: Event) {
  const detail = (event as CustomEvent<{ promises?: Promise<unknown>[] }>).detail
  const task = (async () => {
    if (loaded.value) {
      autosave.changed()
      await autosave.flush().catch(e => { reportSaveFailure(e); throw e })
    }
    if (captionerConfig.value) await captionerConfig.value.save()
  })()
  if (detail && Array.isArray(detail.promises)) detail.promises.push(task)
  else void task.catch(e => { error.value = e instanceof Error ? e.message : String(e) })
}
onMounted(() => { window.addEventListener('pagehide', pageHide); window.addEventListener('anima-save-annotations', saveAllSettings) })
onBeforeUnmount(() => { disposed = true; clearTimeout(timer); window.removeEventListener('pagehide', pageHide); window.removeEventListener('anima-save-annotations', saveAllSettings); autosave.clearTimer(); void autosave.flush().catch(() => {}) })

/* Telemetry & KPI computations */
const jobBooru = computed(() => job.value?.options?.booru ?? booru.value)
const jobNl = computed(() => job.value?.options?.nl ?? nl.value)
const jobConcurrency = computed(() => job.value?.options?.vlm_concurrency || vlmConcurrency.value || 1)
const tagTotal = computed(() => job.value?.total || 0)
const tagDone = computed(() => job.value?.tagged || 0)
const vlmTotal = computed(() => job.value?.vlm_total || job.value?.total || 0)
const vlmDone = computed(() => job.value?.vlm_processed || 0)
const totalUnits = computed(() => (jobBooru.value ? tagTotal.value : 0) + (jobNl.value ? vlmTotal.value : 0))
const doneUnits = computed(() => (jobBooru.value ? tagDone.value : 0) + (jobNl.value ? vlmDone.value : 0))
const totalPercent = computed(() => totalUnits.value > 0 ? Math.round((doneUnits.value / totalUnits.value) * 100) : 0)
const tagPercent = computed(() => tagTotal.value > 0 ? Math.round((tagDone.value / tagTotal.value) * 100) : 0)
const vlmPercent = computed(() => vlmTotal.value > 0 ? Math.round((vlmDone.value / vlmTotal.value) * 100) : 0)

const phaseInfo = computed(() => {
  const j = job.value
  if (!j) return { label: '', cls: '' }
  const both = jobBooru.value && jobNl.value
  if (j.status === 'completed') return { label: `打标已完成 · ${j.processed}/${j.total}`, cls: 'done' }
  if (j.status === 'cancelled') return { label: '打标已停止', cls: 'error' }
  if (j.status === 'failed' || j.status === 'warning') return { label: '打标存在异常', cls: 'error' }
  if (j.phase === 'tagging') return { label: `阶段 1/${both ? 2 : 1} · Tagger 推理中`, cls: '' }
  if (j.phase === 'unloading') return { label: '过渡中 · 卸载 Tagger 模型', cls: 'unloading' }
  if (j.phase === 'vlm') return { label: `阶段 ${both ? '2/2' : '1/1'} · VLM 并发队列中`, cls: '' }
  return { label: '准备任务…', cls: '' }
})

const etaInfo = computed(() => {
  void etaVersion.value
  const j = job.value
  if (!j) return { rem: '待估算…', rate: '', finish: '--:--', header: '' }
  if (!running.value) {
    const label = j.status === 'completed' ? '全部完成' : j.status
    return { rem: label, rate: `失败 ${j.failed || 0} 张`, finish: '--:--', header: label }
  }
  if (j.phase === 'unloading') {
    return { rem: '待估算…', rate: '正在释放显存', finish: '--:--', header: '正在释放显存…' }
  }
  if (j.phase === 'tagging') {
    const rate = etaTracker.rate('tagging')
    const remSec = rate > 0 ? Math.max(0, tagTotal.value - tagDone.value) / rate : 0
    const remText = formatRemaining(remSec)
    if (jobNl.value) {
      return {
        rem: rate > 0 ? `Tag ${remText}` : '待估算…',
        rate: 'VLM 待开始后估算',
        finish: '--:--',
        header: rate > 0 ? `Tag 剩余 ${remText} · VLM 待估算` : '待估算…',
      }
    }
    const fin = formatFinish(remSec)
    return {
      rem: remText,
      rate: rate > 0 ? `EWMA ${rate.toFixed(1)} 张/秒` : '采样中…',
      finish: fin,
      header: rate > 0 ? `预计剩余 ${remText} · ${fin} 完成` : '待估算…',
    }
  }
  if (j.phase === 'vlm') {
    const rate = etaTracker.rate('vlm')
    const remSec = rate > 0 ? Math.max(0, vlmTotal.value - vlmDone.value) / rate : 0
    const remText = formatRemaining(remSec)
    const fin = formatFinish(remSec)
    return {
      rem: remText,
      rate: rate > 0 ? `EWMA ${rate.toFixed(1)} 张/秒` : '采样中…',
      finish: fin,
      header: rate > 0 ? `预计剩余 ${remText} · ${fin} 完成` : '待估算…',
    }
  }
  return { rem: '待估算…', rate: '准备中…', finish: '--:--', header: '准备中…' }
})

const slotCount = computed(() => Math.min(jobConcurrency.value, 16))
const activeSlots = computed(() => running.value && job.value?.phase === 'vlm' ? (job.value?.vlm_active || 0) : 0)

const failedItemsCount = computed(() => items.value.filter(i => i.error).length)
const okItemsCount = computed(() => items.value.length - failedItemsCount.value)
const logFilterOptions = computed(() => [
  { value: 'all', label: `全部 (${items.value.length})` },
  { value: 'ok', label: `已更新 (${okItemsCount.value})` },
  { value: 'err', label: `失败 (${failedItemsCount.value})` },
])
const filteredItems = computed(() => {
  if (logFilter.value === 'ok') return items.value.filter(i => !i.error)
  if (logFilter.value === 'err') return items.value.filter(i => i.error)
  return items.value
})
const missingPlaceholderList = computed<string[]>(() => captionerConfig.value?.summary?.missingPlaceholders || [])
const missingPlaceholderText = computed(() => missingPlaceholderList.value.map(n => `{${n}}`).join('、'))
</script>

<template>
  <section class="ad-panel" aria-label="数据集打标">
    <header class="ad-header">
      <div class="ad-title-row">
        <h2 class="ad-title">数据集打标</h2>
        <span v-if="saveMessage" class="ad-save-pill" role="status">{{ saveMessage }}</span>
      </div>
      <div class="ad-directory-row">
        <label class="ad-field">
          <span class="ad-label">数据集路径</span>
          <input v-model="directory" class="input w-full" type="text" placeholder="输入服务器上的数据集绝对路径" :disabled="running || pending || !loaded" />
        </label>
        <div class="ad-recursive">
          <ToggleSwitch v-model="recursive" aria-label="包含子目录" :disabled="running || pending || !loaded" />
          <span class="ad-label">包含子目录</span>
        </div>
      </div>
      <div v-if="datasetPath && loaded" class="ad-directory-status">
        <div v-if="directoryStats" class="ad-directory-stats" role="status">
          <span>图片 <strong>{{ directoryStats.images }}</strong></span>
          <span>已有 Tags <strong>{{ directoryStats.tagged }}</strong></span>
          <span>已有 VLM 自然语言 <strong>{{ directoryStats.described }}</strong></span>
          <span v-if="directoryStats.unreadable" class="muted">无法读取的 TXT {{ directoryStats.unreadable }}</span>
        </div>
        <p v-else-if="inspecting" class="muted m-0" role="status">正在检测图片和 TXT…</p>
        <p v-else-if="inspectionError" class="ad-alert-err" role="alert">目录检测失败：{{ inspectionError }}</p>
        <div class="ad-directory-actions">
          <button type="button" class="button" :disabled="inspecting" @click="scanRevision++">刷新统计</button>
          <button v-if="previewDirectory" type="button" class="button" :aria-expanded="previewOpen" @click="previewOpen = !previewOpen">{{ previewOpen ? '收起文件列表' : '查看文件' }}</button>
        </div>
      </div>
      <DatasetAssetManager v-if="previewOpen && previewDirectory" :key="previewDirectory" :directory="previewDirectory" mode="browse" embedded :include-subdirectories="recursive" :refresh-token="scanRevision" />
    </header>

    <div class="ad-body">
      <p v-if="error" role="alert" class="ad-alert-err">{{ error }}</p>

      <!-- Channel 1: Booru Tagger Card -->
      <section class="ad-card" :class="{ collapsed: !booruOpen }">
        <div class="ad-card-head">
          <ToggleSwitch v-model="booru" aria-label="启用 Booru 标签" :disabled="running || pending" />
          <button type="button" class="ad-card-toggle" :aria-expanded="booruOpen ? 'true' : 'false'" @click="booruOpen = !booruOpen">
            <div class="min-w-0">
              <div class="ad-card-name">通道 1 · Booru Tagger (eva02-large-tagger-v3)</div>
              <div class="ad-chips">
                <span class="ad-chip" :class="{ ok: currentEnvironment.installed && modelStatus?.downloaded }">
                  {{ currentEnvironment.installed && modelStatus?.downloaded ? '所选环境和模型已就绪' : '请在设置 → 图像标注安装所选环境并下载模型' }}
                </span>
                <span class="ad-chip">{{ useGpu ? `GPU ${gpuId}` : 'CPU' }}</span>
                <span class="ad-chip">阈值 {{ general }} / {{ character }}</span>
                <span class="ad-chip">{{ maxTags === 0 ? '标签不限' : `最多 ${maxTags}` }}</span>
              </div>
            </div>
            <span class="ad-chev">▾</span>
          </button>
        </div>
        <div class="ad-card-body" :class="{ dimmed: !booru }">
          <div class="ad-field-row">
            <span class="ad-label">推理环境</span>
            <SegmentedControl v-model="runtimeProfile" :options="environmentOptions" aria-label="Booru 推理环境" :disabled="running || pending" @update:model-value="changeRuntime" />
          </div>

          <div class="ad-row-2">
            <div class="ad-field-row">
              <span class="ad-label">使用 GPU 推理</span>
              <ToggleSwitch v-model="useGpu" aria-label="使用 GPU 推理" :disabled="runtimeProfile === 'cpu' || running || pending" />
            </div>
            <div v-if="useGpu" class="ad-field-row">
              <span class="ad-label">GPU 编号</span>
              <NumberStepper v-model="gpuId" :min="0" :max="63" aria-label="Booru GPU 编号" :disabled="running || pending" />
            </div>
          </div>

          <p class="ad-hint">GPU 环境也可关闭 GPU 使用 CPU。GPU 不可用或显存不足时会回退，实际设备与原因显示在进度下方。</p>

          <div class="ad-row-2">
            <div class="ad-field">
              <span class="ad-label">普通标签阈值</span>
              <div class="ad-slider-row">
                <input v-model.number="general" type="range" min="0" max="1" step="0.01" aria-label="普通标签阈值滑块" :disabled="running || pending" />
                <input v-model.number="general" type="number" min="0" max="1" step="0.01" aria-label="普通标签阈值" class="input ad-num-mini" :disabled="running || pending" />
              </div>
            </div>
            <div class="ad-field">
              <span class="ad-label">角色标签阈值</span>
              <div class="ad-slider-row">
                <input v-model.number="character" type="range" min="0" max="1" step="0.01" aria-label="角色标签阈值滑块" :disabled="running || pending" />
                <input v-model.number="character" type="number" min="0" max="1" step="0.01" aria-label="角色标签阈值" class="input ad-num-mini" :disabled="running || pending" />
              </div>
            </div>
          </div>

          <div class="ad-field-row">
            <div>
              <span class="ad-label">最多标签（0 不限）</span>
            </div>
            <NumberStepper v-model="maxTags" :min="0" :max="2000" :step="10" aria-label="最多标签" :disabled="running || pending" />
          </div>
          <div class="ad-field-row">
            <div>
              <span class="ad-label">标签下划线转空格</span>
              <p class="ad-hint">将输出标签中的 _ 替换为空格，例如 blue_eyes → blue eyes。</p>
            </div>
            <ToggleSwitch v-model="replaceUnderscores" aria-label="标签下划线转空格" :disabled="running || pending" />
          </div>
        </div>
      </section>

      <!-- Channel 2: VLM Accordion Card -->
      <section class="ad-card" :class="{ collapsed: !vlmOpen }">
        <div class="ad-card-head">
          <ToggleSwitch v-model="nl" aria-label="启用自然语言 Captioner" :disabled="running || pending" />
          <button type="button" class="ad-card-toggle" :aria-expanded="vlmOpen ? 'true' : 'false'" @click="vlmOpen = !vlmOpen">
            <div class="min-w-0">
              <div class="ad-card-name">通道 2 · 自然语言 · API / 本地 LLM</div>
              <div class="ad-chips">
                <span class="ad-chip">{{ captionerConfig?.summary?.model || '未选模型' }}</span>
                <span class="ad-chip">并发 {{ vlmConcurrency }}</span>
                <span class="ad-chip" :class="{ ok: captionerConfig?.summary?.includeTags }">{{ captionerConfig?.summary?.includeTags ? '喂入标签' : '不喂标签' }}</span>
                <span v-if="nl && captionerConfig?.summary?.missingPlaceholders?.length" class="ad-chip warn">待填占位符 {{ captionerConfig.summary.missingPlaceholders.length }} 项</span>
              </div>
            </div>
            <span class="ad-chev">▾</span>
          </button>
        </div>
        <div class="ad-card-body" :class="{ dimmed: !nl }">
          <div class="ad-field-row">
            <div class="flex-1 min-w-0">
              <span class="ad-label">VLM 队列并发数</span>
              <p class="ad-hint">默认 1，范围 1–64。并发任务完成后立即补入下一张，直到队列处理完毕。</p>
            </div>
            <NumberStepper v-model="vlmConcurrency" :min="1" :max="64" aria-label="VLM 队列并发数" :disabled="running || pending" />
          </div>
          <div class="ad-divider" />
          <CaptionerConfig ref="captionerConfig" :project="project" :disabled="running || pending || disabled" />
        </div>
      </section>

      <div class="ad-body-notes">
        <p class="ad-hint">每个通道完成后立即更新图片同名 TXT，已有文件直接覆盖，不生成备份。第 1 行为标签，第 2 行为 VLM 描述；仅运行一个通道时保留另一行。切换标签页后任务继续，停止不会撤销已完成的更新。</p>
        <p v-if="booru && nl" class="ad-hint">先完成全部图片的 Tagger 打标并卸载模型，再按队列并发数执行 VLM。</p>
      </div>
    </div>

    <footer class="ad-footer">
      <p v-if="nl && missingPlaceholderList.length" class="ad-alert-err m-0" role="status">
        尚有未填写的提示词占位符：{{ missingPlaceholderText }}
      </p>
      <div class="ad-footer-actions">
        <button v-if="!loaded && !pending" type="button" class="btn" @click="loadPreferences">重新读取配置</button>
        <button v-if="running" type="button" class="btn ad-btn-danger" @click="cancel">停止打标</button>
        <button type="button" class="btn ad-btn-primary" :disabled="disabled || running || pending || restoringJob || !loaded || !directory.trim() || (!booru && !nl)" @click="start">{{ pending ? '处理中…' : '开始打标' }}</button>
      </div>
    </footer>

    <div v-if="job" class="ad-dock">
      <!-- Telemetry Panel -->
      <section class="ad-dock-sec" :class="{ collapsed: !telOpen }" aria-label="打标进度监控">
        <button type="button" class="ad-dock-head" :aria-expanded="telOpen ? 'true' : 'false'" @click="telOpen = !telOpen">
          <div class="ad-dock-head-left">
            <span class="ad-phase-badge" :class="phaseInfo.cls"><span class="ad-pulse-dot" /><span>{{ phaseInfo.label }}</span></span>
          </div>
          <div class="ad-dock-head-right">
            <span>{{ etaInfo.header }}</span>
            <span class="ad-dock-chev">▾</span>
          </div>
        </button>

        <!-- Collapsed Mini Segmented Bar -->
        <div class="ad-tel-mini">
          <div class="ad-seg-track">
            <div v-if="jobBooru" class="ad-seg-part"><div class="ad-seg-fill tag" :style="{ width: `${tagPercent}%` }" /></div>
            <div v-if="jobBooru && jobNl" class="ad-seg-unload-node" :class="{ active: job.phase === 'unloading', done: vlmDone > 0 || job.status === 'completed' }" />
            <div v-if="jobNl" class="ad-seg-part"><div class="ad-seg-fill vlm" :style="{ width: `${vlmPercent}%` }" /></div>
          </div>
          <div class="ad-mini-meta">
            <span>
              <template v-if="jobBooru">Tag <b>{{ tagDone }}/{{ tagTotal }}</b></template>
              <template v-if="jobBooru && jobNl"> · </template>
              <template v-if="jobNl">VLM <b>{{ vlmDone }}/{{ vlmTotal }}</b></template>
              · 失败 <b>{{ job.failed || 0 }}</b>
            </span>
            <span>{{ etaInfo.header }}</span>
          </div>
        </div>

        <!-- Expanded Telemetry Body -->
        <div class="ad-dock-body">
          <div class="ad-kpi-grid">
            <div class="ad-kpi-card">
              <div class="ad-kpi-label">总进度</div>
              <div class="ad-kpi-val">{{ doneUnits }} / {{ totalUnits }}</div>
              <div class="ad-kpi-sub">总完成度 {{ totalPercent }}%</div>
            </div>
            <div class="ad-kpi-card">
              <div class="ad-kpi-label">预计剩余时间</div>
              <div class="ad-kpi-val">{{ etaInfo.rem }}</div>
              <div class="ad-kpi-sub">{{ etaInfo.rate }}</div>
            </div>
            <div class="ad-kpi-card">
              <div class="ad-kpi-label">预计完成时刻</div>
              <div class="ad-kpi-val">{{ etaInfo.finish }}</div>
              <div class="ad-kpi-sub">{{ job.tagger_runtime?.provider || (useGpu ? `GPU ${gpuId}` : 'CPU') }}</div>
            </div>
          </div>

          <div v-if="jobBooru" class="ad-track">
            <div class="ad-track-top">
              <span class="ad-track-name">① Tagger 阶段</span>
              <span>{{ tagDone }} / {{ tagTotal }} ({{ tagPercent }}%)</span>
            </div>
            <div class="ad-bar-bg"><div class="ad-bar-fill tag" :style="{ width: `${tagPercent}%` }" /></div>
          </div>

          <div v-if="running && job.phase === 'unloading'" role="status" class="ad-unload-bridge">正在卸载 Tagger 模型，等待进程退出…</div>

          <div v-if="jobNl" class="ad-track">
            <div class="ad-track-top">
              <span class="ad-track-name">② VLM 阶段 <span class="ad-chip">并发 {{ jobConcurrency }}</span></span>
              <span>{{ vlmDone }} / {{ vlmTotal }} ({{ vlmPercent }}%)</span>
            </div>
            <div class="ad-bar-bg"><div class="ad-bar-fill vlm" :style="{ width: `${vlmPercent}%` }" /></div>
            <div class="ad-slots">
              <span>VLM 并发槽位 ({{ activeSlots }}/{{ jobConcurrency }} 活跃)：</span>
              <div class="ad-slot-pills">
                <span v-for="idx in slotCount" :key="idx" class="ad-slot-pill" :class="{ busy: idx <= activeSlots }" />
                <span v-if="jobConcurrency > 16" class="text-xs">+{{ jobConcurrency - 16 }}</span>
              </div>
            </div>
          </div>

          <p v-if="job.error" class="ad-runtime-warn">{{ job.error }}</p>
          <p v-if="job.tagger_runtime?.warning" role="status" class="ad-runtime-warn">{{ job.tagger_runtime.warning }}</p>

          <div role="status" class="ad-tel-foot">
            <span v-if="job.root" class="break-all">{{ job.root }}</span>
            <span>{{ job.status }} · {{ job.processed }} / {{ job.total }} · 已写入 {{ job.written || 0 }} · 完成 {{ job.succeeded || 0 }} · 失败 {{ job.failed }} {{ job.current }}</span>
            <span v-if="job.tagger_runtime">实际推理：{{ job.tagger_runtime.provider }}<span v-if="job.tagger_runtime.provider !== 'CPUExecutionProvider'"> · GPU {{ job.tagger_runtime.gpu_id ?? gpuId }}</span></span>
          </div>
        </div>
      </section>

      <!-- Collapsible Logs Panel -->
      <section v-if="items.length" class="ad-dock-sec" :class="{ collapsed: !logsOpen }" aria-label="处理记录">
        <button type="button" class="ad-dock-head" :aria-expanded="logsOpen ? 'true' : 'false'" @click="logsOpen = !logsOpen">
          <div class="ad-dock-head-left">
            <strong style="font-size:13px;">处理记录 ({{ items.length }})</strong>
          </div>
          <div class="ad-dock-head-right">
            <span>{{ logsOpen ? '收起' : '点击展开明细' }}</span>
            <span class="ad-dock-chev">▾</span>
          </div>
        </button>
        <div class="ad-dock-body">
          <div @click.stop>
            <SegmentedControl v-model="logFilter" :options="logFilterOptions" aria-label="记录筛选" />
          </div>
          <div class="ad-log-rows">
            <article v-for="item in filteredItems" :key="item.path" class="ad-log-row">
              <p class="break-all m-0">{{ item.path }} · {{ item.written ? (item.error || item.cancelled ? '部分完成，TXT 已更新' : '已更新 TXT') : '未更新 TXT' }}</p>
              <p v-if="item.error" class="text-destructive m-0 text-xs">{{ item.error }}</p>
              <p v-if="item.cancelled" class="m-0 text-xs text-muted-foreground">已停止，完成的通道已保留。</p>
            </article>
          </div>
        </div>
      </section>
    </div>

  </section>
</template>

<style scoped>
.ad-panel { width: 100%; max-width: 72rem; margin-inline: auto; }
.ad-header { padding: 14px 20px; border: 1px solid var(--border); border-radius: 8px; background: var(--card); display: grid; gap: 12px; }
.ad-directory-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: end; gap: 12px; }
.ad-recursive { display: flex; align-items: center; gap: 6px; white-space: nowrap; min-height: 36px; }
.ad-directory-status, .ad-directory-stats, .ad-directory-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; }
.ad-directory-status { justify-content: space-between; }
.ad-directory-stats { font-size: 13px; }
.ad-directory-stats strong { font-variant-numeric: tabular-nums; }
.ad-title-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.ad-title { font-size: 16px; font-weight: 650; margin: 0; }
.ad-save-pill { font-size: 12px; font-weight: 500; color: var(--muted-foreground); display: inline-flex; align-items: center; gap: 5px; padding: 1px 8px; border-radius: 99px; background: var(--muted); }

.ad-body { padding: 12px 0; display: flex; flex-direction: column; gap: 12px; }
.ad-alert-err { padding: 10px 12px; border-radius: 6px; border: 1px solid color-mix(in srgb, var(--destructive) 45%, transparent); background: color-mix(in srgb, var(--destructive) 12%, transparent); color: var(--destructive); font-size: 13px; white-space: pre-wrap; margin: 0; }

.ad-card { border: 1px solid var(--border); border-radius: 8px; background: var(--card); overflow: hidden; flex-shrink: 0; }
.ad-card-head { padding: 11px 14px; display: flex; align-items: center; gap: 10px; background: color-mix(in srgb, var(--muted) 45%, var(--card)); }
.ad-card-toggle { flex: 1; min-width: 0; display: flex; align-items: center; justify-content: space-between; gap: 10px; text-align: left; background: none; border: 0; color: inherit; cursor: pointer; padding: 0; }
.ad-card-name { font-size: 14px; font-weight: 650; }
.ad-chips { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 4px; }
.ad-chip { font-size: 12px; padding: 1px 7px; border-radius: 4px; background: var(--secondary); color: var(--muted-foreground); }
.ad-chip.ok { color: #5ace9d; background: color-mix(in srgb, #5ace9d 14%, transparent); }
.ad-chip.warn { color: var(--destructive); background: color-mix(in srgb, var(--destructive) 14%, transparent); font-weight: 600; }
.ad-chev { font-size: 12px; color: var(--muted-foreground); transition: transform 0.15s; flex-shrink: 0; }
.ad-card.collapsed .ad-chev { transform: rotate(-90deg); }
.ad-card-body { padding: 14px; border-top: 1px solid var(--border); display: flex; flex-direction: column; gap: 12px; }
.ad-card.collapsed .ad-card-body { display: none; }
.ad-card-body.dimmed { opacity: 0.45; pointer-events: none; }

.ad-row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.ad-field { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.ad-field-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; min-height: 32px; }
.ad-label { font-size: 13px; font-weight: 500; }
.ad-hint { font-size: 12px; color: var(--muted-foreground); margin: 0; line-height: 1.45; }
.ad-divider { height: 1px; background: var(--border); }
.ad-body-notes { display: flex; flex-direction: column; gap: 4px; }

.ad-slider-row { display: flex; align-items: center; gap: 8px; }
.ad-slider-row input[type='range'] { flex: 1; accent-color: var(--primary); cursor: pointer; }
.ad-num-mini { width: 68px; height: 30px; text-align: center; padding: 2px 4px; font-variant-numeric: tabular-nums; }

/* Bottom Dock */
.ad-dock { flex-shrink: 0; border-top: 1px solid var(--border); background: var(--card); max-height: 60vh; overflow-y: auto; scrollbar-width: thin; }
.ad-dock-sec { padding: 10px 20px; display: flex; flex-direction: column; gap: 10px; }
.ad-dock-sec + .ad-dock-sec { border-top: 1px solid var(--border); }
.ad-dock-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; width: 100%; text-align: left; padding: 2px 0; background: none; border: 0; color: inherit; cursor: pointer; }
.ad-dock-head-left { display: flex; align-items: center; gap: 8px; min-width: 0; flex-wrap: wrap; }
.ad-dock-head-right { display: flex; align-items: center; gap: 8px; flex-shrink: 0; font-size: 12px; color: var(--muted-foreground); font-variant-numeric: tabular-nums; }
.ad-dock-chev { font-size: 12px; color: var(--muted-foreground); transition: transform 0.15s; }
.ad-dock-sec.collapsed .ad-dock-chev { transform: rotate(-90deg); }
.ad-dock-body { display: flex; flex-direction: column; gap: 10px; }
.ad-dock-sec.collapsed .ad-dock-body { display: none; }

.ad-tel-mini { display: none; flex-direction: column; gap: 6px; }
.ad-dock-sec.collapsed .ad-tel-mini { display: flex; }
.ad-seg-track { display: flex; align-items: center; gap: 4px; height: 8px; width: 100%; }
.ad-seg-part { position: relative; height: 100%; background: var(--secondary); border-radius: 99px; overflow: hidden; flex: 1; }
.ad-seg-fill { height: 100%; border-radius: 99px; transition: width 0.25s ease; }
.ad-seg-fill.tag { background: var(--primary); }
.ad-seg-fill.vlm { background: #5ace9d; }
.ad-seg-unload-node { width: 9px; height: 9px; border-radius: 50%; background: var(--secondary); border: 2px solid var(--border); flex-shrink: 0; }
.ad-seg-unload-node.active { background: #e3b76a; border-color: #e3b76a; }
.ad-seg-unload-node.done { background: #5ace9d; border-color: #5ace9d; }
.ad-mini-meta { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; color: var(--muted-foreground); font-variant-numeric: tabular-nums; }
.ad-mini-meta b { color: var(--foreground); font-weight: 600; }

.ad-phase-badge { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; font-size: 12px; padding: 2px 8px; border-radius: 5px; background: var(--accent); color: var(--primary); }
.ad-phase-badge.unloading { background: color-mix(in srgb, #e3b76a 18%, transparent); color: #e3b76a; }
.ad-phase-badge.done { background: color-mix(in srgb, #5ace9d 18%, transparent); color: #5ace9d; }
.ad-phase-badge.error { background: color-mix(in srgb, var(--destructive) 18%, transparent); color: var(--destructive); }
.ad-pulse-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }

.ad-kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.ad-kpi-card { padding: 9px 11px; border-radius: 6px; border: 1px solid var(--border); background: var(--muted); }
.ad-kpi-label { font-size: 12px; color: var(--muted-foreground); }
.ad-kpi-val { font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }
.ad-kpi-sub { font-size: 12px; color: var(--muted-foreground); margin-top: 2px; font-variant-numeric: tabular-nums; }

.ad-track { display: flex; flex-direction: column; gap: 5px; }
.ad-track-top { display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-variant-numeric: tabular-nums; gap: 8px; }
.ad-track-name { font-weight: 600; display: flex; align-items: center; gap: 6px; }
.ad-bar-bg { height: 8px; border-radius: 99px; background: var(--secondary); overflow: hidden; }
.ad-bar-fill { height: 100%; border-radius: 99px; transition: width 0.25s ease; }
.ad-bar-fill.tag { background: var(--primary); }
.ad-bar-fill.vlm { background: #5ace9d; }

.ad-unload-bridge { font-size: 12px; color: #e3b76a; padding: 6px 10px; border-radius: 6px; background: color-mix(in srgb, #e3b76a 12%, transparent); border: 1px dashed color-mix(in srgb, #e3b76a 45%, transparent); }
.ad-runtime-warn { font-size: 12px; color: var(--destructive); padding: 6px 10px; border-radius: 6px; background: color-mix(in srgb, var(--destructive) 12%, transparent); border: 1px solid color-mix(in srgb, var(--destructive) 35%, transparent); margin: 0; }

.ad-slots { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 12px; color: var(--muted-foreground); margin-top: 2px; }
.ad-slot-pills { display: flex; gap: 4px; flex-wrap: wrap; align-items: center; }
.ad-slot-pill { width: 16px; height: 7px; border-radius: 3px; background: var(--secondary); }
.ad-slot-pill.busy { background: #5ace9d; }

.ad-tel-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12px; color: var(--muted-foreground); font-variant-numeric: tabular-nums; }
.ad-log-rows { max-height: 160px; overflow-y: auto; display: flex; flex-direction: column; gap: 5px; }
.ad-log-row { font-size: 12px; padding: 6px 9px; border-radius: 5px; background: var(--muted); display: flex; flex-direction: column; gap: 2px; }

.ad-footer { padding: 12px 20px; border-top: 1px solid var(--border); background: var(--card); display: flex; align-items: center; justify-content: flex-end; gap: 12px; flex-wrap: wrap; }
.ad-footer-actions { display: flex; align-items: center; gap: 8px; margin-left: auto; }
.ad-btn-primary { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); font-weight: 600; }
.ad-btn-danger { background: var(--destructive); color: #fff; border-color: var(--destructive); font-weight: 600; }

@media (max-width: 600px) {
  .ad-row-2, .ad-kpi-grid { grid-template-columns: 1fr; }
}
</style>
