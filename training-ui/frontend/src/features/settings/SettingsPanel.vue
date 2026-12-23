<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { ChevronLeft, ChevronRight, FolderOpen, Menu, RotateCcw, Trash2 } from '@lucide/vue'
import Field from '@/components/forms/ConfigField.vue'
import { Badge } from '@/components/ui/badge'
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
} from '@/components/ui/breadcrumb'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Separator } from '@/components/ui/separator'
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from '@/components/ui/sheet'
import { LBAI } from '@/domain/training'
import { cn } from '@/lib/utils'
import { api, jobUrl } from '@/services/api'
import { useEditorStore } from '@/stores/editor'
import AccessPanel from './AccessPanel.vue'
import AnnotationSettings from './AnnotationSettings.vue'
import CaptionProviders from './CaptionProviders.vue'
import EnvironmentPanel, { type EnvironmentSummary } from './EnvironmentPanel.vue'
import PerformancePanel from './PerformancePanel.vue'
import SettingsNavTree, { type SettingsNavGroup, type SettingsNavItem } from './SettingsNavTree.vue'

const store = useEditorStore()
const message = ref('')
const busy = ref(false)
const environment = ref('')
const mossEnvironment = ref('')
const preview = ref<HTMLElement | null>(null)
const envSummary = ref<EnvironmentSummary>({ ready: 0, total: 0, busy: false })

const activeId = ref('env-manage')
const historyStack = ref<string[]>(['env-manage'])
const historyIndex = ref(0)
const search = ref('')
const sheetOpen = ref(false)
const openGroups = reactive<Record<string, boolean>>({
  'g-env': true,
  'g-models': true,
  'g-anno': true,
  'g-train': true,
  'g-sys': true,
})

const arches = computed(() => Object.entries(store.registry?.architectures || {}) as [string, any][])

// Missing sections stay absent until the user actually edits them.
const emptyUi = reactive<Record<string, any>>({})
const emptyPaths = reactive<Record<string, any>>({})
const defaultTargets = ref<any[]>(LBAI.defaultTargets())
const ui = computed(() => store.globalConfig.ui || emptyUi)
const paths = computed(() => store.globalConfig.model_paths || emptyPaths)
const targets = computed(() => ui.value.lbai_targets || defaultTargets.value)

watch(
  emptyUi,
  value => {
    if (!store.globalConfig.ui) store.globalConfig.ui = { ...value }
  },
  { deep: true },
)
watch(
  emptyPaths,
  value => {
    if (!store.globalConfig.model_paths) store.globalConfig.model_paths = { ...value }
  },
  { deep: true },
)
watch(
  defaultTargets,
  value => {
    if (!ui.value.lbai_targets) ui.value.lbai_targets = JSON.parse(JSON.stringify(value))
  },
  { deep: true },
)

function archConfiguredCount(arch: any) {
  const keys = Object.keys(arch?.global_paths || {})
  return keys.filter(k => Boolean(String(paths.value[k] || '').trim())).length
}

const navGroups = computed<SettingsNavGroup[]>(() => {
  const envRatio = envSummary.value.total > 0 ? `${envSummary.value.ready}/${envSummary.value.total}` : ''
  const modelItems: SettingsNavItem[] = arches.value.map(([id, arch]) => {
    const total = Object.keys(arch.global_paths || {}).length
    const filled = archConfiguredCount(arch)
    return {
      id: `model-${id}`,
      label: arch.display_name || id,
      scope: 'global',
      keywords: `${id} ${arch.display_name || ''} 模型 权重 路径 ${Object.keys(arch.global_paths || {}).join(' ')}`,
      dot: filled > 0 ? 'ok' : 'warn',
      badge: total > 0 ? `${filled}/${total}` : undefined,
      badgeTone: filled > 0 ? 'ok' : 'default',
    }
  })
  const configuredModels = modelItems.filter(item => item.dot === 'ok').length

  const groups: SettingsNavGroup[] = [
    {
      id: 'g-env',
      title: '环境准备',
      meta: envRatio || undefined,
      items: [
        {
          id: 'env-manage',
          label: '运行环境管理',
          scope: 'immediate',
          keywords: 'python uv venv cuda triton 安装 检测 重建 日志 缓存 清理 备份 首次',
          dot: envSummary.value.total > 0 && envSummary.value.ready === envSummary.value.total ? 'ok' : 'warn',
          badge: envRatio ? `${envRatio} 就绪` : undefined,
          badgeTone: envSummary.value.ready > 0 ? 'ok' : 'warn',
        },
        {
          id: 'env-paths',
          label: 'Python 环境路径',
          scope: 'global',
          keywords: 'main_venv anima_lumina krea2 moss venv python 路径覆盖',
          dot: 'ok',
        },
      ],
    },
  ]

  if (modelItems.length) {
    groups.push({
      id: 'g-models',
      title: '模型路径',
      meta: `${configuredModels}/${modelItems.length}`,
      items: modelItems,
    })
  }

  groups.push(
    {
      id: 'g-anno',
      title: '图像标注',
      items: [
        {
          id: 'anno-tagger',
          label: '本地打标模型',
          scope: 'immediate',
          keywords: 'booru eva02 tagger cpu cuda directml 模型下载 校验',
          dot: 'ok',
        },
        {
          id: 'anno-providers',
          label: '全局打标提供商',
          scope: 'immediate',
          keywords: 'captioner openai api key agy codex endpoint 模型列表',
          dot: 'ok',
        },
      ],
    },
    {
      id: 'g-train',
      title: '训练与评测',
      items: [
        {
          id: 'train-lbai',
          label: '训练估算目标 (LBAI)',
          scope: 'global',
          keywords: 'lbai 刻度 范围 单点 估算 颜色',
          badge: `${targets.value.length} 项`,
        },
        {
          id: 'train-bench',
          label: 'GPU 性能测试',
          scope: 'immediate',
          keywords: 'benchmark gemm tflops tops bf16 fp16 tf32 fp32 fp8 int8 cublas 显卡 性能',
          dot: 'ok',
        },
      ],
    },
    {
      id: 'g-sys',
      title: '外观与系统',
      items: [
        {
          id: 'sys-app',
          label: '应用外观与语言',
          scope: 'global',
          keywords: '主题 theme 语言 log_language 背景图片 模糊 亮度 焦点 阴影',
          dot: 'ok',
        },
        {
          id: 'sys-access',
          label: '局域网访问',
          scope: 'immediate',
          keywords: '密码 登录 退出登录 局域网 远程 访问安全',
          dot: 'ok',
        },
        {
          id: 'sys-maint',
          label: '任务维护',
          scope: 'immediate',
          keywords: '打开目录 tensorboard 清理日志 恢复默认 模板 重置',
          badge: store.name || '未选任务',
          badgeTone: store.name ? 'ok' : 'default',
        },
      ],
    },
  )

  return groups
})

const activeMeta = computed(() => {
  for (const group of navGroups.value) {
    const item = group.items.find(i => i.id === activeId.value)
    if (item) return { group, item }
  }
  return { group: navGroups.value[0], item: navGroups.value[0].items[0] }
})

const canGoBack = computed(() => historyIndex.value > 0)
const canGoForward = computed(() => historyIndex.value < historyStack.value.length - 1)

function selectNode(id: string, recordHistory = true) {
  activeId.value = id
  if (recordHistory && historyStack.value[historyIndex.value] !== id) {
    historyStack.value = historyStack.value.slice(0, historyIndex.value + 1)
    historyStack.value.push(id)
    historyIndex.value = historyStack.value.length - 1
  }
  sheetOpen.value = false
}

function goBack() {
  if (!canGoBack.value) return
  historyIndex.value -= 1
  selectNode(historyStack.value[historyIndex.value], false)
}

function goForward() {
  if (!canGoForward.value) return
  historyIndex.value += 1
  selectNode(historyStack.value[historyIndex.value], false)
}

function toggleGroup(groupId: string) {
  openGroups[groupId] = openGroups[groupId] === false
}

let dragging = false
let controller: AbortController | null = null

async function commitGlobal() {
  if (!store.globalConfig.ui && Object.keys(emptyUi).length) store.globalConfig.ui = { ...emptyUi }
  if (!store.globalConfig.model_paths && Object.keys(emptyPaths).length) store.globalConfig.model_paths = { ...emptyPaths }
  await store.saveGlobal()
}

async function run(action: () => Promise<void>) {
  busy.value = true
  message.value = ''
  try {
    await action()
  } catch (e: any) {
    message.value = e.message
  } finally {
    busy.value = false
  }
}

async function maintain(action: 'open-folder' | 'clear-logs' | 'reset-config') {
  const name = store.name
  if (!name) return
  if (action === 'clear-logs' && !window.confirm(`删除任务“${name}”的所有 TensorBoard 日志？此操作不可恢复。`)) return
  if (
    action === 'reset-config' &&
    !window.confirm(
      `将任务“${name}”的配置恢复为模板默认值？${store.dirty ? '当前未保存的配置、数据集和提示词编辑将被丢弃。' : ''}此操作会覆盖已保存的配置。`,
    )
  )
    return
  await run(async () => {
    await api(jobUrl(name, `/${action}`), { method: 'POST' })
    if (store.name !== name) return
    if (action === 'reset-config') {
      await store.selectJob(name)
      message.value = '配置已重置并重新读取'
    } else {
      message.value = action === 'clear-logs' ? 'TensorBoard 日志已清理' : '已请求打开任务目录'
    }
  })
}

async function save() {
  await run(async () => {
    for (const [i, t] of targets.value.entries()) {
      if (!t.name?.trim()) throw Error(`目标 ${i + 1} 需要名称`)
      const vals = t.type === 'point' ? [t.value] : [t.min, t.max]
      if (vals.some((v: any) => v === '' || v == null || !Number.isFinite(Number(v)) || Number(v) < 0))
        throw Error(`${t.name}: 请填写非负数值`)
      if (t.type !== 'point' && Number(t.min) > Number(t.max)) throw Error(`${t.name}: 下限不能大于上限`)
    }
    ui.value.lbai_targets = LBAI.normalizeTargets(targets.value, false)
    await commitGlobal()
    message.value = '全局设置已保存'
  })
}

async function syncEnvironmentPaths() {
  const cfg = await api('/api/global-config')
  for (const key of ['main_venv_path', 'anima_lumina_venv_path', 'krea2_venv_path', 'moss_venv_path']) {
    if (cfg[key] !== undefined) store.globalConfig[key] = cfg[key]
  }
}

function sync(arch: any) {
  const source = paths.value[arch.all_in_one_source_key]
  if (source) {
    for (const key of Object.keys(arch.global_paths)) paths.value[key] = source
  }
}

async function upload(event: Event) {
  const file = (event.target as HTMLInputElement).files?.[0]
  if (!file) return
  await run(async () => {
    const image = await new Promise<string>((resolve, reject) => {
      const r = new FileReader()
      r.onload = () => resolve(String(r.result))
      r.onerror = () => reject(Error('读取图片失败'))
      r.readAsDataURL(file)
    })
    const result = await api('/api/global/background', { method: 'POST', body: { image } })
    if (!result.success) throw Error(result.error || '上传失败')
    ui.value.background = result.url
    await commitGlobal()
    message.value = '背景已上传并保存'
  })
}

async function removeBackground() {
  await run(async () => {
    await api('/api/global/background', { method: 'DELETE' })
    delete ui.value.background
    await store.saveGlobal()
    message.value = '背景已移除'
  })
}

function position(e: PointerEvent) {
  if (!dragging || !preview.value) return
  const rect = preview.value.getBoundingClientRect()
  ui.value.background_position = `${Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100)).toFixed(1)}% ${Math.max(0, Math.min(100, ((e.clientY - rect.top) / rect.height) * 100)).toFixed(1)}%`
}

function down(e: PointerEvent) {
  dragging = true
  preview.value?.setPointerCapture(e.pointerId)
  position(e)
}

function background() {
  const v = ui.value
  localStorage.setItem('ui_theme', v.theme || 'github-dark')
  localStorage.setItem(
    'ui_background',
    JSON.stringify({
      url: v.background || '',
      position: v.background_position || '50% 50%',
      dim: v.dim_level ?? 70,
      brightness: v.brightness_level ?? 100,
      blur: v.blur_level ?? 10,
      textShadow: v.text_shadow_size ?? 0,
    }),
  )
  document.documentElement.setAttribute('data-theme', v.theme || 'github-dark')
  document.documentElement.classList.toggle('dark', v.theme !== 'github-light')
}

watch(ui, background, { deep: true })

onMounted(async () => {
  controller = new AbortController()
  try {
    const r = await api('/api/backends/krea2/status', { signal: controller.signal })
    environment.value = r.installed
      ? 'Python 环境已找到；训练前会继续检查依赖与 CUDA。'
      : '请运行 setup_krea2.bat 或 setup_krea2.sh 安装隔离环境。'
  } catch (e: any) {
    if (e.name !== 'AbortError') environment.value = e.message
  }
})

onMounted(async () => {
  try {
    const r = await api('/api/backends/moss_image/status')
    mossEnvironment.value = r.dependencies
      ? `依赖已验证；CUDA: ${r.cuda}`
      : r.error || '请运行 setup_moss.bat / setup_moss.sh 安装隔离环境。'
  } catch (e: any) {
    mossEnvironment.value = e.message
  }
})

onBeforeUnmount(() => controller?.abort())
</script>

<template>
  <section class="st-ide-shell" aria-label="全局设置工作台">
    <!-- Desktop Left Navigation Tree -->
    <aside class="st-tree-pane" aria-label="全局设置导航树">
      <SettingsNavTree
        :groups="navGroups"
        :active-id="activeId"
        :search="search"
        :open-groups="openGroups"
        @select="selectNode"
        @update:search="search = $event"
        @toggle-group="toggleGroup"
      />
    </aside>

    <!-- Portrait Mobile Slide-over Sheet Drawer -->
    <Sheet v-model:open="sheetOpen">
      <SheetContent side="left" class="w-[min(300px,85vw)] gap-0 p-0">
        <SheetHeader class="sr-only">
          <SheetTitle>设置导航目录</SheetTitle>
          <SheetDescription>按系统使用顺序浏览与搜索全局配置项</SheetDescription>
        </SheetHeader>
        <SettingsNavTree
          :groups="navGroups"
          :active-id="activeId"
          :search="search"
          :open-groups="openGroups"
          @select="selectNode"
          @update:search="search = $event"
          @toggle-group="toggleGroup"
        />
      </SheetContent>
    </Sheet>

    <!-- Right Focused Detail Pane -->
    <div class="st-detail-pane">
      <header class="st-detail-header">
        <div class="flex min-w-0 items-center gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            class="st-mobile-menu-btn h-8 px-2.5 text-xs"
            aria-label="打开设置目录"
            @click="sheetOpen = true"
          >
            <Menu />
            目录
          </Button>

          <Breadcrumb>
            <BreadcrumbList>
              <BreadcrumbItem>
                <span class="text-xs text-muted-foreground">{{ activeMeta.group.title }}</span>
              </BreadcrumbItem>
              <BreadcrumbSeparator />
              <BreadcrumbItem>
                <BreadcrumbPage class="text-sm font-semibold">{{ activeMeta.item.label }}</BreadcrumbPage>
              </BreadcrumbItem>
            </BreadcrumbList>
          </Breadcrumb>
        </div>

        <div class="flex items-center gap-2">
          <Badge
            :variant="activeMeta.item.scope === 'global' ? 'secondary' : 'outline'"
            :class="cn(
              activeMeta.item.scope === 'immediate' && 'border-[var(--sb-ok-dot)]/45 text-[var(--sb-ok-text)]',
              activeMeta.item.scope === 'global' && 'border-primary/40 text-primary',
            )"
          >
            {{ activeMeta.item.scope === 'global' ? '修改后需点底部保存' : '操作即时生效' }}
          </Badge>

          <div class="st-history-nav flex items-center gap-1" aria-label="浏览历史">
            <Button
              type="button"
              variant="outline"
              size="icon-xs"
              :disabled="!canGoBack"
              aria-label="上一个设置项"
              @click="goBack"
            >
              <ChevronLeft />
            </Button>
            <Button
              type="button"
              variant="outline"
              size="icon-xs"
              :disabled="!canGoForward"
              aria-label="下一个设置项"
              @click="goForward"
            >
              <ChevronRight />
            </Button>
          </div>
        </div>
      </header>

      <div class="st-detail-scroll">
        <!-- Stage 1: Environment Management -->
        <div v-show="activeId === 'env-manage'">
          <EnvironmentPanel @changed="syncEnvironmentPaths" @summary="envSummary = $event" />
        </div>

        <!-- Stage 1: Python Venv Path Overrides -->
        <section v-show="activeId === 'env-paths'" class="flex max-w-4xl flex-col gap-4" aria-label="Python 环境路径">
          <div class="flex flex-col gap-1">
            <h3 class="text-sm font-semibold">Python 环境路径</h3>
            <p class="m-0 text-xs text-muted-foreground">
              环境安装管理会自动回填下方路径；仅当需要指定自定义离线虚拟环境目录时手动覆盖，修改后请点击底部「保存全局设置」。
            </p>
          </div>

          <Card class="gap-4 py-4">
            <CardContent class="flex flex-col gap-4 px-4">
              <Field
                :object="store.globalConfig"
                field="main_venv_path"
                label="主环境（轻量控制）路径"
                help="安装管理自动维护；不得指向模型环境"
              />
              <Separator />
              <div class="flex flex-col gap-1.5">
                <h4 class="m-0 text-xs font-semibold text-foreground">Anima / Lumina 共享训练环境</h4>
                <Field
                  :object="store.globalConfig"
                  field="anima_lumina_venv_path"
                  label="Anima / Lumina Python 环境"
                  help="默认：项目目录 / venv-anima-lumina；安装：setup_anima_lumina.bat 或 .sh。旧版显式 venv_path 仍可回退使用。"
                />
              </div>
              <Separator />
              <div class="flex flex-col gap-1.5">
                <Field
                  :object="store.globalConfig"
                  field="krea2_venv_path"
                  label="Krea 2 Python 环境"
                  help="安装后自动更新路径；旧默认：项目目录 / venv-krea2"
                />
                <p v-if="environment" class="m-0 text-xs text-muted-foreground">{{ environment }}</p>
              </div>
              <Separator />
              <div class="flex flex-col gap-1.5">
                <Field
                  :object="store.globalConfig"
                  field="moss_venv_path"
                  label="MOSS Python 环境"
                  help="安装后自动更新路径；旧默认：项目目录 / venv-moss"
                />
                <p v-if="mossEnvironment" class="m-0 text-xs text-muted-foreground">{{ mossEnvironment }}</p>
              </div>
            </CardContent>
          </Card>
        </section>

        <!-- Stage 2: Model Paths (One leaf per architecture) -->
        <section
          v-for="[id, arch] in arches"
          :key="id"
          v-show="activeId === `model-${id}`"
          class="flex max-w-4xl flex-col gap-4"
          :aria-label="`${arch.display_name} 模型路径`"
        >
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex flex-col gap-1">
              <h3 class="text-sm font-semibold">{{ arch.display_name }} 模型路径</h3>
              <p class="m-0 text-xs text-muted-foreground">
                配置 {{ arch.display_name }} 训练与预览采样使用的全局默认模型权重路径。
              </p>
            </div>
            <div class="flex flex-wrap items-center gap-2">
              <Button
                v-if="arch.all_in_one && arch.all_in_one_source_key"
                type="button"
                size="sm"
                variant="secondary"
                @click="sync(arch)"
              >
                将首个路径用作 All-in-One 权重
              </Button>
              <Button type="button" size="sm" variant="outline" @click="selectNode('env-paths')">
                查看 Python 环境路径
              </Button>
            </div>
          </div>

          <Card class="gap-4 py-4">
            <CardContent class="flex flex-col gap-4 px-4">
              <Field
                v-for="(def, key) in arch.global_paths"
                :key="key"
                :object="paths"
                :field="String(key)"
                :label="(def as any).label"
                type="text"
                :help="(def as any).placeholder"
              />
            </CardContent>
          </Card>
        </section>

        <!-- Stage 3: Annotation Settings & Global Providers -->
        <div v-show="activeId === 'anno-tagger'">
          <AnnotationSettings />
        </div>

        <div v-show="activeId === 'anno-providers'">
          <CaptionProviders />
        </div>

        <!-- Stage 4: Training Estimate Targets (LBAI) & GPU Benchmark -->
        <section v-show="activeId === 'train-lbai'" class="flex max-w-4xl flex-col gap-4" aria-label="训练估算目标">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex flex-col gap-1">
              <h3 class="text-sm font-semibold">训练估算目标 (LBAI)</h3>
              <p class="m-0 text-xs text-muted-foreground">
                目标仅影响训练程度刻度，支持范围或单点；在全局保存后生效。
              </p>
            </div>
            <div class="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                size="sm"
                variant="secondary"
                @click="targets.push({ name: '新目标', type: 'range', min: 0, max: 1, color: '#60a5fa' })"
              >
                添加目标
              </Button>
              <Button type="button" size="sm" variant="outline" @click="ui.lbai_targets = LBAI.defaultTargets()">
                恢复默认
              </Button>
            </div>
          </div>

          <div class="flex flex-col gap-3">
            <Card v-for="(target, i) in targets" :key="i" class="gap-3 py-3">
              <CardContent class="grid grid-cols-1 gap-3 px-4 md:grid-cols-3">
                <Field :object="target" field="name" label="名称" />
                <Field :object="target" field="type" label="类型" type="select" :options="['range', 'point']" />
                <div class="field">
                  <label>颜色</label>
                  <div class="flex items-center gap-2">
                    <input
                      v-model="target.color"
                      type="color"
                      class="h-9 w-12 cursor-pointer rounded-md border bg-background p-1"
                    />
                    <span class="font-mono text-xs text-muted-foreground">{{ target.color }}</span>
                  </div>
                </div>
                <Field v-if="target.type === 'point'" :object="target" field="value" label="点值" type="number" :min="0" />
                <template v-else>
                  <Field :object="target" field="min" label="下限" type="number" :min="0" />
                  <Field :object="target" field="max" label="上限" type="number" :min="0" />
                </template>
                <div class="flex items-end">
                  <Button type="button" size="sm" variant="destructive" @click="targets.splice(i, 1)">删除目标</Button>
                </div>
              </CardContent>
            </Card>
          </div>
        </section>

        <div v-show="activeId === 'train-bench'">
          <PerformancePanel />
        </div>

        <!-- Stage 5: App Appearance & Language, Access Control, Task Maintenance -->
        <section v-show="activeId === 'sys-app'" class="flex max-w-4xl flex-col gap-4" aria-label="应用外观与语言">
          <div class="flex flex-col gap-1">
            <h3 class="text-sm font-semibold">应用</h3>
            <p class="m-0 text-xs text-muted-foreground">
              自定义训练日志语言、界面配色主题与工作台背景效果，修改实时预览，点击底部「保存全局设置」持久化。
            </p>
          </div>

          <Card class="gap-4 py-4">
            <CardContent class="flex flex-col gap-4 px-4">
              <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <Field
                  :object="ui"
                  field="log_language"
                  label="训练日志语言"
                  type="select"
                  :fallback="'zh_CN'"
                  :options="[
                    { value: 'zh_CN', label: '中文' },
                    { value: 'en', label: 'English' },
                    { value: 'ja', label: '日本語' },
                  ]"
                />
                <Field
                  :object="ui"
                  field="theme"
                  label="主题"
                  type="select"
                  fallback="github-dark"
                  :options="['github-dark', 'github-light', 'midnight-blue', 'cherry-pink']"
                />
              </div>

              <Separator />

              <div class="flex flex-col gap-3">
                <div class="flex flex-wrap items-center gap-3">
                  <label class="flex flex-col gap-1.5 text-xs text-muted-foreground">
                    背景图片
                    <input type="file" accept="image/*" :disabled="busy" @change="upload" />
                  </label>
                  <Button v-if="ui.background" type="button" size="sm" variant="outline" @click="removeBackground">
                    移除背景
                  </Button>
                </div>

                <template v-if="ui.background">
                  <div
                    ref="preview"
                    class="relative h-48 cursor-crosshair touch-none overflow-hidden rounded-lg border"
                    :style="{
                      backgroundImage: `url(${JSON.stringify(ui.background)})`,
                      backgroundSize: 'cover',
                      backgroundPosition: ui.background_position || '50% 50%',
                    }"
                    @pointerdown="down"
                    @pointermove="position"
                    @pointerup="dragging = false"
                    @pointercancel="dragging = false"
                  >
                    <span
                      class="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 text-white drop-shadow"
                      :style="{
                        left: (ui.background_position || '50% 50%').split(' ')[0],
                        top: (ui.background_position || '50% 50%').split(' ')[1],
                      }"
                    >
                      ⊕
                    </span>
                  </div>
                  <p class="m-0 text-xs text-muted-foreground">拖动调整背景焦点位置。</p>
                  <div class="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                    <Field :object="ui" field="background_position" label="焦点位置" fallback="50% 50%" />
                    <Field
                      v-for="[key, label, fallback] in [
                        ['dim_level', '遮罩强度 (%)', 70],
                        ['brightness_level', '亮度 (%)', 100],
                        ['blur_level', '模糊 (px)', 10],
                        ['text_shadow_size', '文字阴影 (px)', 0],
                      ]"
                      :key="String(key)"
                      :object="ui"
                      :field="String(key)"
                      :label="String(label)"
                      type="number"
                      :fallback="fallback"
                      :min="0"
                    />
                  </div>
                </template>
              </div>
            </CardContent>
          </Card>
        </section>

        <div v-show="activeId === 'sys-access'">
          <AccessPanel />
        </div>

        <section v-show="activeId === 'sys-maint'" class="flex max-w-3xl flex-col gap-4" aria-label="任务维护">
          <Card v-if="store.name" class="gap-4 py-4">
            <CardHeader class="px-4">
              <div class="flex flex-wrap items-center justify-between gap-2">
                <CardTitle class="text-sm">任务维护 · {{ store.name }}</CardTitle>
                <Badge variant="secondary">{{ store.running ? '运行中' : '空闲' }}</Badge>
              </div>
              <CardDescription class="text-xs">
                运行时暂停日志清理和重置。恢复默认配置会重新读取任务，并丢弃尚未保存的任务编辑。
              </CardDescription>
            </CardHeader>
            <CardContent class="flex flex-wrap gap-2 px-4">
              <Button type="button" size="sm" variant="secondary" :disabled="busy" @click="maintain('open-folder')">
                <FolderOpen />
                打开任务目录
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                :disabled="busy || store.running"
                @click="maintain('clear-logs')"
              >
                <Trash2 />
                清理 TensorBoard 日志
              </Button>
              <Button
                type="button"
                size="sm"
                variant="destructive"
                :disabled="busy || store.running"
                @click="maintain('reset-config')"
              >
                <RotateCcw />
                恢复模板默认配置
              </Button>
            </CardContent>
          </Card>

          <Card v-else class="py-6">
            <CardHeader class="px-4 text-center">
              <CardTitle class="text-sm">尚未选中训练任务</CardTitle>
              <CardDescription class="text-xs">
                请在左侧任务列表中先选择一个训练任务，再回到此处打开目录、清理 TensorBoard 日志或恢复模板默认配置。
              </CardDescription>
            </CardHeader>
          </Card>
        </section>
      </div>

      <!-- Sticky Bottom Commit Footer (JetBrains Commit Bar) -->
      <footer class="st-detail-footer">
        <div class="flex min-w-0 items-center gap-2 text-xs text-muted-foreground">
          <span
            :class="cn(
              'size-2 shrink-0 rounded-full',
              store.globalDirty ? 'bg-[var(--sb-warn)]' : 'bg-[var(--sb-ok-dot)]',
            )"
          />
          <span v-if="message" role="status" class="truncate text-foreground">{{ message }}</span>
          <span v-else-if="store.globalDirty" class="truncate text-[var(--sb-warn)]">
            有未保存的全局配置更改（Ctrl+S 或点击右侧按钮保存）
          </span>
          <span v-else class="truncate">全局配置已同步（环境管理、打标与性能测试操作即时生效）</span>
        </div>

        <div class="flex shrink-0 items-center gap-2">
          <Button type="button" size="sm" :disabled="busy" @click="save">
            {{ busy ? '保存中…' : '保存全局设置' }}
          </Button>
        </div>
      </footer>
    </div>
  </section>
</template>
