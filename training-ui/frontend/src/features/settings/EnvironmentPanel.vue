<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { ChevronDown } from '@lucide/vue'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Separator } from '@/components/ui/separator'
import { cn } from '@/lib/utils'
import { api } from '@/services/api'

export interface EnvironmentSummary {
  ready: number
  total: number
  busy: boolean
}

const emit = defineEmits<{ changed: []; summary: [EnvironmentSummary] }>()
const data = ref<any>({ environments: [], history: [] })
const task = ref<any>(null)
const logs = ref('')
const error = ref('')
const follow = ref(true)
const output = ref<HTMLElement | null>(null)
const pending = ref(false)
const cuda = ref('cu128')
const historyOpen = ref(false)

let timer: ReturnType<typeof setTimeout> | undefined
let stopped = false
let cursor = 0
let decoder = new TextDecoder()
let taskId = ''
let notified = ''
let profileLoaded = false

const labels: Record<string, string> = {
  missing: '未安装',
  invalid: '依赖异常',
  ready: '验证通过',
  'no-cuda': '依赖可用，CUDA 不可用',
  running: '运行中',
  stopping: '停止中',
  completed: '已完成',
  failed: '失败',
  stopped: '已停止',
  interrupted: '已中断',
}
const tritonLabels: Record<string, string> = {
  missing: '未安装（可选依赖）',
  broken: '导入失败',
  importable: '可导入（未验证 GPU 编译）',
}

const supportsTritonInstall = (id: string) => id === 'anima-lumina' || id === 'krea2'

function tritonStatusLabel(triton: any) {
  if (!triton) return '待检测（请点击检测刷新）'
  if (triton.gpu_compile_verified === true) return 'GPU 编译验证通过'
  if (triton.gpu_compile_verified === false) return '可导入（GPU 编译验证失败）'
  return tritonLabels[triton.status] || '未知状态'
}

function statusDotClass(env: any) {
  if (env.status === 'ready') return 'bg-[var(--sb-ok-dot)]'
  if (env.status === 'invalid' || env.status === 'no-cuda') return 'bg-destructive'
  return 'bg-[var(--sb-warn)]'
}

function statusBadgeClass(env: any) {
  if (env.status === 'ready') return 'border-[var(--sb-ok-dot)]/45 text-[var(--sb-ok-text)]'
  if (env.status === 'invalid' || env.status === 'no-cuda') return 'border-destructive/45 text-destructive'
  return 'border-[var(--sb-warn)]/45 text-[var(--sb-warn)]'
}

function emitSummary() {
  const envs = Array.isArray(data.value?.environments) ? data.value.environments : []
  emit('summary', {
    ready: envs.filter((e: any) => e.status === 'ready').length,
    total: envs.length,
    busy: Boolean(data.value?.busy || (task.value && ['running', 'stopping'].includes(task.value.status))),
  })
}

async function refresh() {
  data.value = await api('/api/environments')
  if (!profileLoaded && data.value.environments) {
    cuda.value = data.value.environments.find((e: any) => e.id === 'krea2')?.cuda_profile || 'cu128'
    profileLoaded = true
  }
  if (data.value.task && data.value.task.id !== taskId) {
    taskId = data.value.task.id
    cursor = 0
    logs.value = ''
    decoder = new TextDecoder()
  }
  task.value = data.value.task
  emitSummary()
  return data.value
}

async function poll() {
  try {
    await refresh()
    if (taskId) {
      let r: any
      do {
        r = await api(`/api/environment-tasks/${taskId}?after=${cursor}`)
        const bytes = Uint8Array.from(atob(r.output || ''), c => c.charCodeAt(0))
        logs.value += decoder.decode(bytes, { stream: true })
        cursor = r.cursor
        // Bound browser rendering without changing the persisted download.
        if (logs.value.length > 1000000) logs.value = '[仅显示最近日志；完整内容可下载]\n' + logs.value.slice(-800000)
      } while (r.hasMore && !stopped)
      task.value = r
      if (notified !== r.id && !['running', 'stopping'].includes(r.status)) {
        notified = r.id
        await refresh()
        emit('changed')
      }
      if (follow.value) {
        await nextTick()
        output.value?.scrollTo({ top: output.value.scrollHeight })
      }
    }
    error.value = ''
  } catch (e: any) {
    error.value = e.message
  } finally {
    if (!stopped) timer = setTimeout(poll, 1500)
  }
}

async function start(id: string, action: string) {
  if (action === 'install' && !window.confirm('将在新目录安装并验证，成功后切换路径；旧环境保留占用空间。请先保存其他全局设置。继续？')) return
  pending.value = true
  error.value = ''
  try {
    const r = await api(`/api/environments/${id}/${action}`, { method: 'POST', body: id === 'krea2' ? { cuda: cuda.value } : {} })
    taskId = r.id
    cursor = 0
    logs.value = ''
    decoder = new TextDecoder()
    task.value = r
    await refresh()
  } catch (e: any) {
    error.value = e.message
  } finally {
    pending.value = false
  }
}

async function stop() {
  try {
    task.value = await api(`/api/environment-tasks/${taskId}/stop`, { method: 'POST' })
  } catch (e: any) {
    error.value = e.message
  }
}

async function copy() {
  try {
    await navigator.clipboard.writeText(logs.value)
  } catch (e: any) {
    error.value = e.message
  }
}

async function cleanup(item: any) {
  if (!window.confirm(`永久删除旧环境：\n${item.path}\n只删除已登记且未使用的环境；删除后无法直接回退。确认？`)) return
  pending.value = true
  try {
    await api('/api/environments/cleanup', { method: 'POST', body: { path: item.path, confirm: true } })
    await refresh()
  } catch (e: any) {
    error.value = e.message
  } finally {
    pending.value = false
  }
}

onMounted(() => poll())
onBeforeUnmount(() => {
  stopped = true
  clearTimeout(timer)
})
</script>

<template>
  <section class="flex flex-col gap-3" aria-label="环境管理">
    <div class="flex flex-col gap-1">
      <h3 class="text-sm font-semibold">环境管理 · Python 3.12 / uv</h3>
      <p class="m-0 text-xs text-muted-foreground">
        主环境只负责控制与安装。模型环境相互隔离，通过共享 uv 缓存和硬链接复用相同构建；跨文件系统会退回复制。安装日志只读，不接受命令输入。
      </p>
    </div>

    <Alert v-if="error" variant="destructive">
      <AlertDescription class="whitespace-pre-wrap">{{ error }}</AlertDescription>
    </Alert>
    <Alert v-if="data.trainingBusy">
      <AlertDescription>请先停止训练、采样及 TensorBoard，并卸载驻留模型，再安装环境。</AlertDescription>
    </Alert>
    <Alert v-if="data.busy && (!task || !['running', 'stopping'].includes(task.status))">
      <AlertDescription>检测到命令行环境操作，暂时禁止启动新任务；该操作日志请在启动它的终端查看。</AlertDescription>
    </Alert>

    <div class="grid grid-cols-1 gap-3 xl:grid-cols-2">
      <Card v-for="env in data.environments" :key="env.id" class="flex flex-col gap-2.5 bg-background/50 py-3">
        <CardHeader class="px-3.5 pb-0">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <CardTitle class="flex items-center gap-2 text-sm">
              <span :class="cn('size-2 shrink-0 rounded-full', statusDotClass(env))" />
              <span>{{ env.label }}</span>
            </CardTitle>
            <Badge variant="outline" :class="statusBadgeClass(env)">
              {{ labels[env.status] || (env.installed ? '待检测' : '未安装') }}
            </Badge>
          </div>
        </CardHeader>

        <CardContent class="flex flex-1 flex-col gap-2 px-3.5 text-xs">
          <p v-if="env.path" class="m-0 break-all font-mono text-muted-foreground">{{ env.path }}</p>
          <p v-if="env.checked_at" class="m-0 text-muted-foreground">
            上次检测：{{ new Date(env.checked_at * 1000).toLocaleString() }}；可点击检测刷新结果
          </p>
          <p v-if="env.python" class="m-0 text-foreground">
            Python {{ env.python }} · CUDA {{ env.cuda === null ? '不适用' : env.cuda ? '可用' : '不可用' }}
            <span v-if="env.link_mode"> · {{ env.link_mode }}</span>
          </p>

          <dl
            v-if="env.versions && Object.keys(env.versions).length"
            class="m-0 grid grid-cols-1 gap-x-3 gap-y-1 rounded-md bg-muted/60 px-2.5 py-1.5 font-mono sm:grid-cols-2"
          >
            <div v-for="(version, name) in env.versions" :key="String(name)" class="flex items-center justify-between gap-2">
              <dt class="text-muted-foreground">{{ name }}</dt>
              <dd class="m-0 text-foreground">{{ version }}</dd>
            </div>
          </dl>

          <div v-if="env.id !== 'main'" class="flex flex-col gap-1.5 rounded-md border border-dashed p-2.5" aria-label="Triton 检测">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <p class="m-0 text-foreground">
                Triton：{{ tritonStatusLabel(env.triton) }}<span v-if="env.triton?.version" class="font-mono"> · {{ env.triton.version }}</span>
              </p>
              <Button
                v-if="supportsTritonInstall(env.id) && data.platform === 'win32'"
                size="xs"
                variant="outline"
                :disabled="pending || data.busy || data.trainingBusy || env.status !== 'ready'"
                @click="start(env.id, 'install-triton')"
              >
                安装 triton-windows
              </Button>
            </div>
            <p v-if="supportsTritonInstall(env.id) && data.platform === 'win32'" class="m-0 text-muted-foreground">
              可选安装，需 Windows 和验证通过的环境。安装后自动测试 GPU 编译；不会自动开启训练的 Torch Compile。
            </p>
            <p v-if="supportsTritonInstall(env.id) && data.platform === 'linux'" class="m-0 text-muted-foreground">
              Linux 使用 triton 包，不使用 triton-windows；点击检测可查看当前环境是否可导入。
            </p>
            <p v-for="(version, name) in env.triton?.distributions" :key="String(name)" class="m-0 font-mono text-muted-foreground">
              {{ name }} {{ version }}
            </p>
            <p class="m-0 text-muted-foreground">
              Torch Compile 默认 inductor 的 GPU 加速依赖 Triton；可导入不代表完整训练可编译。缺失不影响关闭 Compile 的普通训练。
            </p>
            <pre v-if="env.triton?.error || env.triton?.gpu_compile_error" class="m-0 whitespace-pre-wrap break-all rounded bg-muted/60 p-1.5 font-mono text-destructive">{{ env.triton.error || env.triton.gpu_compile_error }}</pre>
          </div>

          <pre v-if="env.errors?.length" class="m-0 whitespace-pre-wrap rounded bg-destructive/10 p-2 font-mono text-xs text-destructive">{{ env.errors.join('\n') }}</pre>

          <label v-if="env.id === 'krea2'" class="flex items-center gap-2 text-xs text-muted-foreground">
            <span>CUDA 构建</span>
            <select v-model="cuda" class="st-select h-7 w-28 font-mono text-xs" :disabled="data.busy">
              <option v-for="v in ['cu124', 'cu128', 'cu130', 'cu132']" :key="v" :value="v">{{ v }}</option>
            </select>
          </label>
        </CardContent>

        <CardFooter class="mt-auto flex flex-wrap gap-2 px-3.5 pt-0">
          <Button size="xs" variant="secondary" :disabled="pending || data.busy" @click="start(env.id, 'check')">检测</Button>
          <Button
            size="xs"
            :variant="env.installed ? 'outline' : 'default'"
            :disabled="pending || data.busy || data.trainingBusy"
            @click="start(env.id, 'install')"
          >
            {{ env.installed ? '重建环境' : '安装环境' }}
          </Button>
        </CardFooter>
      </Card>
    </div>

    <p v-if="data.cache" class="m-0 break-all font-mono text-xs text-muted-foreground">
      共享缓存：{{ data.cache }}
    </p>

    <div class="overflow-hidden rounded-lg border">
      <div class="flex flex-wrap items-center justify-between gap-2 border-b bg-muted/60 px-3 py-2">
        <div class="flex items-center gap-2 text-xs font-semibold">
          <span>安装控制台</span>
          <Badge v-if="task" variant="outline">{{ labels[task.status] || task.status }}</Badge>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <label class="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
            <input v-model="follow" type="checkbox" />
            自动滚动
          </label>
          <Button size="xs" variant="outline" @click="copy">复制</Button>
          <Button v-if="taskId" size="xs" variant="outline" as-child>
            <a :href="`/api/environment-tasks/${taskId}/log`" download>下载完整日志</a>
          </Button>
          <Button
            v-if="task && ['running', 'stopping'].includes(task.status)"
            size="xs"
            variant="destructive"
            :disabled="task.status === 'stopping'"
            @click="stop"
          >
            停止安装
          </Button>
        </div>
      </div>
      <pre
        ref="output"
        class="m-0 h-56 overflow-auto bg-[#0b0f17] p-3 font-mono text-xs whitespace-pre-wrap text-[#b7f5d2]"
        aria-label="安装日志"
      >{{ logs || '等待环境检测或安装输出…' }}</pre>
    </div>

    <Alert v-if="task?.error" variant="destructive">
      <AlertDescription class="whitespace-pre-wrap">{{ task.error }}</AlertDescription>
    </Alert>

    <Collapsible v-if="data.history?.length" v-model:open="historyOpen" class="rounded-lg border px-3 py-2">
      <CollapsibleTrigger as-child>
        <button type="button" class="flex w-full items-center justify-between text-xs font-medium text-foreground">
          <span>旧环境与回退备份（{{ data.history.length }} 项，保留期间仍占空间）</span>
          <ChevronDown class="size-4 text-muted-foreground transition-transform" :class="{ 'rotate-180': historyOpen }" />
        </button>
      </CollapsibleTrigger>
      <CollapsibleContent class="pt-2">
        <div class="flex flex-col gap-2">
          <div v-for="(item, idx) in data.history" :key="item.path" class="flex flex-col gap-2">
            <Separator v-if="Number(idx) > 0" />
            <div class="flex flex-wrap items-center justify-between gap-2 pt-1">
              <span class="min-w-0 flex-1 break-all font-mono text-xs text-muted-foreground">{{ item.path }}</span>
              <Button
                size="xs"
                variant="destructive"
                :disabled="pending || data.busy || data.trainingBusy"
                @click="cleanup(item)"
              >
                清理旧环境
              </Button>
            </div>
          </div>
        </div>
      </CollapsibleContent>
    </Collapsible>
  </section>
</template>
