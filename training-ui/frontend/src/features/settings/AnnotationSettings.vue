<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { Info } from '@lucide/vue'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Separator } from '@/components/ui/separator'
import { api } from '@/services/api'

const model = ref<any>(null)
const message = ref('')
const busy = ref(false)
const selectedProfile = ref('cpu')

const profiles = [
  { id: 'cpu', label: 'CPU' },
  { id: 'cuda', label: 'GPU · NVIDIA CUDA' },
  { id: 'directml', label: 'GPU · AMD / Intel DirectML（Windows）' },
]

const selectedEnvironment = computed(
  () =>
    model.value?.environments?.find((e: any) => e.profile === selectedProfile.value) || {
      installed: model.value?.installed,
      path: model.value?.environment,
    },
)

const locked = computed(() => busy.value || model.value?.task?.status === 'running' || Boolean(model.value?.local_job))

let timer: ReturnType<typeof setTimeout> | undefined
let disposed = false

async function refresh() {
  try {
    const next = await api('/api/annotations/models')
    if (!model.value) selectedProfile.value = next.profile || 'cpu'
    model.value = next
  } catch (e: any) {
    message.value = e.message
  }
  if (!disposed) timer = setTimeout(refresh, 2000)
}

async function manage(action: string) {
  busy.value = true
  message.value = ''
  try {
    await api(`/api/annotations/models/${action}`, { method: 'POST', body: { profile: selectedProfile.value } })
    model.value = await api('/api/annotations/models')
  } catch (e: any) {
    message.value = e.message
  } finally {
    busy.value = false
  }
}

async function cancel() {
  try {
    await api('/api/annotations/models-cancel', { method: 'POST' })
  } catch (e: any) {
    message.value = e.message
  }
}

onMounted(refresh)
onBeforeUnmount(() => {
  disposed = true
  clearTimeout(timer)
})
</script>

<template>
  <section class="flex max-w-4xl flex-col gap-4" aria-label="图像标注设置">
    <div class="flex flex-col gap-1">
      <h3 class="text-sm font-semibold">图像标注 · 模型管理</h3>
      <p class="text-xs text-muted-foreground">管理全局共享的本地 Booru Tagger 隔离环境与权重文件。</p>
    </div>

    <Alert>
      <Info />
      <AlertDescription>
        Captioner 的 API、可用模型与提示词在「数据集 → 数据集列表 → 打标 / Caption」中独立配置。
      </AlertDescription>
    </Alert>

    <p v-if="message" role="status" class="text-sm text-foreground">{{ message }}</p>

    <Card v-if="model" class="gap-4 py-4">
      <CardHeader class="px-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex flex-col gap-1">
            <CardTitle class="text-sm">Booru · eva02-large-tagger-v3</CardTitle>
            <CardDescription class="text-xs">
              所选环境：{{ selectedEnvironment.installed ? '已安装' : '未安装' }} · 模型：{{ model.downloaded ? '已下载' : '未下载' }} · 默认环境：{{ profiles.find(p => p.id === model.profile)?.label || 'CPU' }}
            </CardDescription>
          </div>
          <div class="flex flex-wrap items-center gap-1.5">
            <Badge :variant="selectedEnvironment.installed ? 'secondary' : 'outline'">
              {{ selectedEnvironment.installed ? '已安装' : '未安装' }}
            </Badge>
            <Badge :variant="model.downloaded ? 'secondary' : 'outline'">
              {{ model.downloaded ? '模型已下载' : '模型未下载' }}
            </Badge>
          </div>
        </div>
      </CardHeader>

      <CardContent class="flex flex-col gap-4 px-4">
        <div class="st-kv-list">
          <div class="st-kv-row">
            <label class="st-kv-label" for="tagger-profile-select">安装 / 管理环境</label>
            <div class="st-kv-control">
              <select
                id="tagger-profile-select"
                v-model="selectedProfile"
                aria-label="Tagger 安装环境"
                class="st-select max-w-sm"
                :disabled="locked"
              >
                <option
                  v-for="p in profiles"
                  :key="p.id"
                  :value="p.id"
                  :disabled="model.environments?.find((e: any) => e.profile === p.id)?.supported === false"
                >
                  {{ p.label }}
                </option>
              </select>
              <p class="text-xs text-muted-foreground">
                CPU、CUDA、DirectML 各自使用 uv 独立 Python 3.11 环境；共享缓存与模型文件，不安装到训练环境。NVIDIA 环境包含 CUDA / cuDNN 依赖，仍需可用显卡驱动。
              </p>
            </div>
          </div>

          <div v-if="selectedEnvironment.path" class="st-kv-row">
            <span class="st-kv-label">环境路径</span>
            <div class="st-kv-control">
              <code class="break-all font-mono text-xs text-muted-foreground">{{ selectedEnvironment.path }}</code>
            </div>
          </div>

          <div class="st-kv-row">
            <span class="st-kv-label">最近模型试跑</span>
            <div class="st-kv-control">
              <p v-if="selectedEnvironment.check" role="status" class="m-0 text-sm">
                最近模型试跑：{{ selectedEnvironment.check.provider }}<span v-if="selectedEnvironment.check.warning" class="text-destructive"> · {{ selectedEnvironment.check.warning }}</span>
              </p>
              <p v-else class="m-0 text-xs text-muted-foreground">
                尚未试跑此环境。安装完成后可点击「校验并加载模型」确认实际执行设备。
              </p>
            </div>
          </div>
        </div>

        <Separator />

        <div class="flex flex-wrap gap-2">
          <Button size="sm" variant="secondary" :disabled="locked" @click="manage('install')">安装 / 修复环境</Button>
          <Button size="sm" variant="outline" :disabled="locked || !selectedEnvironment.installed" @click="manage('activate')">设为默认环境</Button>
          <Button size="sm" variant="outline" :disabled="locked || !selectedEnvironment.installed" @click="manage('download')">下载 / 续传模型</Button>
          <Button size="sm" :disabled="locked || !model.downloaded || !selectedEnvironment.installed" @click="manage('check')">校验并加载模型</Button>
          <Button size="sm" variant="destructive" :disabled="locked || !model.downloaded" @click="manage('remove-model')">移除模型文件</Button>
          <Button v-if="model.task?.status === 'running'" size="sm" variant="outline" @click="cancel">停止操作</Button>
        </div>

        <div v-if="model.task" class="flex flex-col gap-2 rounded-md border bg-muted/40 p-3">
          <p role="status" class="m-0 text-xs font-medium">
            {{ model.task.action }} · {{ model.task.profile }} · {{ model.task.status }} {{ model.task.error || model.task.warning || '' }}
          </p>
          <pre class="m-0 max-h-48 overflow-auto rounded bg-background p-2 font-mono text-xs whitespace-pre-wrap">{{ model.task.log }}</pre>
        </div>
      </CardContent>
    </Card>
  </section>
</template>
