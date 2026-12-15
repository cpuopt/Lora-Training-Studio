<script setup lang="ts">
import { computed, onMounted, onBeforeUnmount, ref } from 'vue'
import { api } from '@/services/api'
const model = ref<any>(null), message = ref(''), busy = ref(false)
const selectedProfile = ref('cpu')
const profiles = [{ id: 'cpu', label: 'CPU' }, { id: 'cuda', label: 'GPU · NVIDIA CUDA' }, { id: 'directml', label: 'GPU · AMD / Intel DirectML（Windows）' }]
const selectedEnvironment = computed(() => model.value?.environments?.find((e: any) => e.profile === selectedProfile.value) || { installed: model.value?.installed, path: model.value?.environment })
let timer: ReturnType<typeof setTimeout> | undefined, disposed = false
async function refresh() {
  try { const next = await api('/api/annotations/models'); if (!model.value) selectedProfile.value = next.profile || 'cpu'; model.value = next } catch (e: any) { message.value = e.message }
  if (!disposed) timer = setTimeout(refresh, 2000)
}
async function manage(action: string) {
  busy.value = true; message.value = ''
  try { await api(`/api/annotations/models/${action}`, { method: 'POST', body: { profile: selectedProfile.value } }); model.value = await api('/api/annotations/models') }
  catch (e: any) { message.value = e.message } finally { busy.value = false }
}
async function cancel() { try { await api('/api/annotations/models-cancel', { method: 'POST' }) } catch (e: any) { message.value = e.message } }
onMounted(refresh)
onBeforeUnmount(() => { disposed = true; clearTimeout(timer) })
</script>
<template>
  <section class="rounded-lg border p-4 space-y-4 layout-span" aria-label="图像标注设置">
    <h3 class="font-semibold">图像标注 · 模型管理</h3>
    <p class="text-sm text-muted-foreground">Captioner 的 API、可用模型与提示词在「数据集 → 数据集列表 → 打标 / Caption」中独立配置。</p>
    <p v-if="message" role="status">{{ message }}</p>
    <div v-if="model" class="rounded border p-3 space-y-3">
      <h4 class="font-semibold">Booru · eva02-large-tagger-v3</h4>
      <label class="block">安装 / 管理环境<select v-model="selectedProfile" aria-label="Tagger 安装环境" class="input ml-2" :disabled="busy || model.task?.status === 'running' || !!model.active_job"><option v-for="p in profiles" :key="p.id" :value="p.id" :disabled="model.environments?.find((e: any) => e.profile === p.id)?.supported === false">{{ p.label }}</option></select></label>
      <p class="text-sm">所选环境：{{ selectedEnvironment.installed ? '已安装' : '未安装' }} · 模型：{{ model.downloaded ? '已下载' : '未下载' }} · 默认环境：{{ profiles.find(p => p.id === model.profile)?.label || 'CPU' }}</p>
      <p class="text-sm text-muted-foreground break-all">{{ selectedEnvironment.path }}</p>
      <p class="text-sm text-muted-foreground">CPU、CUDA、DirectML 各自使用 uv 独立 Python 3.11 环境；共享缓存与模型文件，不安装到训练环境。NVIDIA 环境包含 CUDA / cuDNN 依赖，仍需可用显卡驱动。</p>
      <p v-if="selectedEnvironment.check" role="status" class="text-sm">最近模型试跑：{{ selectedEnvironment.check.provider }}<span v-if="selectedEnvironment.check.warning" class="text-destructive"> · {{ selectedEnvironment.check.warning }}</span></p>
      <p v-else class="text-sm text-muted-foreground">尚未试跑此环境。安装完成后可点击「校验并加载模型」确认实际执行设备。</p>
      <div class="flex gap-2 flex-wrap">
        <button class="btn" :disabled="busy || model.task?.status === 'running' || !!model.active_job" @click="manage('install')">安装 / 修复环境</button>
        <button class="btn" :disabled="busy || !selectedEnvironment.installed || model.task?.status === 'running' || !!model.active_job" @click="manage('activate')">设为默认环境</button>
        <button class="btn" :disabled="busy || !selectedEnvironment.installed || model.task?.status === 'running' || !!model.active_job" @click="manage('download')">下载 / 续传模型</button>
        <button class="btn" :disabled="busy || !model.downloaded || !selectedEnvironment.installed || model.task?.status === 'running' || !!model.active_job" @click="manage('check')">校验并加载模型</button>
        <button class="btn" :disabled="busy || !model.downloaded || model.task?.status === 'running' || !!model.active_job" @click="manage('remove-model')">移除模型文件</button>
        <button v-if="model.task?.status === 'running'" class="btn" @click="cancel">停止操作</button>
      </div>
      <template v-if="model.task"><p role="status">{{ model.task.action }} · {{ model.task.profile }} · {{ model.task.status }} {{ model.task.error || model.task.warning || '' }}</p><pre class="max-h-48 overflow-auto text-xs whitespace-pre-wrap">{{ model.task.log }}</pre></template>
    </div>
  </section>
</template>
