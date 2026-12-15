<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { api } from '@/services/api'

type Provider = {
  id: string; kind: 'agy' | 'codex' | 'openai'; name: string; enabled: boolean
  endpoint?: string; has_key?: boolean; models: string[]
}
const url = '/api/annotations/providers'
const rows = ref<Provider[]>([])
const draft = ref<Provider>()
const busy = ref(false), message = ref(''), key = ref(''), clear = ref(false)

function select(row?: Provider) {
  draft.value = row ? { ...row } : { id: '', kind: 'openai', name: '', endpoint: '', enabled: true, models: [] }
  key.value = ''
  clear.value = false
  message.value = ''
}
async function run(task: () => Promise<void>) {
  busy.value = true
  message.value = ''
  try { await task() }
  catch (e: any) { message.value = e.message }
  finally { busy.value = false }
}
async function load() {
  await run(async () => {
    rows.value = await api(url)
    select(rows.value[0])
  })
}
async function save(refresh: boolean) {
  await run(async () => {
    const row = draft.value!
    const result = await api(url, { method: 'PUT', body: {
      id: row.id, name: row.name, enabled: row.enabled, endpoint: row.endpoint,
      api_key: key.value, clear_key: clear.value,
    } })
    rows.value = result.providers
    select(rows.value.find(p => p.id === result.id))
    message.value = '提供商已保存'
    if (refresh) {
      message.value = '正在获取模型…'
      rows.value = await api(url + '/' + result.id + '/models', { method: 'POST', timeoutMs: 110000 })
      select(rows.value.find(p => p.id === result.id))
      message.value = '模型列表已更新'
    }
  })
}
async function remove() {
  if (!confirm('删除此提供商后，使用它的项目需要重新选择。确定删除？')) return
  await run(async () => {
    rows.value = await api(url + '/' + draft.value!.id, { method: 'DELETE' })
    select(rows.value[0])
    message.value = '已删除提供商'
  })
}
onMounted(load)
</script>

<template>
  <section class="rounded-lg border p-4 space-y-3">
    <h3 class="font-semibold">图像标注 · 全局提供商</h3>
    <p class="text-sm text-muted-foreground">连接和模型列表供所有项目共享。每个项目在打标页单独选择模型和提示词。</p>
    <fieldset v-if="draft" class="space-y-3 min-w-0" :disabled="busy">
      <div class="flex gap-2 flex-wrap">
        <select class="input flex-1 min-w-0" aria-label="管理提供商" :value="draft.id" @change="select(rows.find(p => p.id === ($event.target as HTMLSelectElement).value))">
          <option v-if="!draft.id" value="">新建 OpenAI 兼容连接</option>
          <option v-for="p in rows" :key="p.id" :value="p.id">{{ p.name }} · {{ p.models.length }} 个模型{{ p.enabled ? '' : '（停用）' }}</option>
        </select>
        <button type="button" class="btn" @click="select()">新增 OpenAI 兼容</button>
      </div>
      <div class="flex gap-3 items-center">
        <input class="input flex-1 min-w-0" v-model="draft.name" maxlength="80" aria-label="提供商名称" placeholder="提供商名称" />
        <label><input type="checkbox" v-model="draft.enabled" /> 启用</label>
      </div>
      <template v-if="draft.kind === 'openai'">
        <input class="input w-full" v-model="draft.endpoint" aria-label="全局 API 基址" placeholder="http://localhost:1234/v1" />
        <input class="input w-full" v-model="key" type="password" autocomplete="new-password" aria-label="全局 API Key" :disabled="clear" :placeholder="draft.has_key ? '已保存，修改基址需重新填写 Key' : 'API Key（本地服务可留空）'" />
        <label v-if="draft.has_key"><input type="checkbox" v-model="clear" /> 清除已保存的 Key</label>
      </template>
      <p v-else class="text-sm text-muted-foreground">使用训练器所在机器的 {{ draft.kind }} 登录状态。首次使用请在该机器运行 <code>{{ draft.kind === 'agy' ? 'agy acp --login' : 'codex login' }}</code>。打标时图片和提示词会发送给所选服务。</p>
      <details v-if="draft.models.length">
        <summary class="cursor-pointer">可用模型（{{ draft.models.length }}）</summary>
        <p class="text-sm break-all max-h-40 overflow-auto">{{ draft.models.join(' · ') }}</p>
      </details>
      <div class="flex gap-2 flex-wrap">
        <button type="button" class="btn" @click="save(false)">保存提供商</button>
        <button type="button" class="btn" :disabled="!draft.enabled" @click="save(true)">保存并获取模型</button>
        <button v-if="draft.kind === 'openai' && draft.id" type="button" class="btn text-destructive" @click="remove">删除</button>
      </div>
    </fieldset>
    <button v-else-if="!busy" type="button" class="btn" @click="load">重新读取</button>
    <p v-if="message" role="status" class="text-sm">{{ message }}</p>
  </section>
</template>
