<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { ChevronDown } from '@lucide/vue'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Input } from '@/components/ui/input'
import { Separator } from '@/components/ui/separator'
import { api } from '@/services/api'

type Provider = {
  id: string
  kind: 'agy' | 'codex' | 'openai'
  name: string
  enabled: boolean
  endpoint?: string
  has_key?: boolean
  models: string[]
}

const url = '/api/annotations/providers'
const rows = ref<Provider[]>([])
const draft = ref<Provider>()
const busy = ref(false)
const message = ref('')
const key = ref('')
const clear = ref(false)
const modelsOpen = ref(false)

function select(row?: Provider) {
  draft.value = row ? { ...row } : { id: '', kind: 'openai', name: '', endpoint: '', enabled: true, models: [] }
  key.value = ''
  clear.value = false
  message.value = ''
}

async function run(task: () => Promise<void>) {
  busy.value = true
  message.value = ''
  try {
    await task()
  } catch (e: any) {
    message.value = e.message
  } finally {
    busy.value = false
  }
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
    const result = await api(url, {
      method: 'PUT',
      body: {
        id: row.id,
        name: row.name,
        enabled: row.enabled,
        endpoint: row.endpoint,
        api_key: key.value,
        clear_key: clear.value,
      },
    })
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
  <section class="flex max-w-4xl flex-col gap-4" aria-label="图像标注全局提供商">
    <Card class="gap-4 py-4">
      <CardHeader class="px-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex flex-col gap-1">
            <CardTitle class="text-sm">图像标注 · 全局提供商</CardTitle>
            <CardDescription class="text-xs">
              连接和模型列表供所有项目共享。每个项目在打标页单独选择模型和提示词。
            </CardDescription>
          </div>
          <Badge variant="secondary">{{ rows.length }} 个连接</Badge>
        </div>
      </CardHeader>

      <CardContent class="flex flex-col gap-4 px-4">
        <fieldset v-if="draft" class="m-0 flex min-w-0 flex-col gap-3 border-0 p-0" :disabled="busy">
          <div class="st-kv-list">
            <div class="st-kv-row">
              <label class="st-kv-label" for="provider-select">管理提供商</label>
              <div class="st-kv-control">
                <div class="flex flex-wrap gap-2">
                  <select
                    id="provider-select"
                    class="st-select min-w-0 flex-1"
                    aria-label="管理提供商"
                    :value="draft.id"
                    @change="select(rows.find(p => p.id === ($event.target as HTMLSelectElement).value))"
                  >
                    <option v-if="!draft.id" value="">新建 OpenAI 兼容连接</option>
                    <option v-for="p in rows" :key="p.id" :value="p.id">
                      {{ p.name }} · {{ p.models.length }} 个模型{{ p.enabled ? '' : '（停用）' }}
                    </option>
                  </select>
                  <Button type="button" size="sm" variant="outline" @click="select()">新增 OpenAI 兼容</Button>
                </div>
              </div>
            </div>

            <div class="st-kv-row">
              <label class="st-kv-label" for="provider-name">提供商名称</label>
              <div class="st-kv-control">
                <div class="flex flex-wrap items-center gap-3">
                  <Input
                    id="provider-name"
                    v-model="draft.name"
                    class="min-w-0 flex-1"
                    maxlength="80"
                    aria-label="提供商名称"
                    placeholder="提供商名称"
                  />
                  <label class="inline-flex items-center gap-2 text-xs text-foreground">
                    <input v-model="draft.enabled" type="checkbox" />
                    启用
                  </label>
                </div>
              </div>
            </div>

            <template v-if="draft.kind === 'openai'">
              <div class="st-kv-row">
                <label class="st-kv-label" for="provider-endpoint">全局 API 基址</label>
                <div class="st-kv-control">
                  <Input
                    id="provider-endpoint"
                    v-model="draft.endpoint"
                    class="font-mono text-xs"
                    aria-label="全局 API 基址"
                    placeholder="http://localhost:1234/v1"
                  />
                </div>
              </div>

              <div class="st-kv-row">
                <label class="st-kv-label" for="provider-key">全局 API Key</label>
                <div class="st-kv-control">
                  <Input
                    id="provider-key"
                    v-model="key"
                    class="font-mono text-xs"
                    type="password"
                    autocomplete="new-password"
                    aria-label="全局 API Key"
                    :disabled="clear"
                    :placeholder="draft.has_key ? '已保存，修改基址需重新填写 Key' : 'API Key（本地服务可留空）'"
                  />
                  <label v-if="draft.has_key" class="inline-flex items-center gap-2 text-xs text-muted-foreground">
                    <input v-model="clear" type="checkbox" />
                    清除已保存的 Key
                  </label>
                </div>
              </div>
            </template>

            <div v-else class="st-kv-row">
              <span class="st-kv-label">本机登录说明</span>
              <div class="st-kv-control">
                <p class="m-0 text-xs text-muted-foreground">
                  使用训练器所在机器的 {{ draft.kind }} 登录状态。首次使用请在该机器运行
                  <code class="rounded bg-muted px-1 py-0.5 font-mono text-foreground">{{ draft.kind === 'agy' ? 'agy acp --login' : 'codex login' }}</code>。打标时图片和提示词会发送给所选服务。
                </p>
              </div>
            </div>
          </div>

          <Collapsible v-if="draft.models.length" v-model:open="modelsOpen" class="rounded-md border bg-muted/30 px-3 py-2">
            <CollapsibleTrigger as-child>
              <button type="button" class="flex w-full items-center justify-between text-xs font-medium text-foreground">
                <span>可用模型（{{ draft.models.length }}）</span>
                <ChevronDown class="size-3.5 text-muted-foreground transition-transform" :class="{ 'rotate-180': modelsOpen }" />
              </button>
            </CollapsibleTrigger>
            <CollapsibleContent v-show="modelsOpen" force-mount class="pt-2">
              <p class="m-0 max-h-40 overflow-auto break-all font-mono text-xs text-muted-foreground">
                {{ draft.models.join(' · ') }}
              </p>
            </CollapsibleContent>
          </Collapsible>

          <Separator />

          <div class="flex flex-wrap gap-2">
            <Button type="button" size="sm" @click="save(false)">保存提供商</Button>
            <Button type="button" size="sm" variant="secondary" :disabled="!draft.enabled" @click="save(true)">保存并获取模型</Button>
            <Button v-if="draft.kind === 'openai' && draft.id" type="button" size="sm" variant="destructive" @click="remove">删除</Button>
          </div>
        </fieldset>

        <div v-else-if="!busy">
          <Button type="button" size="sm" variant="outline" @click="load">重新读取</Button>
        </div>

        <p v-if="message" role="status" class="m-0 text-sm text-foreground">{{ message }}</p>
      </CardContent>
    </Card>
  </section>
</template>
