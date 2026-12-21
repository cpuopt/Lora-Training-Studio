<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { api } from '@/services/api'
import ToggleSwitch from '@/components/ui/ToggleSwitch.vue'
import SegmentedControl from '@/components/ui/SegmentedControl.vue'
import NumberStepper from '@/components/ui/NumberStepper.vue'
import { configAutosave } from './config-autosave'
import { extractPlaceholders, missingPlaceholders as findMissingPlaceholders, type PlaceholderEntry } from './placeholders'

const props = defineProps<{ directory?: string; project?: string; disabled?: boolean }>()
const settings = ref<any>(null), models = ref<string[]>([]), key = ref(''), clearKey = ref(false)
const busy = ref(false), message = ref(''), saveError = ref(''), loadError = ref('')
let loaded = false, applying = false, disposed = false
const preset = computed(() => settings.value?.prompts.find((p: any) => p.id === settings.value.prompt_id))
const missingTagsToken = computed(() => !!settings.value?.include_tags && !!preset.value && !String(preset.value.user_with_tags || '').includes('{tags}'))
const query = `?${new URLSearchParams({ ...(props.directory ? { directory: props.directory } : {}), ...(props.project ? { project: props.project } : {}) })}`
const settingsUrl = `/api/annotations/settings${query}`
const formatOptions = [
  { value: 'nl_caption', label: '自然语言' },
  { value: 'danbooru_tags', label: 'Danbooru 标签' },
  { value: 'both', label: 'Hybrid（描述 + 标签 JSON）' },
]
const provider = computed(() => settings.value?.providers?.find((p: any) => p.id === settings.value.provider_id && p.enabled))
const efforts = computed(() => provider.value?.efforts?.[settings.value.provider_model] || [])
const activeUserPrompt = computed(() => {
  if (!preset.value) return ''
  return settings.value?.include_tags === false ? (preset.value.user || '') : (preset.value.user_with_tags || '')
})
const detectedPlaceholders = computed<PlaceholderEntry[]>(() => {
  if (!preset.value) return []
  return extractPlaceholders(preset.value.system || '', activeUserPrompt.value)
})
const missingPlaceholders = computed<string[]>(() => {
  if (!preset.value) return []
  return findMissingPlaceholders(preset.value.system || '', activeUserPrompt.value, settings.value?.prompt_variables || {})
})
function placeholderValue(name: string) {
  return settings.value?.prompt_variables?.[name] ?? ''
}
function setPlaceholderValue(name: string, value: string) {
  if (!settings.value) return
  if (!settings.value.prompt_variables || typeof settings.value.prompt_variables !== 'object') {
    settings.value.prompt_variables = {}
  }
  settings.value.prompt_variables[name] = value
}
function placeholderLocations(item: PlaceholderEntry) {
  const parts: string[] = []
  if (item.systemCount) parts.push(`系统 ${item.systemCount} 处`)
  if (item.userCount) parts.push(`用户 ${item.userCount} 处`)
  return parts.join(' · ')
}
const summary = computed(() => ({
  model: settings.value?.provider_id ? settings.value.provider_model || '' : settings.value?.model || '',
  includeTags: !!settings.value?.include_tags,
  missingPlaceholders: missingPlaceholders.value,
}))

function payload() {
  const value = settings.value || {}
  return { provider_id: value.provider_id, provider_model: value.provider_model, effort: value.effort,
    endpoint: value.endpoint, model: value.model, prompts: value.prompts, prompt_id: value.prompt_id,
    prompt_variables: { ...(value.prompt_variables || {}) },
    include_tags: value.include_tags, max_tokens: value.max_tokens, timeout: value.timeout,
    available_models: [...models.value], api_key: key.value, clear_key: clearKey.value }
}
const autosave = configAutosave(async () => {
  const sent = payload()
  if (!disposed) { saveError.value = ''; message.value = '正在保存配置…' }
  const result = await api(settingsUrl, { method: 'PUT', body: sent })
  applying = true
  try {
    settings.value.has_key = result.has_key
    if (key.value === sent.api_key) key.value = ''
    if (clearKey.value === sent.clear_key) clearKey.value = false
  } finally { applying = false }
  if (!disposed) { saveError.value = ''; message.value = '配置已自动保存' }
}, (e: any) => {
  if (!disposed) {
    const msg = `配置尚未保存：${e?.message || String(e)}`
    saveError.value = msg
    message.value = msg
  }
})
watch(payload, () => { if (loaded && !applying) { saveError.value = ''; message.value = '配置待保存…'; autosave.changed() } }, { deep: true, flush: 'sync' })
async function load() {
  loadError.value = ''
  try {
    const value = await api(settingsUrl)
    if (disposed) return
    if (!Array.isArray(value?.prompts) || !value.prompts.length) throw Error('Captioner 设置响应无效')
    loaded = false
    settings.value = { provider_id: '', provider_model: '', effort: '', prompt_variables: {}, ...value }; models.value = value.available_models || []
    if (!settings.value.prompt_variables || typeof settings.value.prompt_variables !== 'object' || Array.isArray(settings.value.prompt_variables)) {
      settings.value.prompt_variables = {}
    }
    loaded = true; autosave.changed()
  } catch (e: any) { loadError.value = e.message }
}
async function save() {
  if (!settings.value) throw Error('Captioner 配置尚未读取，请重试')
  if (busy.value) throw Error('请等待 Captioner 配置操作完成')
  try {
    autosave.changed(); await autosave.flush()
    saveError.value = ''
    const now = new Date()
    const hh = String(now.getHours()).padStart(2, '0')
    const mm = String(now.getMinutes()).padStart(2, '0')
    const ss = String(now.getSeconds()).padStart(2, '0')
    message.value = `配置已保存 (${hh}:${mm}:${ss})`
    return settings.value
  } catch (e: any) {
    const msg = `配置尚未保存：${e?.message || String(e)}`
    saveError.value = msg
    message.value = msg
    throw e
  }
}
async function saveButton() { try { await save() } catch { /* surfaced via saveError */ } }
async function getModels() {
  busy.value = true; message.value = ''
  try {
    if (settings.value.provider_id) {
      settings.value.providers = await api('/api/annotations/providers/' + encodeURIComponent(settings.value.provider_id) + '/models',
        { method: 'POST', timeoutMs: 110000 })
      if (!provider.value?.models.includes(settings.value.provider_model)) settings.value.provider_model = provider.value?.models[0] || ''
      if (!efforts.value.includes(settings.value.effort)) settings.value.effort = ''
      message.value = '全局模型列表已更新'
      return
    }
    const result = await api(`/api/annotations/captioner-models${query}`, { method: 'POST', body: payload() })
    if (disposed) return
    if (!Array.isArray(result.models) || !result.models.length || result.models.some((id: unknown) => typeof id !== 'string')) throw Error('模型列表响应无效')
    models.value = result.models
    if (!models.value.includes(settings.value.model)) settings.value.model = models.value[0]
    message.value = `已获取 ${models.value.length} 个模型；请选择支持图片输入的模型`
  } catch (e: any) { message.value = e.message }
  finally { busy.value = false }
}
function addPrompt() {
  const id = `custom-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
  settings.value.prompts.push({ id, name: '新预设', system: '', user: 'Describe this image in English.', user_with_tags: 'Describe this image in English. Reference danbooru tags: {tags}', output_format: 'nl_caption' })
  settings.value.prompt_id = id
}
function removePrompt() {
  settings.value.prompts = settings.value.prompts.filter((p: any) => p.id !== settings.value.prompt_id)
  settings.value.prompt_id = settings.value.prompts[0].id
}
onMounted(load)
function pageHide() {
  if (loaded && autosave.dirty()) void fetch(settingsUrl, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload()), keepalive: true }).catch(() => {})
}
onMounted(() => window.addEventListener('pagehide', pageHide))
onBeforeUnmount(() => { disposed = true; window.removeEventListener('pagehide', pageHide); autosave.clearTimer(); void autosave.flush().catch(() => {}) })
defineExpose({ save, flush: autosave.flush, summary, missingPlaceholders })
</script>

<template>
  <section class="cc-root" aria-label="数据集 Captioner 配置">
    <p v-if="loadError" role="alert" class="cc-error">{{ loadError }} <button type="button" class="btn" @click="load">重新读取</button></p>
    <p v-if="message" role="status" class="cc-status">{{ message }}</p>
    <fieldset v-if="settings" :disabled="disabled || busy" class="cc-fieldset">
      <label class="cc-field">
        <span class="cc-label">打标提供商</span>
        <select class="input w-full" v-model="settings.provider_id" aria-label="打标提供商"
          @change="settings.provider_model = provider?.models[0] || ''; settings.effort = ''">
          <option value="">项目独立连接 · OpenAI 兼容</option>
          <option v-if="settings.provider_id && !provider" disabled :value="settings.provider_id">提供商已停用或删除</option>
          <option v-for="p in settings.providers?.filter((item: any) => item.enabled)" :key="p.id" :value="p.id">{{ p.name }} · 全局</option>
        </select>
      </label>
      <template v-if="settings.provider_id">
        <p class="cc-hint">在「设置 → 图像标注 · 全局提供商」管理连接。图片与提示词将发送给所选服务。</p>
        <div v-if="provider" class="cc-inline-row">
          <select class="input flex-1 min-w-0" aria-label="Captioner 模型" v-model="settings.provider_model" @change="settings.effort = ''">
            <option value="" disabled>请选择视觉模型</option>
            <option v-if="settings.provider_model && !provider.models.includes(settings.provider_model)" disabled :value="settings.provider_model">原模型不可用，请重新选择</option>
            <option v-for="model in provider.models" :key="model" :value="model">{{ model }}</option>
          </select>
          <button type="button" class="btn cc-btn-nowrap" @click="getModels">获取可用模型</button>
        </div>
        <label v-if="efforts.length" class="cc-field">
          <span class="cc-label">推理强度</span>
          <select v-model="settings.effort" class="input w-full" aria-label="推理强度">
            <option value="">模型默认</option>
            <option v-for="level in efforts" :key="level" :value="level">{{ level }}</option>
          </select>
        </label>
        <p v-if="provider && provider.kind !== 'openai'" class="cc-hint">CLI 每张图使用独立会话，并发数按 VLM 队列设置。并发越高，占用的系统资源越多。输出长度由模型控制。</p>
      </template>
      <template v-else>
      <div class="cc-row-2">
        <label class="cc-field">
          <span class="cc-label">API 基址</span>
          <input v-model="settings.endpoint" aria-label="API 基址" class="input w-full" placeholder="http://localhost:1234/v1" @input="models = []; settings.model = ''" />
        </label>
        <label class="cc-field">
          <span class="cc-label">API Key</span>
          <input v-model="key" aria-label="API Key" class="input w-full" type="password" autocomplete="new-password" :placeholder="settings.has_key ? '已保存；留空保留原值' : '本地服务可留空'" />
        </label>
      </div>

      <div class="cc-field">
        <span class="cc-label">模型</span>
        <div class="cc-inline-row">
          <select v-model="settings.model" aria-label="Captioner 模型" class="input flex-1 min-w-0">
            <option value="" disabled>先获取可用模型</option>
            <option v-if="settings.model && !models.includes(settings.model)" :value="settings.model">{{ settings.model }}（已保存）</option>
            <option v-for="id in models" :key="id" :value="id">{{ id }}</option>
          </select>
          <button type="button" class="btn cc-btn-nowrap" :disabled="!settings.endpoint.trim()" @click="getModels">获取可用模型</button>
        </div>
      </div>

      <div class="cc-field-row">
        <p class="cc-hint flex-1">Ollama：http://localhost:11434/v1；LM Studio：http://localhost:1234/v1。模型列表可能包含文本模型，请选择视觉模型。</p>
        <div class="cc-switch-pair">
          <span class="cc-label-muted">清除已保存的 API Key</span>
          <ToggleSwitch v-model="clearKey" aria-label="清除已保存的 API Key" :disabled="disabled || busy" />
        </div>
      </div>

      </template>
      <div class="cc-row-2">
        <div v-if="!settings.provider_id || provider?.kind === 'openai'" class="cc-field-row">
          <span class="cc-label">最大输出 Tokens</span>
          <NumberStepper v-model="settings.max_tokens" :min="32" :max="8192" :step="64" aria-label="最大输出 Tokens" :disabled="disabled || busy" />
        </div>
        <div class="cc-field-row">
          <span class="cc-label">请求超时（秒）</span>
          <NumberStepper v-model="settings.timeout" :min="10" :max="600" :step="10" aria-label="请求超时" :disabled="disabled || busy" />
        </div>
      </div>

      <div class="cc-divider" />

      <div class="cc-field-row">
        <div class="flex-1 min-w-0">
          <span class="cc-label">把 danbooru 标签作为上下文喂给 VLM</span>
          <p class="cc-hint">{{ settings.include_tags ? '使用带 {tags} 的用户提示词：同时运行 Booru 时用本次标签；仅运行 VLM 时读取已有 TXT 第 1 行。' : '使用普通用户提示词，不向 VLM 传入 danbooru 标签。' }} 两套文本分别保存，切换不会覆盖另一套。</p>
        </div>
        <ToggleSwitch v-model="settings.include_tags" aria-label="把 danbooru 标签作为上下文喂给 VLM" :disabled="disabled || busy" />
      </div>

      <div v-if="preset" class="cc-preset-block">
        <div class="cc-field-row">
          <span class="cc-label">输出格式</span>
          <SegmentedControl v-model="preset.output_format" :options="formatOptions" aria-label="预设输出格式" :disabled="disabled || busy" />
        </div>

        <div class="cc-field-row cc-wrap">
          <span class="cc-label">提示词预设</span>
          <div class="cc-inline-row">
            <select v-model="settings.prompt_id" aria-label="提示词预设" class="input cc-preset-select">
              <option v-for="p in settings.prompts" :key="p.id" :value="p.id">{{ p.name }}</option>
            </select>
            <button type="button" class="btn cc-btn-nowrap" @click="addPrompt">新增预设</button>
            <button type="button" class="btn cc-btn-nowrap" :disabled="settings.prompts.length < 2" @click="removePrompt">删除当前预设</button>
          </div>
        </div>

        <label class="cc-field">
          <span class="cc-label">预设名称</span>
          <input v-model="preset.name" aria-label="预设名称" class="input w-full" />
        </label>
        <label class="cc-field">
          <span class="cc-label">系统提示词</span>
          <textarea v-model="preset.system" aria-label="系统提示词" class="input w-full min-h-20" />
        </label>
        <label v-if="settings.include_tags" class="cc-field">
          <span class="cc-label">用户提示词（带标签上下文）</span>
          <textarea v-model="preset.user_with_tags" aria-label="用户提示词（带标签上下文）" class="input w-full min-h-24" :class="{ 'cc-ph-input-missing': missingTagsToken }" />
          <p v-if="missingTagsToken" role="alert" class="cc-error">带标签的用户提示词必须包含 <code>{tags}</code> 才能保存；如不需要喂入标签，请关闭上方「把 danbooru 标签作为上下文喂给 VLM」。</p>
        </label>
        <label v-else class="cc-field">
          <span class="cc-label">用户提示词（不带标签上下文）</span>
          <textarea v-model="preset.user" aria-label="用户提示词（不带标签上下文）" class="input w-full min-h-24" />
        </label>

        <section v-if="detectedPlaceholders.length" class="cc-placeholders" :class="{ 'is-missing': missingPlaceholders.length > 0 }" aria-label="占位符注入设置">
          <div class="cc-ph-head">
            <span class="cc-label">占位符注入设置</span>
            <span v-if="missingPlaceholders.length" class="cc-ph-badge warn" role="status">还有 {{ missingPlaceholders.length }} 项未填写</span>
            <span v-else class="cc-ph-badge ok" role="status">已全部填写</span>
          </div>
          <p class="cc-hint">实时检测到系统或用户提示词中的自定义 <code>{占位符}</code>。同名占位符只需填写一次，发给 VLM 前会一并替换（不修改原预设）。</p>
          <div class="cc-ph-list">
            <label v-for="item in detectedPlaceholders" :key="item.name" class="cc-ph-item">
              <div class="cc-ph-meta">
                <code class="cc-ph-token">{{ '{' + item.name + '}' }}</code>
                <span class="cc-label-muted">{{ placeholderLocations(item) }}</span>
              </div>
              <input
                :value="placeholderValue(item.name)"
                :aria-label="`占位符 ${item.name}`"
                class="input w-full"
                :class="{ 'cc-ph-input-missing': !placeholderValue(item.name).trim() }"
                :placeholder="`必填：输入 {${item.name}} 的替换内容`"
                @input="setPlaceholderValue(item.name, ($event.target as HTMLInputElement).value)"
              />
            </label>
          </div>
        </section>
      </div>

      <div class="cc-foot-row">
        <div class="cc-foot-meta flex-1 min-w-0">
          <p v-if="saveError" role="alert" class="cc-error">{{ saveError }}</p>
          <p v-else-if="message" role="status" class="cc-status">{{ message }}</p>
          <p class="cc-hint">{tags} 为 danbooru 标签，{filename} 为图片文件名；其他 {占位符} 会在上方实时检测并统一注入。API Key 不回传页面；运行时会向所填 API 发送图片。</p>
        </div>
        <button type="button" class="btn cc-btn-nowrap" @click="saveButton">立即保存 Captioner 配置</button>
      </div>
    </fieldset>
  </section>
</template>

<style scoped>
.cc-root { display: flex; flex-direction: column; gap: 10px; }
.cc-fieldset { display: flex; flex-direction: column; gap: 12px; border: 0; padding: 0; margin: 0; min-width: 0; }
.cc-row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.cc-field { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.cc-field-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; min-height: 32px; }
.cc-wrap { flex-wrap: wrap; }
.cc-inline-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.cc-switch-pair { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
.cc-label { font-size: 13px; font-weight: 500; }
.cc-label-muted { font-size: 12px; color: var(--muted-foreground); }
.cc-hint { font-size: 12px; color: var(--muted-foreground); margin: 0; line-height: 1.45; }
.cc-status { font-size: 12px; color: var(--muted-foreground); margin: 0; }
.cc-error { font-size: 13px; color: var(--destructive); margin: 0; display: flex; align-items: center; gap: 8px; }
.cc-divider { height: 1px; background: var(--border); }
.cc-preset-block { display: flex; flex-direction: column; gap: 11px; }
.cc-preset-select { width: auto; min-width: 140px; }
.cc-btn-nowrap { white-space: nowrap; flex-shrink: 0; }
.cc-foot-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.cc-foot-meta { display: flex; flex-direction: column; gap: 4px; }
.cc-placeholders { display: flex; flex-direction: column; gap: 8px; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: color-mix(in srgb, var(--muted) 45%, transparent); }
.cc-placeholders.is-missing { border-color: color-mix(in srgb, var(--destructive) 55%, var(--border)); background: color-mix(in srgb, var(--destructive) 6%, transparent); }
.cc-ph-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.cc-ph-badge { font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }
.cc-ph-badge.warn { color: var(--destructive); background: color-mix(in srgb, var(--destructive) 14%, transparent); }
.cc-ph-badge.ok { color: #15803d; background: color-mix(in srgb, #16a34a 14%, transparent); }
.cc-ph-list { display: flex; flex-direction: column; gap: 8px; }
.cc-ph-item { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.cc-ph-meta { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.cc-ph-token { font-size: 12px; font-weight: 600; padding: 1px 6px; border-radius: 4px; background: color-mix(in srgb, var(--foreground) 8%, transparent); }
.cc-ph-input-missing { border-color: color-mix(in srgb, var(--destructive) 70%, var(--border)); }
@media (max-width: 600px) { .cc-row-2 { grid-template-columns: 1fr; } }
</style>
