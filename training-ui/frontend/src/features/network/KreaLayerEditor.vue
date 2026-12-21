<script setup lang="ts">
import { computed, ref } from 'vue'
import { Krea2 } from '@/domain/training'

type Layer = { name: string, type: string, block: string }
type Capacity = 'rank' | 'alpha'
const props = defineProps<{ network: Record<string, any>, disabled: boolean }>()
const layers: Layer[] = Krea2.layerInventory()
const presets = [
  ['full', '全部线性层'],
  ['attn-mlp', '注意力 + MLP（含文本融合）'],
  ['attn-only', '仅注意力（含文本融合）'],
  ['blocks', '仅主干 Blocks'],
]
const n = computed(() => props.network)
const preset = computed(() => n.value.layer_preset || 'full')
const selected = computed(() => new Set<string>(preset.value === 'custom'
  ? n.value.layer_selection || [] : Krea2.layerPreset(preset.value)))
const manualToken = (token: string) => /^\s*(include_patterns|exclude_patterns)\s*=/.test(token)
const manual = computed(() => n.value.network_args?.some(manualToken))
const hasOverrides = computed(() => !!Object.keys(n.value.layer_overrides || {}).length)
const mode = ref('type')
const search = ref('')
const visible = computed(() => {
  const q = search.value.trim().toLowerCase()
  // A main block path also occurs inside txtfusion.layerwise_blocks and refiner_blocks.
  if (mode.value === 'layer' && q.startsWith('blocks.')) return layers.filter(l => l.name.startsWith(q))
  return layers.filter(l => (mode.value === 'type' ? l.type : l.name).toLowerCase().includes(q))
})
const groups = computed(() => {
  const map = new Map<string, Layer[]>()
  for (const layer of visible.value) {
    const key = mode.value === 'type' ? layer.type : layer.block
    if (!map.has(key)) map.set(key, [])
    map.get(key)!.push(layer)
  }
  return [...map].map(([title, items]) => ({ title, items }))
})
function count(rows: Layer[]) {
  return rows.filter(l => selected.value.has(l.name)).length
}
function saveOverrides(values: Record<string, unknown>) {
  if (Object.keys(values).length) n.value.layer_overrides = values
  else delete n.value.layer_overrides
}
function choose(key: string, selection: Set<string>) {
  if (key === 'full') delete n.value.layer_preset
  else n.value.layer_preset = key
  if (key === 'custom') n.value.layer_selection = layers.filter(l => selection.has(l.name)).map(l => l.name)
  else delete n.value.layer_selection
  if (hasOverrides.value) saveOverrides(Object.fromEntries(
    Object.entries(n.value.layer_overrides).filter(([name]) => selection.has(name))))
}
function changePreset(event: Event) {
  const key = (event.target as HTMLSelectElement).value
  choose(key, new Set(Krea2.layerPreset(key)))
}
function toggle(items: Layer[], on: boolean) {
  const next = new Set(selected.value)
  for (const l of items) {
    if (on) next.add(l.name)
    else next.delete(l.name)
  }
  choose('custom', next)
}
function capacity(items: Layer[], key: Capacity, effective: boolean) {
  const values = new Set(items.filter(l => selected.value.has(l.name)).map(l => {
    const ov = n.value.layer_overrides?.[l.name]
    if (!effective) return ov?.[key]
    return key === 'alpha' ? ov?.alpha ?? ov?.rank ?? n.value.network_alpha : ov?.rank ?? n.value.network_dim
  }))
  if (values.size > 1) return effective ? '混合' : ''
  return values.values().next().value ?? ''
}
function edit(items: Layer[], key: Capacity, event: Event) {
  const input = event.target as HTMLInputElement
  if (!input.checkValidity()) {
    input.reportValidity()
    input.value = String(capacity(items, key, false))
    return
  }
  const next = { ...n.value.layer_overrides }
  for (const {name} of items) {
    if (!selected.value.has(name)) continue
    const ov = { ...next[name] }
    if (input.value === '') delete ov[key]
    else ov[key] = input.valueAsNumber
    if (Object.keys(ov).length) next[name] = ov
    else delete next[name]
  }
  saveOverrides(next)
}
function clearVisual() {
  delete n.value.layer_preset
  delete n.value.layer_selection
  delete n.value.layer_overrides
}
</script>

<template>
  <section class="k2" aria-label="Krea 2 LoRA 训练层">
    <div class="bar">
      <strong>LoRA 训练层</strong>
      <template v-if="!manual">
        <label>训练层预设
          <select :value="preset" :disabled="disabled" @change="changePreset">
            <option v-for="[key, text] in presets" :key="key" :value="key">{{ text }} · {{ key }}</option>
            <option v-if="preset === 'custom'" value="custom">自定义</option>
          </select>
        </label>
        <span role="status">{{ selected.size }} / {{ layers.length }} 层参与训练</span>
        <button type="button" :disabled="disabled" @click="clearVisual">恢复全层与全局参数</button>
      </template>
    </div>
    <div v-if="manual" class="bar">
      <p>自由参数中已有 include_patterns 或 exclude_patterns。手动过滤与图形选层不能同时使用。</p>
      <button type="button" :disabled="disabled" @click="n.network_args = n.network_args.filter((x: string) => !manualToken(x))">清除手动过滤，使用图形选层</button>
      <button v-if="preset !== 'full' || hasOverrides" type="button" :disabled="disabled" @click="clearVisual">清除图形选层，保留手动过滤</button>
    </div>
    <template v-else>
      <p v-if="!selected.size" role="alert">请至少选择一个训练层。</p>
      <p v-if="preset !== 'full' || hasOverrides" class="warn">续训时训练层与 Rank 需和来源一致。旧全层模型不能直接按不同层结构续训。</p>
      <details>
        <summary>高级分层设置 · 训练开关、Rank 与 Alpha</summary>
        <div class="bar">
          <label>配置模式
            <select v-model="mode" @change="search = ''">
              <option value="type">按层类型</option>
              <option value="layer">按单个层</option>
            </select>
          </label>
          <input v-model="search" type="search" aria-label="搜索训练层" :placeholder="mode === 'type' ? '搜索类型，如 mlp.down' : '搜索层名，如 blocks.27.'" />
          <span>{{ visible.length }} 层匹配</span>
          <button type="button" :disabled="disabled || !visible.length" @click="toggle(visible, true)">全选当前结果</button>
          <button type="button" :disabled="disabled || !visible.length" @click="toggle(visible, false)">取消当前结果</button>
        </div>
        <p>留空继承全局设置。单独设置 Rank 时，Alpha 默认跟随 Rank。批量编辑仅作用于已选层，取消勾选会清除该层覆盖值。</p>
        <div class="list">
          <p v-if="!groups.length">没有匹配的训练层。</p>
          <template v-for="{ title, items } in groups" :key="mode + title">
            <label v-if="mode === 'layer'" class="group">
              <input type="checkbox" :disabled="disabled" :checked="count(items) === items.length"
                :indeterminate="count(items) > 0 && count(items) < items.length" @change="toggle(items, count(items) !== items.length)" />
              {{ title === 'projections' ? '独立投影层' : title }} · {{ count(items) }}/{{ items.length }}
            </label>
            <div v-for="row in mode === 'type' ? [items] : items.map(l => [l])" :key="row[0].name" class="row">
              <label>
                <input type="checkbox" :aria-label="(mode === 'type' ? title : row[0].name) + ' 训练'" :disabled="disabled"
                  :checked="count(row) === row.length" :indeterminate="count(row) > 0 && count(row) < row.length"
                  @change="toggle(row, count(row) !== row.length)" />
                <code>{{ mode === 'type' ? title : row[0].name }}</code>
                <span v-if="mode === 'type'">{{ count(row) }}/{{ row.length }}</span>
              </label>
              <label v-for="key in (['rank', 'alpha'] as const)" :key="key">
                {{ key }}
                <input type="number" :aria-label="(mode === 'type' ? title : row[0].name) + ' ' + key"
                  :min="key === 'rank' ? 1 : Number.EPSILON" :max="key === 'rank' ? 4096 : undefined" :step="key === 'rank' ? 1 : 'any'"
                  :value="capacity(row, key, false)" :placeholder="String(capacity(row, key, true))"
                  :disabled="disabled || !count(row)" @change="edit(row, key, $event)" />
              </label>
            </div>
          </template>
        </div>
      </details>
    </template>
  </section>
</template>

<style scoped>
.k2 { border-block:1px solid var(--nt-hairline); padding:14px 0; font-size:13px; min-width:0 }
.bar,.row,.group,label { display:flex; align-items:center; gap:8px; flex-wrap:wrap }
.bar,.row { padding:6px 0; gap:12px }
span,p { color:var(--muted-foreground) }
p,summary { margin:8px 0 }
summary,button { cursor:pointer }
button,input:not([type=checkbox]),select { border:1px solid var(--border); border-radius:6px; background:var(--background); padding:6px 9px; max-width:100% }
button:hover:not(:disabled) { background:var(--nt-surface-strong) }
:disabled { opacity:.55; cursor:not-allowed }
.list { overflow:auto; max-height:410px; border-top:1px solid var(--nt-hairline) }
.row { border-bottom:1px solid var(--nt-hairline-soft) }
.row label:first-child { flex:1 1 260px }
.group { padding:8px; background:var(--nt-surface-strong); font-weight:600 }
input[type=number] { width:82px }
code { font-family:var(--nt-mono); overflow-wrap:anywhere }
.warn,[role=alert] { color:var(--nt-warn) }
</style>
