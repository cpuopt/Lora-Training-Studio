<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  buildResumeTree,
  buildResumeTreeRows,
  laneColor,
  laneX,
  type ResumeOption,
  type ResumeTreeRow,
} from './resume-tree'

const props = defineProps<{
  choices: ResumeOption[]
  selectedFile: string
  customPath?: string
  loading?: boolean
  loadError?: boolean
  disabled?: boolean
}>()

const emit = defineEmits<{
  select: [option: ResumeOption | null]
  refresh: []
}>()

const stateOnly = ref(false)
const expandedGroups = ref<Set<string>>(new Set())

const model = computed(() => buildResumeTree(props.choices))
const rows = computed(() =>
  buildResumeTreeRows(model.value, {
    selectedFile: props.selectedFile,
    stateOnly: stateOnly.value,
    expandedGroups: expandedGroups.value,
  }),
)

const selectedOption = computed(() =>
  props.choices.find(item => item.file === props.selectedFile) ?? null,
)
const selectedBranch = computed(() => {
  if (!selectedOption.value) return null
  return model.value.branches.find(b => b.nodes.some(n => n.file === selectedOption.value!.file)) ?? null
})

const hasCollapsedGroups = computed(() => rows.value.some(r => r.type === 'collapse'))

function toggleGroup(groupId: string) {
  const next = new Set(expandedGroups.value)
  if (next.has(groupId)) next.delete(groupId)
  else next.add(groupId)
  expandedGroups.value = next
}

function toggleExpandAll() {
  if (hasCollapsedGroups.value) {
    const next = new Set(expandedGroups.value)
    for (const r of rows.value) {
      if (r.type === 'collapse') next.add(r.groupId)
    }
    expandedGroups.value = next
  } else {
    expandedGroups.value = new Set()
  }
}

function pickNode(node: ResumeOption) {
  if (props.disabled) return
  emit('select', node)
}

function clearSelection() {
  if (props.disabled) return
  emit('select', null)
}

function forkCurvePath(row: Extract<ResumeTreeRow, { type: 'branch' }>): string {
  const px = laneX(row.parentLane ?? 0)
  const x = laneX(row.branch.lane)
  const h = row.height
  return `M ${px} 0 C ${px} ${(h * 0.55).toFixed(1)}, ${x} ${(h * 0.45).toFixed(1)}, ${x} ${h}`
}
</script>

<template>
  <div class="rt-root" :style="{ '--rt-rail-w': `${model.railWidth}px` }">
    <div class="rt-head">
      <span class="rt-title">续训起点</span>
      <div class="rt-tools">
        <button
          v-if="choices.length"
          type="button"
          class="rt-chip"
          :class="{ active: stateOnly }"
          :disabled="disabled || loading"
          :aria-pressed="stateOnly"
          @click="stateOnly = !stateOnly"
        >
          仅看完整状态 ({{ model.stateCount }})
        </button>
        <button
          v-if="choices.length && (hasCollapsedGroups || expandedGroups.size > 0)"
          type="button"
          class="rt-link"
          :disabled="disabled || loading"
          @click="toggleExpandAll"
        >
          {{ hasCollapsedGroups ? '展开全部轮次' : '折叠中间轮次' }}
        </button>
        <button
          type="button"
          class="rt-link"
          :disabled="loading"
          @click="emit('refresh')"
        >
          刷新列表
        </button>
      </div>
    </div>

    <div class="rt-summary">
      <div class="rt-summary-text">
        <template v-if="selectedOption">
          当前选中：<strong>{{ selectedBranch?.label || selectedOption.name }} / Ep {{ selectedOption.epoch }}</strong>
          <span>（{{ selectedOption.steps }} 步 · {{ selectedOption.state ? '完整状态' : '仅权重' }}）</span>
        </template>
        <template v-else-if="customPath">
          当前路径：<strong>{{ customPath }}</strong>
        </template>
        <template v-else>
          当前选中：<strong>不续训</strong>（从头开始训练）
        </template>
      </div>
      <button
        v-if="selectedOption || customPath"
        type="button"
        class="rt-clear"
        :disabled="disabled"
        @click="clearSelection"
      >
        不续训
      </button>
    </div>

    <p v-if="loading" class="rt-status">正在检查训练状态…</p>
    <p v-else-if="loadError" class="rt-status is-error" role="alert">无法读取续训列表，请刷新或手动指定路径。</p>
    <p v-else-if="!choices.length" class="rt-status">当前任务没有可选的续训模型。</p>
    <p v-else-if="!rows.length" class="rt-status">没有符合条件的完整状态检查点，可关闭“仅看完整状态”查看仅权重检查点。</p>

    <div v-else class="rt-box" role="tree" aria-label="检查点分支树">
      <template v-for="row in rows" :key="row.key">
        <!-- Branch header row -->
        <div v-if="row.type === 'branch'" class="rt-row rt-branch-row">
          <span class="rt-rail-cell">
            <svg class="rt-rail-svg" :viewBox="`0 0 ${model.railWidth} ${row.height}`" preserveAspectRatio="none">
              <line
                v-for="pl in row.passLanes"
                :key="pl"
                :x1="laneX(pl)"
                y1="0"
                :x2="laneX(pl)"
                :y2="row.height"
                :stroke="laneColor(pl)"
                stroke-width="2"
              />
              <path
                v-if="row.isForkCurve && row.parentLane !== null"
                :d="forkCurvePath(row)"
                fill="none"
                :stroke="laneColor(row.branch.lane)"
                stroke-width="2"
                :stroke-dasharray="row.forkMode === 'weights' ? '3 2.5' : undefined"
              />
              <template v-else>
                <circle :cx="laneX(row.branch.lane)" :cy="row.height / 2" r="3" :fill="laneColor(row.branch.lane)" />
                <line
                  :x1="laneX(row.branch.lane)"
                  :y1="row.height / 2"
                  :x2="laneX(row.branch.lane)"
                  :y2="row.height"
                  :stroke="laneColor(row.branch.lane)"
                  stroke-width="2"
                />
              </template>
            </svg>
          </span>
          <span class="rt-branch-body">
            <span class="rt-branch-name" :style="{ color: laneColor(row.branch.lane) }">{{ row.branch.label }}</span>
            <span v-if="row.branch.lr || row.branch.scheduler" class="rt-branch-meta">
              <template v-if="row.branch.lr">lr {{ row.branch.lr }}</template>
              <template v-if="row.branch.lr && row.branch.scheduler"> · </template>
              <template v-if="row.branch.scheduler">{{ row.branch.scheduler }}</template>
            </span>
            <span v-if="row.branch.forkText" class="rt-fork-tag">↳ {{ row.branch.forkText }}</span>
          </span>
        </div>

        <!-- Collapsed consecutive epochs row -->
        <button
          v-else-if="row.type === 'collapse'"
          type="button"
          class="rt-row rt-collapse-row"
          :disabled="disabled"
          @click="toggleGroup(row.groupId)"
        >
          <span class="rt-rail-cell">
            <svg class="rt-rail-svg" :viewBox="`0 0 ${model.railWidth} ${row.height}`" preserveAspectRatio="none">
              <line
                v-for="pl in row.passLanes"
                :key="pl"
                :x1="laneX(pl)"
                y1="0"
                :x2="laneX(pl)"
                :y2="row.height"
                :stroke="laneColor(pl)"
                stroke-width="2"
              />
              <line
                :x1="laneX(row.branch.lane)"
                y1="0"
                :x2="laneX(row.branch.lane)"
                :y2="row.height"
                :stroke="laneColor(row.branch.lane)"
                stroke-width="2"
                stroke-dasharray="2.5 3"
              />
            </svg>
          </span>
          <span class="rt-collapse-body">
            <span class="rt-collapse-pill">
              Ep {{ row.nodes[0]!.epoch }} – Ep {{ row.nodes[row.nodes.length - 1]!.epoch }} · 折叠 {{ row.nodes.length }} 轮（点击展开）
            </span>
          </span>
        </button>

        <!-- Checkpoint node row -->
        <button
          v-else
          type="button"
          class="rt-row rt-node-row"
          :class="{ selected: row.node.file === selectedFile }"
          role="treeitem"
          :aria-selected="row.node.file === selectedFile"
          :disabled="disabled"
          :data-resume-file="row.node.file"
          @click="pickNode(row.node)"
        >
          <span class="rt-rail-cell">
            <svg class="rt-rail-svg" :viewBox="`0 0 ${model.railWidth} ${row.height}`" preserveAspectRatio="none">
              <line
                v-for="pl in row.passLanes"
                :key="pl"
                :x1="laneX(pl)"
                y1="0"
                :x2="laneX(pl)"
                :y2="row.height"
                :stroke="laneColor(pl)"
                stroke-width="2"
              />
              <line
                v-if="row.connectTop"
                :x1="laneX(row.branch.lane)"
                y1="0"
                :x2="laneX(row.branch.lane)"
                :y2="row.height / 2"
                :stroke="laneColor(row.branch.lane)"
                stroke-width="2"
              />
              <line
                v-if="row.connectBottom"
                :x1="laneX(row.branch.lane)"
                :y1="row.height / 2"
                :x2="laneX(row.branch.lane)"
                :y2="row.height"
                :stroke="laneColor(row.branch.lane)"
                stroke-width="2"
              />
              <line
                v-else-if="row.forkOutChild"
                :x1="laneX(row.branch.lane)"
                :y1="row.height / 2"
                :x2="laneX(row.branch.lane)"
                :y2="row.height"
                :stroke="laneColor(row.forkOutChild.lane)"
                stroke-width="2"
                :stroke-dasharray="row.forkOutChild.forkMode === 'weights' ? '3 2.5' : undefined"
              />
              <circle
                v-if="row.node.file === selectedFile"
                :cx="laneX(row.branch.lane)"
                :cy="row.height / 2"
                r="8.5"
                fill="none"
                stroke="var(--primary)"
                stroke-width="1.5"
                opacity="0.6"
              />
              <circle
                :cx="laneX(row.branch.lane)"
                :cy="row.height / 2"
                :r="row.node.file === selectedFile ? 5.5 : 4.5"
                :fill="row.node.state ? laneColor(row.branch.lane) : 'var(--background)'"
                :stroke="laneColor(row.branch.lane)"
                stroke-width="2"
              />
            </svg>
          </span>
          <span class="rt-node-body">
            <span class="rt-node-left">
              <span class="rt-ep">Ep {{ row.node.epoch }}</span>
              <span class="rt-steps">{{ row.node.steps }} 步</span>
            </span>
            <span class="rt-tags">
              <span v-if="row.isForked" class="rt-badge is-fork">分叉点</span>
              <span class="rt-badge" :class="row.node.state ? 'is-state' : 'is-weights'">
                {{ row.node.state ? '完整状态' : '仅权重' }}
              </span>
            </span>
          </span>
        </button>
      </template>
    </div>

    <div v-if="choices.length" class="rt-legend">
      <span class="rt-legend-item"><span class="rt-dot-solid" /> 实心点：完整状态</span>
      <span class="rt-legend-item"><span class="rt-dot-hollow" /> 空心点：仅权重</span>
      <span class="rt-legend-item"><span class="rt-line-dash" /> 虚线分叉：仅权重/推断</span>
    </div>
  </div>
</template>

<style scoped>
.rt-root {
  --rt-rail-0: var(--primary);
  --rt-rail-1: var(--sb-ok-dot, #1d9d68);
  --rt-rail-2: var(--arch-kr2, #8f5b08);
  --rt-rail-3: var(--arch-mos, #7043b8);
  --rt-mono: "Cascadia Mono", Consolas, "JetBrains Mono", ui-monospace, monospace;
  display: grid;
  gap: 8px;
  min-width: 0;
}
.rt-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px;
}
.rt-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--foreground);
}
.rt-tools {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}
.rt-chip {
  border: 1px solid var(--border);
  background: var(--background);
  color: var(--muted-foreground);
  border-radius: 5px;
  padding: 2px 8px;
  font-size: 12px;
  line-height: 1.5;
}
.rt-chip.active {
  border-color: var(--sb-ok-dot, #1d9d68);
  background: color-mix(in srgb, var(--sb-ok-dot, #1d9d68) 14%, var(--card));
  color: var(--sb-ok-text, #147a50);
  font-weight: 600;
}
.rt-link {
  border: 0;
  background: transparent;
  color: var(--primary);
  font-size: 12px;
  padding: 2px 4px;
}
.rt-link:hover:not(:disabled) { text-decoration: underline; }

.rt-summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 7px 10px;
  border-radius: 7px;
  background: var(--muted);
  border: 1px solid var(--border);
  font-size: 12.5px;
}
.rt-summary-text {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.rt-summary-text strong {
  color: var(--primary);
  font-family: var(--rt-mono);
}
.rt-clear {
  flex-shrink: 0;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--muted-foreground);
  border-radius: 5px;
  padding: 2px 8px;
  font-size: 12px;
}
.rt-clear:hover:not(:disabled) {
  color: var(--foreground);
  border-color: var(--foreground);
}

.rt-status {
  margin: 0;
  font-size: 12.5px;
  color: var(--muted-foreground);
}
.rt-status.is-error {
  color: var(--destructive);
}

.rt-box {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--background);
  max-height: 360px;
  overflow-y: auto;
  padding: 5px 0;
}

.rt-row {
  display: grid;
  grid-template-columns: var(--rt-rail-w, 52px) minmax(0, 1fr);
  align-items: stretch;
  width: 100%;
  padding: 0 8px 0 4px;
  border: 0;
  background: transparent;
  color: inherit;
  text-align: left;
  font: inherit;
}
.rt-rail-cell {
  display: block;
  line-height: 0;
}
.rt-rail-svg {
  display: block;
  width: var(--rt-rail-w, 52px);
  height: 100%;
  overflow: visible;
}

.rt-branch-row {
  height: 30px;
}
.rt-branch-body {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
  padding: 0 6px;
}
.rt-branch-name {
  font-family: var(--rt-mono);
  font-size: 12px;
  font-weight: 650;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.rt-branch-meta {
  font-family: var(--rt-mono);
  font-size: 11.5px;
  color: var(--muted-foreground);
  white-space: nowrap;
}
.rt-fork-tag {
  margin-left: auto;
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 4px;
  background: var(--card);
  border: 1px solid var(--border);
  color: var(--muted-foreground);
  white-space: nowrap;
}

.rt-node-row {
  height: 38px;
}
.rt-node-row:hover:not(:disabled) .rt-node-body {
  background: color-mix(in srgb, var(--primary) 8%, var(--card));
}
.rt-node-row.selected .rt-node-body {
  background: var(--accent);
  border-color: var(--primary);
}
.rt-node-body {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin: 2px 0;
  padding: 0 9px;
  border-radius: 6px;
  border: 1px solid transparent;
  min-width: 0;
  transition: background 0.12s, border-color 0.12s;
}
.rt-node-left {
  display: flex;
  align-items: baseline;
  gap: 7px;
  min-width: 0;
}
.rt-ep {
  font-family: var(--rt-mono);
  font-size: 13.5px;
  font-weight: 650;
  color: var(--foreground);
  white-space: nowrap;
}
.rt-steps {
  font-family: var(--rt-mono);
  font-size: 12px;
  color: var(--muted-foreground);
  white-space: nowrap;
}
.rt-tags {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-shrink: 0;
}
.rt-badge {
  font-size: 11.5px;
  padding: 1px 6px;
  border-radius: 4px;
  white-space: nowrap;
}
.rt-badge.is-state {
  background: color-mix(in srgb, var(--sb-ok-dot, #1d9d68) 15%, var(--card));
  color: var(--sb-ok-text, #147a50);
  font-weight: 600;
}
.rt-badge.is-weights {
  background: var(--muted);
  color: var(--muted-foreground);
}
.rt-badge.is-fork {
  background: color-mix(in srgb, var(--arch-kr2, #8f5b08) 16%, var(--card));
  color: var(--arch-kr2, #8f5b08);
}

.rt-collapse-row {
  height: 32px;
}
.rt-collapse-body {
  display: flex;
  align-items: center;
  padding-left: 4px;
}
.rt-collapse-pill {
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 6px;
  border: 1px dashed var(--border);
  background: var(--card);
  font-size: 12px;
  color: var(--muted-foreground);
}
.rt-collapse-row:hover:not(:disabled) .rt-collapse-pill {
  border-color: var(--primary);
  color: var(--primary);
}

.rt-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 11.5px;
  color: var(--muted-foreground);
}
.rt-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.rt-dot-solid {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--sb-ok-dot, #1d9d68);
}
.rt-dot-hollow {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  border: 2px solid var(--muted-foreground);
  background: var(--background);
}
.rt-line-dash {
  width: 14px;
  height: 0;
  border-top: 2px dashed var(--muted-foreground);
}
</style>
