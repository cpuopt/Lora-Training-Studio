<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { ChevronLeft, ChevronRight, Columns2, Copy, Download, ExternalLink, Info, Maximize, Minus, Plus, Star, X } from '@lucide/vue'
import { Button } from '@/components/ui/button'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuGroup,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuShortcut,
  ContextMenuTrigger,
} from '@/components/ui/context-menu'
import type { Sample } from './gallery'

const props = withDefaults(defineProps<{
  image: Sample
  metadata: string
  index: number
  count: number
  rating?: number
}>(), {
  rating: 0,
})

const emit = defineEmits<{
  close: []
  navigate: [direction: string]
  switchToSplit: []
  rate: [value: number]
}>()

const dialog = ref<HTMLElement | null>(null)
const stage = ref<HTMLElement | null>(null)
const photo = ref<HTMLImageElement | null>(null)
const showInfo = ref(false)
const imageError = ref(false)
const copied = ref(false)
const copyNotice = ref('')
const size = reactive({ width: 0, height: 0 })
const view = reactive({ scale: 1, fit: 1, x: 0, y: 0 })
const pointers = new Map<number, { x: number; y: number }>()
const dragging = ref(false)

let drag: { x: number; y: number; panX: number; panY: number; onBackdrop: boolean } | null = null
let pinchDistance = 0
let observer: ResizeObserver | undefined
let previousFocus: HTMLElement | null = null
let previousOverflow = ''
let copyTimer: ReturnType<typeof setTimeout> | undefined
let noticeTimer: ReturnType<typeof setTimeout> | undefined
let disposed = false

const transform = computed(() => ({
  width: `${size.width}px`,
  height: `${size.height}px`,
  transform: `translate(${view.x - (size.width * view.scale) / 2}px,${view.y - (size.height * view.scale) / 2}px) scale(${view.scale})`,
}))

function fit() {
  if (!stage.value || !size.width || !size.height) return
  view.fit = Math.max(
    0.001,
    Math.min(
      Math.max(1, stage.value.clientWidth - 24) / size.width,
      Math.max(1, stage.value.clientHeight - 24) / size.height,
    ),
  )
  view.scale = view.fit
  view.x = 0
  view.y = 0
}

function imageLoaded() {
  if (!photo.value) return
  size.width = photo.value.naturalWidth
  size.height = photo.value.naturalHeight
  imageError.value = false
  fit()
}

function zoom(factor: number, x?: number, y?: number) {
  if (!stage.value || !size.width) return
  const previous = view.scale
  view.scale = Math.max(view.fit * 0.25, Math.min(Math.max(8, view.fit), view.scale * factor))
  const cx = (x ?? stage.value.clientWidth / 2) - stage.value.clientWidth / 2
  const cy = (y ?? stage.value.clientHeight / 2) - stage.value.clientHeight / 2
  view.x = cx - ((cx - view.x) * view.scale) / previous
  view.y = cy - ((cy - view.y) * view.scale) / previous
}

function wheel(event: WheelEvent) {
  const bounds = stage.value!.getBoundingClientRect()
  zoom(
    Math.exp(-Math.max(-120, Math.min(120, event.deltaY)) * 0.002),
    event.clientX - bounds.left,
    event.clientY - bounds.top,
  )
}

function isPointOutsideImage(clientX: number, clientY: number): boolean {
  if (!photo.value || !size.width || !size.height) return true
  const rect = photo.value.getBoundingClientRect()
  if (!rect.width || !rect.height) return true
  return clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom
}

function pointerDown(event: PointerEvent) {
  if (event.button !== 0) return
  pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
  stage.value?.setPointerCapture?.(event.pointerId)
  dragging.value = true
  if (pointers.size === 1) {
    drag = {
      x: event.clientX,
      y: event.clientY,
      panX: view.x,
      panY: view.y,
      onBackdrop: isPointOutsideImage(event.clientX, event.clientY),
    }
  }
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()]
    pinchDistance = Math.hypot(a!.x - b!.x, a!.y - b!.y)
  }
}

function pointerMove(event: PointerEvent) {
  if (!pointers.has(event.pointerId)) return
  pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()]
    const bounds = stage.value!.getBoundingClientRect()
    const distance = Math.hypot(a!.x - b!.x, a!.y - b!.y)
    if (pinchDistance > 0) {
      zoom(distance / pinchDistance, (a!.x + b!.x) / 2 - bounds.left, (a!.y + b!.y) / 2 - bounds.top)
    }
    pinchDistance = distance
  } else if (drag) {
    const dx = event.clientX - drag.x
    const dy = event.clientY - drag.y
    if (!drag.onBackdrop || Math.hypot(dx, dy) >= 5) {
      view.x = drag.panX + dx
      view.y = drag.panY + dy
    }
  }
}

function pointerEnd(event: PointerEvent) {
  const shouldCloseBackdrop =
    event.type === 'pointerup' &&
    pointers.size === 1 &&
    drag?.onBackdrop &&
    Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5

  pointers.delete(event.pointerId)
  pinchDistance = 0
  drag = null
  dragging.value = pointers.size > 0
  const remaining = [...pointers.values()][0]
  if (remaining) {
    drag = { x: remaining.x, y: remaining.y, panX: view.x, panY: view.y, onBackdrop: false }
  }
  if (shouldCloseBackdrop) emit('close')
}

function actualSize() {
  view.scale = 1
  view.x = 0
  view.y = 0
}

function navigate(direction: string) {
  emit('navigate', direction)
}

function keydown(event: KeyboardEvent) {
  if (event.key === 'Escape') {
    event.preventDefault()
    emit('close')
    return
  }
  if (event.target instanceof Element && event.target.closest('input,textarea,select,[contenteditable=true]')) return
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    event.preventDefault()
    navigate(event.key)
  } else if (event.key === '0') {
    event.preventDefault()
    fit()
  } else if (event.key === '+' || event.key === '=') {
    event.preventDefault()
    zoom(1.25)
  } else if (event.key === '-') {
    event.preventDefault()
    zoom(0.8)
  } else if (/^[1-5]$/.test(event.key) && !event.ctrlKey && !event.metaKey && !event.altKey) {
    event.preventDefault()
    emit('rate', Number(event.key))
  } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'c' && !window.getSelection()?.toString()) {
    event.preventDefault()
    void copyImage()
  } else if (event.key === 'Tab') {
    const controls = [
      ...(dialog.value?.querySelectorAll<HTMLElement>('button:not(:disabled),a[href]') || []),
    ].filter(el => el.getClientRects().length)
    const first = controls[0]
    const last = controls.at(-1)
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault()
      last?.focus()
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault()
      first?.focus()
    }
  }
}

function showNotice(message: string) {
  if (disposed) return
  copyNotice.value = message
  clearTimeout(noticeTimer)
  noticeTimer = setTimeout(() => {
    if (!disposed) copyNotice.value = ''
  }, 2200)
}

async function imageToPngBlob(): Promise<Blob> {
  const img = photo.value
  if (img && img.naturalWidth > 0 && img.naturalHeight > 0) {
    const canvas = document.createElement('canvas')
    canvas.width = img.naturalWidth
    canvas.height = img.naturalHeight
    const ctx = canvas.getContext('2d')
    if (ctx) {
      ctx.drawImage(img, 0, 0)
      const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'))
      if (blob) return blob
    }
  }
  const response = await fetch(props.image.path)
  if (!response.ok) throw new Error('fetch failed')
  return await response.blob()
}

async function copyImage() {
  try {
    if (typeof ClipboardItem === 'undefined' || !navigator.clipboard?.write) {
      throw new Error('Clipboard image API unavailable')
    }
    const blob = await imageToPngBlob()
    const mime = blob.type === 'image/png' ? 'image/png' : 'image/png'
    await navigator.clipboard.write([new ClipboardItem({ [mime]: blob })])
    showNotice('已复制图片到剪贴板')
  } catch {
    showNotice('复制图片失败（需要 HTTPS 或本地环境支持剪贴板权限）')
  }
}

async function copyMetadata() {
  try {
    await navigator.clipboard.writeText(props.metadata)
    if (!disposed) {
      copied.value = true
      clearTimeout(copyTimer)
      copyTimer = setTimeout(() => { copied.value = false }, 2000)
      showNotice('已复制生成参数')
    }
  } catch { /* Metadata remains selectable when clipboard access is unavailable. */ }
}

watch(() => props.image.path, async () => {
  imageError.value = false
  copied.value = false
  size.width = 0
  size.height = 0
  pointers.clear()
  drag = null
  pinchDistance = 0
  dragging.value = false
  await nextTick()
  if (photo.value?.complete && photo.value.naturalWidth) imageLoaded()
})

watch(showInfo, async () => {
  await nextTick()
  fit()
})

onMounted(() => {
  previousFocus = document.activeElement as HTMLElement
  previousOverflow = document.body.style.overflow
  document.body.style.overflow = 'hidden'
  dialog.value?.querySelector<HTMLElement>('button')?.focus()
  if (typeof ResizeObserver !== 'undefined' && stage.value) {
    observer = new ResizeObserver(fit)
    observer.observe(stage.value)
  }
  window.addEventListener('resize', fit)
  document.addEventListener('keydown', keydown)
  if (photo.value?.complete && photo.value.naturalWidth) imageLoaded()
})

onUnmounted(() => {
  disposed = true
  observer?.disconnect()
  clearTimeout(copyTimer)
  clearTimeout(noticeTimer)
  window.removeEventListener('resize', fit)
  document.removeEventListener('keydown', keydown)
  document.body.style.overflow = previousOverflow
  if (previousFocus?.isConnected) previousFocus.focus({ preventScroll: true })
})
</script>

<template>
  <Teleport to="body">
    <section
      ref="dialog"
      class="sample-lightbox"
      :class="{ 'no-info': !showInfo }"
      role="dialog"
      aria-modal="true"
      :aria-label="image.name"
    >
      <header class="viewer-header">
        <Button variant="ghost" size="icon-sm" class="viewer-close" aria-label="关闭详情" title="关闭 (Esc)" @click="emit('close')">
          <X />
        </Button>
        <span class="viewer-name" :title="image.name">{{ image.name }}</span>

        <div class="viewer-stars" role="group" aria-label="评分">
          <button
            v-for="star in 5"
            :key="star"
            type="button"
            class="star-btn"
            :class="{ active: rating >= star }"
            :aria-label="`${star} 星`"
            @click="emit('rate', rating === star ? 0 : star)"
          >
            <Star class="size-3.5" :fill="rating >= star ? 'currentColor' : 'none'" />
          </button>
        </div>

        <span class="viewer-spacer" />

        <Button variant="outline" size="icon-sm" aria-label="上一张" title="上一张 (←)" :disabled="index <= 0" @click="navigate('ArrowLeft')">
          <ChevronLeft />
        </Button>
        <span class="viewer-counter">{{ index + 1 }} / {{ count }}</span>
        <Button variant="outline" size="icon-sm" aria-label="下一张" title="下一张 (→)" :disabled="index >= count - 1" @click="navigate('ArrowRight')">
          <ChevronRight />
        </Button>

        <Button variant="outline" size="icon-sm" aria-label="切换至分栏共存预览" title="切换至分栏共存预览" @click="emit('switchToSplit')">
          <Columns2 />
        </Button>
        <Button as="a" variant="outline" size="icon-sm" :href="image.path" :download="image.name" aria-label="下载原图" title="下载原图">
          <Download />
        </Button>
        <Button
          :variant="showInfo ? 'secondary' : 'outline'"
          size="icon-sm"
          :aria-expanded="showInfo"
          aria-controls="sample-inspector"
          aria-label="图片参数"
          title="显示/隐藏图片参数"
          @click="showInfo = !showInfo"
        >
          <Info />
        </Button>
      </header>

      <div class="viewer-body">
        <div class="viewer-stage-wrap">
          <ContextMenu>
            <ContextMenuTrigger as-child>
              <div
                ref="stage"
                class="viewer-stage"
                :class="{ dragging }"
                :data-scale="view.scale"
                :data-pan="`${Math.round(view.x)},${Math.round(view.y)}`"
                aria-label="图片画布，点击半透明背景退出，可滚轮缩放和拖动"
                @wheel.stop.prevent="wheel"
                @pointerdown="pointerDown"
                @pointermove="pointerMove"
                @pointerup="pointerEnd"
                @pointercancel="pointerEnd"
                @lostpointercapture="pointerEnd"
                @dblclick="fit"
              >
                <img
                  :key="image.path"
                  ref="photo"
                  :src="image.path"
                  :alt="image.name"
                  :style="transform"
                  draggable="false"
                  @load="imageLoaded"
                  @error="imageError = true"
                />
                <p v-if="imageError" class="viewer-image-message" role="alert">图片加载失败，请关闭后刷新重试。</p>
                <p v-else-if="!size.width" class="viewer-image-message" role="status">正在加载图片…</p>
              </div>
            </ContextMenuTrigger>

            <ContextMenuContent class="z-[1100] w-52">
              <ContextMenuGroup>
                <ContextMenuItem @select="copyImage">
                  <Copy class="size-3.5" />
                  复制图片到剪贴板
                  <ContextMenuShortcut>Ctrl+C</ContextMenuShortcut>
                </ContextMenuItem>
                <ContextMenuItem as-child>
                  <a :href="image.path" target="_blank" rel="noopener noreferrer" class="flex items-center gap-2">
                    <ExternalLink class="size-3.5" />
                    在新标签页打开
                  </a>
                </ContextMenuItem>
                <ContextMenuItem as-child>
                  <a :href="image.path" :download="image.name" class="flex items-center gap-2">
                    <Download class="size-3.5" />
                    下载原图
                  </a>
                </ContextMenuItem>
                <ContextMenuItem v-if="metadata" @select="copyMetadata">
                  <Info class="size-3.5" />
                  复制生成参数
                </ContextMenuItem>
              </ContextMenuGroup>
              <ContextMenuSeparator />
              <ContextMenuGroup>
                <ContextMenuItem @select="fit">
                  <Maximize class="size-3.5" />
                  适应窗口
                  <ContextMenuShortcut>0</ContextMenuShortcut>
                </ContextMenuItem>
                <ContextMenuItem @select="actualSize">
                  1:1 实际尺寸
                </ContextMenuItem>
                <ContextMenuItem @select="emit('switchToSplit')">
                  <Columns2 class="size-3.5" />
                  切换至分栏共存预览
                </ContextMenuItem>
              </ContextMenuGroup>
            </ContextMenuContent>
          </ContextMenu>
          <span v-if="copyNotice" class="viewer-notice" role="status">{{ copyNotice }}</span>
          <span class="viewer-hint">点击背景退出 · 右键复制图片 · 滚轮缩放 · ←/→ 切换</span>
          <div class="viewer-zoom">
            <Button variant="outline" size="icon-sm" aria-label="缩小" @click="zoom(0.8)">
              <Minus />
            </Button>
            <output>{{ Math.round(view.scale * 100) }}%</output>
            <Button variant="outline" size="icon-sm" aria-label="放大" @click="zoom(1.25)">
              <Plus />
            </Button>
            <Button variant="outline" size="sm" @click="fit">适应窗口</Button>
            <Button variant="outline" size="sm" @click="actualSize">1:1</Button>
          </div>
        </div>

        <aside v-show="showInfo" id="sample-inspector" class="viewer-inspector" aria-label="图片参数">
          <h2>图片参数</h2>
          <h3>尺寸</h3>
          <p>{{ size.width && size.height ? `${size.width} × ${size.height}` : '—' }}</p>
          <h3>文件名</h3>
          <p class="viewer-file">{{ image.name }}</p>
          <h3>生成参数</h3>
          <pre v-if="metadata">{{ metadata }}</pre>
          <p v-else class="viewer-muted">此图片暂无生成参数。</p>
          <Button v-if="metadata" variant="outline" size="sm" class="viewer-copy" @click="copyMetadata">
            {{ copied ? '已复制' : '复制生成参数' }}
          </Button>
        </aside>
      </div>
    </section>
  </Teleport>
</template>

<style scoped>
.sample-lightbox {
  position: fixed;
  inset: 0;
  z-index: 1000;
  background: rgba(8, 12, 20, 0.78);
  backdrop-filter: blur(10px);
  color: #e0e7f2;
  display: grid;
  grid-template-rows: 46px minmax(0, 1fr);
  font-size: 14px;
  --viewer-line: rgba(43, 55, 76, 0.85);
  --viewer-panel: rgba(20, 28, 41, 0.88);
}
.viewer-header {
  display: flex;
  gap: 6px;
  align-items: center;
  padding: 0 12px;
  background: var(--viewer-panel);
  border-bottom: 1px solid var(--viewer-line);
  min-width: 0;
}
.viewer-name {
  font-size: 13px;
  font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  min-width: 0;
}
.viewer-stars {
  display: inline-flex;
  align-items: center;
  gap: 1px;
  margin-left: 6px;
}
.star-btn {
  padding: 2px;
  color: rgba(148, 163, 187, 0.5);
  transition: color 0.12s;
}
.star-btn:hover,
.star-btn.active {
  color: #f59e0b;
}
.viewer-spacer {
  flex: 1;
}
.viewer-counter {
  font-size: 12px;
  font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
  color: #a6b4c8;
  white-space: nowrap;
  padding: 0 4px;
}
.viewer-body {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 300px;
  min-height: 0;
}
.no-info .viewer-body {
  grid-template-columns: minmax(0, 1fr);
}
.viewer-stage-wrap {
  display: grid;
  grid-template-rows: minmax(0, 1fr) 44px;
  min-width: 0;
  min-height: 0;
  position: relative;
}
.viewer-stage {
  position: relative;
  min-width: 0;
  min-height: 0;
  overflow: hidden;
  touch-action: none;
  overscroll-behavior: contain;
  cursor: zoom-out;
  background: transparent;
}
.viewer-stage.dragging {
  cursor: grabbing;
}
.viewer-stage img {
  position: absolute;
  left: 50%;
  top: 50%;
  max-width: none;
  max-height: none;
  transform-origin: 0 0;
  user-select: none;
  pointer-events: none;
  will-change: transform;
  border-radius: 4px;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.55);
}
.viewer-notice {
  position: absolute;
  top: 14px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 10;
  font-size: 12px;
  padding: 5px 14px;
  border-radius: 999px;
  background: rgba(16, 24, 38, 0.92);
  border: 1px solid rgba(134, 170, 250, 0.5);
  color: #e0e7f2;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
  pointer-events: none;
  white-space: nowrap;
}
.viewer-hint {
  position: absolute;
  bottom: 54px;
  left: 50%;
  transform: translateX(-50%);
  font-size: 12px;
  pointer-events: none;
  padding: 4px 12px;
  border: 1px solid var(--viewer-line);
  border-radius: 999px;
  background: rgba(11, 16, 25, 0.78);
  color: #c0cbdb;
  white-space: nowrap;
}
.viewer-image-message {
  position: absolute;
  left: 0;
  right: 0;
  top: 45%;
  text-align: center;
  pointer-events: none;
}
.viewer-zoom {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  background: var(--viewer-panel);
  border-top: 1px solid var(--viewer-line);
}
.viewer-zoom output {
  min-width: 48px;
  text-align: center;
  font-size: 12px;
  font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}
.viewer-inspector {
  min-height: 0;
  overflow: auto;
  overscroll-behavior: contain;
  border-left: 1px solid var(--viewer-line);
  background: var(--viewer-panel);
  padding: 16px;
  line-height: 1.65;
}
.viewer-inspector h2 {
  font-size: 15px;
  margin: 0 0 14px;
}
.viewer-inspector h3 {
  font-size: 12px;
  font-weight: 500;
  color: #a6b4c8;
  margin: 14px 0 4px;
}
.viewer-inspector p {
  margin: 0;
  overflow-wrap: anywhere;
}
.viewer-inspector pre {
  font-family: inherit;
  font-size: 13px;
  line-height: 1.75;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  margin: 0;
}
.viewer-file {
  font: 12px/1.6 Consolas, monospace;
}
.viewer-muted {
  color: #a6b4c8;
}
.viewer-copy {
  width: 100%;
  margin-top: 14px;
}
@media (max-width: 900px) {
  .viewer-body {
    grid-template-columns: minmax(0, 1fr) 250px;
  }
  .viewer-inspector {
    padding: 12px;
  }
}
@media (max-width: 600px) and (orientation: portrait) {
  .viewer-name {
    display: none;
  }
  .viewer-body {
    display: flex;
    flex-direction: column;
  }
  .viewer-stage-wrap {
    flex: 1;
    min-height: 0;
  }
  .viewer-inspector {
    flex: 0 0 32%;
    border-left: 0;
    border-top: 1px solid var(--viewer-line);
    padding: 12px;
  }
}
</style>
