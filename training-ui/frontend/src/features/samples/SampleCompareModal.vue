<script setup lang="ts">
import { computed, onMounted, onUnmounted, reactive } from 'vue'
import { Maximize2, Minus, Plus, RotateCcw, Star, X } from '@lucide/vue'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import type { Sample } from './gallery'

const props = defineProps<{
  images: Sample[]
  ratings: Record<string, number>
  groupLabelOf: (image: Sample) => string
  epochLabelOf: (image: Sample) => string
}>()

const emit = defineEmits<{
  close: []
  openLightbox: [image: Sample]
  removeFromCompare: [path: string]
  rate: [path: string, value: number]
}>()

const zoom = reactive({ scale: 1, x: 0, y: 0 })
let drag: { x: number; y: number; panX: number; panY: number } | null = null
let previousOverflow = ''

const gridClass = computed(() => {
  const n = props.images.length
  if (n <= 2) return 'grid-cols-1 md:grid-cols-2'
  if (n === 3) return 'grid-cols-1 md:grid-cols-3'
  return 'grid-cols-1 md:grid-cols-2 xl:grid-cols-4'
})

const imgStyle = computed(() => ({
  transform: `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.scale})`,
}))

function stepZoom(factor: number) {
  zoom.scale = Math.max(0.5, Math.min(6, Number((zoom.scale * factor).toFixed(3))))
}

function resetZoom() {
  zoom.scale = 1
  zoom.x = 0
  zoom.y = 0
}

function onWheel(event: WheelEvent) {
  const factor = Math.exp(-Math.max(-120, Math.min(120, event.deltaY)) * 0.002)
  stepZoom(factor)
}

function onPointerDown(event: PointerEvent) {
  if (event.button !== 0) return
  ;(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId)
  drag = { x: event.clientX, y: event.clientY, panX: zoom.x, panY: zoom.y }
}

function onPointerMove(event: PointerEvent) {
  if (!drag) return
  zoom.x = drag.panX + (event.clientX - drag.x)
  zoom.y = drag.panY + (event.clientY - drag.y)
}

function onPointerEnd() {
  drag = null
}

function onKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') {
    event.preventDefault()
    emit('close')
  } else if (event.key === '+' || event.key === '=') {
    event.preventDefault()
    stepZoom(1.2)
  } else if (event.key === '-') {
    event.preventDefault()
    stepZoom(0.83)
  } else if (event.key === '0') {
    event.preventDefault()
    resetZoom()
  }
}

onMounted(() => {
  previousOverflow = document.body.style.overflow
  document.body.style.overflow = 'hidden'
  document.addEventListener('keydown', onKeydown)
})

onUnmounted(() => {
  document.body.style.overflow = previousOverflow
  document.removeEventListener('keydown', onKeydown)
})
</script>

<template>
  <Teleport to="body">
    <section
      class="sample-compare-modal fixed inset-0 z-[1050] flex flex-col bg-background/85 backdrop-blur-md text-foreground"
      role="dialog"
      aria-modal="true"
      aria-label="多图对比"
      @click.self="emit('close')"
    >
      <header class="flex items-center gap-2 border-b border-border bg-card/90 px-4 py-2">
        <Badge variant="secondary">多图对比</Badge>
        <span class="text-xs text-muted-foreground">已对比 {{ images.length }} 张 · 滚轮/拖动同步缩放平移</span>
        <div class="ml-auto flex items-center gap-1.5">
          <Button variant="outline" size="icon-sm" aria-label="缩小" @click="stepZoom(0.83)">
            <Minus />
          </Button>
          <span class="min-w-11 text-center font-mono text-xs tabular-nums">{{ Math.round(zoom.scale * 100) }}%</span>
          <Button variant="outline" size="icon-sm" aria-label="放大" @click="stepZoom(1.2)">
            <Plus />
          </Button>
          <Button variant="outline" size="sm" @click="resetZoom">
            <RotateCcw />
            重置
          </Button>
          <Button variant="ghost" size="icon-sm" aria-label="关闭多图对比" title="退出对比 (Esc)" @click="emit('close')">
            <X />
          </Button>
        </div>
      </header>

      <div class="grid min-h-0 flex-1 gap-3 p-3" :class="gridClass" @click.self="emit('close')">
        <article
          v-for="image in images"
          :key="image.path"
          class="flex min-h-0 flex-col overflow-hidden rounded-lg border border-border bg-card"
        >
          <div class="flex items-center gap-2 border-b border-border px-2.5 py-1.5">
            <Badge variant="outline" class="font-mono text-[11px]">{{ groupLabelOf(image) }} · {{ epochLabelOf(image) }}</Badge>
            <span class="min-w-0 flex-1 truncate font-mono text-xs text-muted-foreground" :title="image.name">{{ image.name }}</span>
            <Button variant="ghost" size="icon-sm" aria-label="单图全屏预览" title="单图全屏预览" @click="emit('openLightbox', image)">
              <Maximize2 />
            </Button>
            <Button
              v-if="images.length > 2"
              variant="ghost"
              size="icon-sm"
              aria-label="移出对比"
              title="移出对比"
              @click="emit('removeFromCompare', image.path)"
            >
              <X />
            </Button>
          </div>

          <div
            class="relative flex min-h-0 flex-1 cursor-grab items-center justify-center overflow-hidden bg-background/70 p-2 active:cursor-grabbing"
            @wheel.stop.prevent="onWheel"
            @pointerdown="onPointerDown"
            @pointermove="onPointerMove"
            @pointerup="onPointerEnd"
            @pointercancel="onPointerEnd"
            @dblclick="resetZoom"
          >
            <img
              :src="image.path"
              :alt="image.name"
              :style="imgStyle"
              draggable="false"
              class="max-h-full max-w-full select-none object-contain transition-transform duration-75"
            />
          </div>

          <div class="flex items-center justify-between border-t border-border px-2.5 py-1.5 text-xs">
            <div class="flex items-center gap-0.5" role="group" :aria-label="`${image.name} 评分`">
              <button
                v-for="star in 5"
                :key="star"
                type="button"
                class="p-0.5 text-muted-foreground/50 transition-colors hover:text-amber-400"
                :class="{ 'text-amber-400': (ratings[image.path] || 0) >= star }"
                :aria-label="`${star} 星`"
                @click="emit('rate', image.path, (ratings[image.path] || 0) === star ? 0 : star)"
              >
                <Star class="size-3.5" :fill="(ratings[image.path] || 0) >= star ? 'currentColor' : 'none'" />
              </button>
            </div>
            <span class="font-mono text-[11px] text-muted-foreground">双击重置视角</span>
          </div>
        </article>
      </div>
    </section>
  </Teleport>
</template>
