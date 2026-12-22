<script setup lang="ts">
import { computed, nextTick, onActivated, onDeactivated, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import {
  Columns2,
  Copy,
  Download,
  GitCompare,
  LayoutGrid,
  List,
  Maximize2,
  Minus,
  Plus,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Star,
  Trash2,
  X,
  ZoomIn,
} from '@lucide/vue'
import { useEditorStore } from '@/stores/editor'
import { api, jobUrl } from '@/services/api'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuGroup,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuShortcut,
  ContextMenuSub,
  ContextMenuSubContent,
  ContextMenuSubTrigger,
  ContextMenuTrigger,
} from '@/components/ui/context-menu'
import { Input } from '@/components/ui/input'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Separator } from '@/components/ui/separator'
import { Slider } from '@/components/ui/slider'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { groupSamples, moveSamples, rangePaths, type Group, type Order, type Sample } from './gallery'
import SampleCompareModal from './SampleCompareModal.vue'
import SampleViewer from './SampleViewer.vue'

const store = useEditorStore()
const groups = ref<Group[]>([])
const selected = ref(new Set<string>())
const anchor = ref<string | null>(null)
const filter = ref('')
const ratingFilter = ref<'all' | 'rated' | '3+' | '5' | 'unrated'>('all')
const loading = ref(false)
const error = ref('')
const metadata = ref('')
const activePrompt = ref<string | null>(null)
const ratios = reactive<Record<string, number>>({})
const hoverPreview = ref<Sample | null>(null)
const comparePaths = ref<string[]>([])

const defaultPreferences = {
  sort: 'oldest' as 'custom' | 'newest' | 'oldest',
  thumbnailSize: 156,
  horizontal: true,
  groupsHorizontal: false,
  splitOpen: false,
}

function readPreferences(name: string | null): typeof defaultPreferences {
  if (!name) return { ...defaultPreferences }
  try {
    const saved = JSON.parse(localStorage.getItem(`sample_preferences_${name}`) || 'null')
    const { sort, thumbnailSize, horizontal, groupsHorizontal, splitOpen } = saved ?? {}
    return {
      sort: sort === 'custom' || sort === 'newest' ? sort : defaultPreferences.sort,
      thumbnailSize:
        typeof thumbnailSize === 'number' && thumbnailSize >= 90 && thumbnailSize <= 260
          ? thumbnailSize
          : defaultPreferences.thumbnailSize,
      horizontal: typeof horizontal === 'boolean' ? horizontal : defaultPreferences.horizontal,
      groupsHorizontal: typeof groupsHorizontal === 'boolean' ? groupsHorizontal : defaultPreferences.groupsHorizontal,
      splitOpen: typeof splitOpen === 'boolean' ? splitOpen : defaultPreferences.splitOpen,
    }
  } catch {
    return { ...defaultPreferences }
  }
}

function readRatings(name: string | null): Record<string, number> {
  if (!name) return {}
  try {
    const saved = JSON.parse(localStorage.getItem(`sample_ratings_${name}`) || '{}')
    if (!saved || typeof saved !== 'object') return {}
    const clean: Record<string, number> = {}
    for (const [key, val] of Object.entries(saved)) {
      if (typeof val === 'number' && val >= 1 && val <= 5) clean[key] = Math.round(val)
    }
    return clean
  } catch {
    return {}
  }
}

const preferences = ref(readPreferences(store.name))
const ratings = ref<Record<string, number>>(readRatings(store.name))

watch(
  () => store.name,
  name => {
    preferences.value = readPreferences(name)
    ratings.value = readRatings(name)
  },
  { flush: 'sync' },
)

watch(
  preferences,
  (value, previous) => {
    if (value === previous && store.name) {
      localStorage.setItem(`sample_preferences_${store.name}`, JSON.stringify(value))
    }
  },
  { deep: true, flush: 'sync' },
)

function saveRatings() {
  if (store.name) {
    localStorage.setItem(`sample_ratings_${store.name}`, JSON.stringify(ratings.value))
  }
}

function setRatingForPaths(paths: string[], value: number) {
  if (!paths.length) return
  const next = { ...ratings.value }
  for (const path of paths) {
    if (value <= 0) delete next[path]
    else next[path] = Math.max(1, Math.min(5, value))
  }
  ratings.value = next
  saveRatings()
}

function setRatingForOne(path: string, value: number) {
  setRatingForPaths([path], value)
}

const thumbnailSlider = computed({
  get: () => [preferences.value.thumbnailSize],
  set: (val: number[]) => {
    const next = val[0]
    if (typeof next === 'number' && !Number.isNaN(next)) {
      preferences.value.thumbnailSize = Math.max(90, Math.min(260, Math.round(next)))
    }
  },
})

function stepThumbnailSize(delta: number) {
  preferences.value.thumbnailSize = Math.max(90, Math.min(260, preferences.value.thumbnailSize + delta))
}

const lightbox = ref<Sample | null>(null)
const splitPreviewPath = ref<string | null>(null)
const root = ref<HTMLElement | null>(null)
const dragPaths = ref<string[]>([])
const dragOver = ref('')
const box = reactive({ active: false, x: 0, y: 0, left: 0, top: 0, width: 0, height: 0 })

let boxInitial = new Set<string>()
let boxMoved = false
let generation = 0
let request = 0
let controller: AbortController | undefined
let metadataController: AbortController | undefined
let refreshTimer: ReturnType<typeof setTimeout> | undefined
let visibilityObserver: ResizeObserver | undefined
let active = false
let lastSamples: Sample[] | undefined

function matchesRating(path: string): boolean {
  const r = ratings.value[path] || 0
  if (ratingFilter.value === 'all') return true
  if (ratingFilter.value === 'rated') return r >= 1
  if (ratingFilter.value === '3+') return r >= 3
  if (ratingFilter.value === '5') return r === 5
  return r === 0
}

const matchingGroups = computed(() => {
  const query = filter.value.trim().toLowerCase()
  return groups.value
    .map(group => ({
      ...group,
      images: group.images.filter(image => {
        if (!matchesRating(image.path)) return false
        if (!query) return true
        return image.name.toLowerCase().includes(query) || imageLabel(image).toLowerCase().includes(query)
      }),
    }))
    .filter(group => group.images.length)
})

const visibleGroups = computed(() => {
  const { sort } = preferences.value
  return matchingGroups.value
    .filter(group => activePrompt.value === null || group.key === activePrompt.value)
    .map(group => ({
      ...group,
      images:
        sort === 'custom'
          ? group.images
          : [...group.images].sort((a, b) => (sort === 'oldest' ? a.mtime - b.mtime : b.mtime - a.mtime)),
    }))
})

const images = computed(() => visibleGroups.value.flatMap(group => group.images))
const allImages = computed(() => groups.value.flatMap(group => group.images))
const lightboxIndex = computed(() => images.value.findIndex(image => image.path === lightbox.value?.path))

const splitImage = computed<Sample | null>(() => {
  if (!preferences.value.splitOpen) return null
  if (splitPreviewPath.value) {
    const found = images.value.find(img => img.path === splitPreviewPath.value)
    if (found) return found
  }
  const firstSelected = images.value.find(img => selected.value.has(img.path))
  return firstSelected || images.value[0] || null
})

const splitGroupSiblings = computed<Sample[]>(() => {
  const cur = splitImage.value
  if (!cur) return []
  const group = visibleGroups.value.find(g => g.images.some(img => img.path === cur.path))
  return group ? group.images : []
})

const compareImages = computed<Sample[]>(() => {
  if (!comparePaths.value.length) return []
  const byPath = new Map(allImages.value.map(img => [img.path, img]))
  return comparePaths.value.map(p => byPath.get(p)).filter((img): img is Sample => Boolean(img))
})

function groupLabel(key: string) {
  return key === 'default' ? '未分组' : `Prompt ${Number(key) + 1}`
}

function groupShortLabel(key: string) {
  return key === 'default' ? '未分组' : `P${Number(key) + 1}`
}

function groupOfImage(image: Sample): string {
  const found = groups.value.find(g => g.images.some(i => i.path === image.path))
  return found ? groupLabel(found.key) : '未分组'
}

function imageLabel(image: Sample) {
  const epoch = image.name.match(/_e(\d+)_/)
  return epoch ? `E${Number(epoch[1]).toString().padStart(2, '0')}` : image.name
}

watch(groups, value => {
  if (activePrompt.value !== null && !value.some(group => group.key === activePrompt.value)) {
    activePrompt.value = null
  }
})

function readOrder(name: string): Order[] {
  try {
    const value = JSON.parse(localStorage.getItem(`sample_order_${name}`) || '[]')
    return Array.isArray(value) ? value.filter(v => typeof v.path === 'string' && typeof v.group === 'string') : []
  } catch {
    return []
  }
}

function saveOrder() {
  if (store.name) {
    localStorage.setItem(
      `sample_order_${store.name}`,
      JSON.stringify(groups.value.flatMap(group => group.images.map(image => ({ path: image.path, group: group.key })))),
    )
  }
}

async function refresh() {
  if (!store.name) return
  controller?.abort()
  const current = new AbortController()
  controller = current
  const name = store.name
  const version = generation
  const id = ++request
  loading.value = true
  error.value = ''
  try {
    const result = (await api<Sample[]>(jobUrl(name, '/samples'), { signal: current.signal })) || []
    if (current.signal.aborted || version !== generation || id !== request) return
    if (
      lastSamples?.length === result.length &&
      lastSamples.every((previous, index) => {
        const image = result[index]!
        return (
          previous.path === image.path &&
          previous.name === image.name &&
          previous.mtime === image.mtime &&
          previous.thumbnail === image.thumbnail
        )
      })
    ) {
      return
    }
    lastSamples = result
    groups.value = groupSamples(result, readOrder(name))
    const existing = new Set(allImages.value.map(image => image.path))
    selected.value = new Set([...selected.value].filter(path => existing.has(path)))
    if (lightbox.value && !existing.has(lightbox.value.path)) lightbox.value = null
    if (splitPreviewPath.value && !existing.has(splitPreviewPath.value)) splitPreviewPath.value = null
    if (comparePaths.value.length) comparePaths.value = comparePaths.value.filter(path => existing.has(path))
  } catch (err) {
    if (!current.signal.aborted && version === generation) error.value = String(err)
  } finally {
    if (version === generation && id === request) loading.value = false
  }
}

watch(
  () => store.name,
  () => {
    generation++
    controller?.abort()
    metadataController?.abort()
    cancelScheduledRefresh()
    lastSamples = undefined
    groups.value = []
    selected.value.clear()
    lightbox.value = null
    splitPreviewPath.value = null
    hoverPreview.value = null
    comparePaths.value = []
    anchor.value = null
    filter.value = ''
    ratingFilter.value = 'all'
    activePrompt.value = null
    loading.value = false
    if (active) void refresh()
  },
)

function cancelScheduledRefresh() {
  clearTimeout(refreshTimer)
  refreshTimer = undefined
}

watch(
  () => store.runtimeTick,
  () => {
    if (!active || refreshTimer) return
    refreshTimer = setTimeout(() => {
      refreshTimer = undefined
      if (!loading.value) void refresh()
    }, 5000)
  },
)

watch(
  () => lightbox.value?.path,
  async path => {
    metadataController?.abort()
    metadata.value = ''
    if (!path) return
    const current = new AbortController()
    metadataController = current
    try {
      const name = store.name
      if (!name) return
      const prefixes = [jobUrl(name, '/samples/'), `/api/jobs/${name}/samples/`]
      const prefix = prefixes.find(prefix => path.startsWith(prefix))
      if (!prefix) return
      const result = await api(jobUrl(name, '/metadata/') + path.slice(prefix.length), { signal: current.signal })
      if (!current.signal.aborted && lightbox.value?.path === path) metadata.value = result.parameters || ''
    } catch {
      /* Images without metadata remain viewable. */
    }
  },
)

function onImageLoad(event: Event, image: Sample) {
  const img = event.currentTarget as HTMLImageElement
  if (img.naturalWidth > 0 && img.naturalHeight > 0) {
    const ratio = img.naturalWidth / img.naturalHeight
    ratios[image.path] = Math.max(0.45, Math.min(2.4, ratio))
  }
}

function useOriginal(event: Event, image: Sample) {
  const element = event.currentTarget as HTMLImageElement
  if (image.thumbnail && element.getAttribute('src') === image.thumbnail) element.src = image.path
}

function clickImage(event: MouseEvent | KeyboardEvent, image: Sample) {
  if (event.shiftKey) {
    selected.value = new Set(rangePaths(images.value, anchor.value, image.path))
  } else if (event.ctrlKey || event.metaKey) {
    const next = new Set(selected.value)
    if (next.has(image.path)) next.delete(image.path)
    else next.add(image.path)
    selected.value = next
  } else {
    selected.value = new Set([image.path])
  }
  anchor.value = image.path
  splitPreviewPath.value = image.path
}

function openHoverPreview(image: Sample) {
  hoverPreview.value = image
}

function handleHoverLeave(event: MouseEvent) {
  const related = event.relatedTarget instanceof Element ? event.relatedTarget : null
  if (related?.closest('.hover-quick-card, .quick-zoom-btn')) return
  hoverPreview.value = null
}

function openLightbox(image: Sample) {
  hoverPreview.value = null
  selected.value = new Set([image.path])
  anchor.value = image.path
  splitPreviewPath.value = image.path
  lightbox.value = image
}

function openSplitFor(image: Sample) {
  preferences.value.splitOpen = true
  splitPreviewPath.value = image.path
  selected.value = new Set([image.path])
  anchor.value = image.path
}

function switchFromLightboxToSplit() {
  if (lightbox.value) {
    splitPreviewPath.value = lightbox.value.path
    preferences.value.splitOpen = true
    lightbox.value = null
  }
}

function navigateLightbox(direction: string) {
  const list = images.value
  const index = lightboxIndex.value
  if (index < 0 || !list.length) return
  if (direction === 'ArrowRight' && index < list.length - 1) {
    const next = list[index + 1]!
    lightbox.value = next
    splitPreviewPath.value = next.path
    selected.value = new Set([next.path])
    anchor.value = next.path
  } else if (direction === 'ArrowLeft' && index > 0) {
    const prev = list[index - 1]!
    lightbox.value = prev
    splitPreviewPath.value = prev.path
    selected.value = new Set([prev.path])
    anchor.value = prev.path
  }
}

function prepareContextTarget(image: Sample) {
  if (!selected.value.has(image.path)) {
    selected.value = new Set([image.path])
    anchor.value = image.path
    splitPreviewPath.value = image.path
  }
}

function startCompare(anchorImage?: Sample) {
  let paths = images.value.filter(img => selected.value.has(img.path)).map(img => img.path)
  if (paths.length < 2 && anchorImage) {
    const group = visibleGroups.value.find(g => g.images.some(i => i.path === anchorImage.path))
    if (group && group.images.length >= 2) {
      const idx = group.images.findIndex(i => i.path === anchorImage.path)
      const start = Math.max(0, Math.min(idx, group.images.length - 2))
      paths = group.images.slice(start, start + 4).map(i => i.path)
    }
  }
  if (paths.length >= 2) {
    hoverPreview.value = null
    comparePaths.value = paths.slice(0, 6)
  }
}

function selectGroup(groupKey: string) {
  const group = visibleGroups.value.find(g => g.key === groupKey)
  if (!group) return
  selected.value = new Set(group.images.map(i => i.path))
}

async function copyFilename(image: Sample) {
  try {
    await navigator.clipboard.writeText(image.name)
  } catch {
    /* Clipboard unavailable */
  }
}

async function remove(paths: string[]) {
  const name = store.name
  if (!name || !paths.length || !window.confirm(`永久删除 ${paths.length} 张样例图片？`)) return
  const version = generation
  const failures: string[] = []
  for (const path of paths) {
    if (version !== generation) break
    const prefix = jobUrl(name, '/samples/')
    if (!path.startsWith(prefix) && !path.startsWith(`/api/jobs/${name}/samples/`)) {
      failures.push(path)
      continue
    }
    try {
      await api(path, { method: 'DELETE' })
    } catch {
      failures.push(path)
    }
  }
  if (version !== generation) return
  await refresh()
  if (failures.length) error.value = `${failures.length} 张图片未删除，请刷新后重试。`
}

function dragStart(event: DragEvent, image: Sample) {
  if (!selected.value.has(image.path)) selected.value = new Set([image.path])
  dragPaths.value = images.value.filter(img => selected.value.has(img.path)).map(img => img.path)
  if (event.dataTransfer) {
    event.dataTransfer.effectAllowed = 'move'
    event.dataTransfer.setData('text/plain', JSON.stringify(dragPaths.value))
  }
}

function drop(event: DragEvent, group: string, image?: Sample) {
  event.preventDefault()
  event.stopPropagation()
  const bounds = (event.currentTarget as HTMLElement).getBoundingClientRect()
  const after =
    !!image &&
    (preferences.value.horizontal
      ? event.clientX > bounds.left + bounds.width / 2
      : event.clientY > bounds.top + bounds.height / 2)
  groups.value = moveSamples(groups.value, dragPaths.value, group, image?.path, after)
  preferences.value.sort = 'custom'
  saveOrder()
  dragOver.value = ''
  dragPaths.value = []
}

function cards(): HTMLElement[] {
  return Array.from(root.value?.querySelectorAll<HTMLElement>('[data-sample-path]') || [])
}

function nextImage(direction: string, path: string | null): Sample | undefined {
  const list = images.value
  const index = list.findIndex(image => image.path === path)
  if (index < 0) return list[0]
  if (direction === 'ArrowRight') return list[Math.min(index + 1, list.length - 1)]
  if (direction === 'ArrowLeft') return list[Math.max(index - 1, 0)]
  const elements = cards()
  const current = elements[index]?.getBoundingClientRect()
  if (!current) return list[index]
  let best = index
  let distance = Infinity
  elements.forEach((element, i) => {
    const rect = element.getBoundingClientRect()
    const y = rect.top + rect.height / 2
    if ((direction === 'ArrowUp' && y < current.top) || (direction === 'ArrowDown' && y > current.bottom)) {
      const score =
        Math.abs(y - current.top - current.height / 2) * 2 +
        Math.abs(rect.left + rect.width / 2 - current.left - current.width / 2)
      if (score < distance) {
        distance = score
        best = i
      }
    }
  })
  return list[best]
}

function keydown(event: KeyboardEvent) {
  if (lightbox.value || comparePaths.value.length) return
  if (!root.value?.getClientRects().length) return
  const target = event.target instanceof Element ? event.target : null
  if (target?.closest('input,textarea,select,[contenteditable=true]')) return
  if (event.key === 'Enter' && target?.closest('button,summary')) return
  if (event.key === 'Escape') {
    hoverPreview.value = null
    selected.value = new Set()
    return
  }
  if (/^[0-5]$/.test(event.key) && !event.ctrlKey && !event.metaKey && !event.altKey && selected.value.size > 0) {
    event.preventDefault()
    setRatingForPaths([...selected.value], Number(event.key))
    return
  }
  if (event.key.startsWith('Arrow')) {
    const next = nextImage(event.key, anchor.value)
    if (!next) return
    event.preventDefault()
    if (event.shiftKey) {
      selected.value = new Set(rangePaths(images.value, anchor.value, next.path))
    } else {
      selected.value = new Set([next.path])
      anchor.value = next.path
    }
    splitPreviewPath.value = next.path
    void nextTick(() => cards().find(card => card.dataset.samplePath === next.path)?.scrollIntoView({ block: 'nearest' }))
  } else if (event.key === 'Enter' && selected.value.size === 1) {
    const targetImg = images.value.find(image => selected.value.has(image.path))
    if (targetImg) openLightbox(targetImg)
  } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'a' && root.value?.contains(target)) {
    event.preventDefault()
    selected.value = new Set(images.value.map(image => image.path))
  }
}

function boxStart(event: MouseEvent) {
  if (event.button !== 0 || (event.target as HTMLElement).closest('[data-sample-path],button,input,select,label')) return
  box.active = true
  boxMoved = false
  box.x = event.clientX
  box.y = event.clientY
  box.left = box.x
  box.top = box.y
  box.width = 0
  box.height = 0
  boxInitial = event.ctrlKey || event.metaKey || event.shiftKey ? new Set(selected.value) : new Set()
  if (!(event.ctrlKey || event.metaKey || event.shiftKey)) {
    selected.value = new Set()
  }
  event.preventDefault()
}

function boxMove(event: MouseEvent) {
  if (!box.active) return
  const dx = event.clientX - box.x
  const dy = event.clientY - box.y
  if (!boxMoved && Math.hypot(dx, dy) >= 4) boxMoved = true
  if (!boxMoved) return
  box.left = Math.min(box.x, event.clientX)
  box.top = Math.min(box.y, event.clientY)
  box.width = Math.abs(dx)
  box.height = Math.abs(dy)
  const next = new Set(boxInitial)
  for (const card of cards()) {
    const rect = card.getBoundingClientRect()
    if (
      rect.right >= box.left &&
      rect.left <= box.left + box.width &&
      rect.bottom >= box.top &&
      rect.top <= box.top + box.height
    ) {
      next.add(card.dataset.samplePath!)
    }
  }
  selected.value = next
}

function boxEnd() {
  if (box.active && !boxMoved) {
    selected.value = new Set()
  }
  box.active = false
  boxMoved = false
}

function activate() {
  if (active) return
  active = true
  void refresh()
}

function deactivate() {
  active = false
  hoverPreview.value = null
  cancelScheduledRefresh()
  controller?.abort()
  boxEnd()
}

onMounted(() => {
  activate()
  if (root.value && typeof ResizeObserver !== 'undefined') {
    visibilityObserver = new ResizeObserver(() => {
      if (root.value?.getClientRects().length) activate()
      else deactivate()
    })
    visibilityObserver.observe(root.value)
  }
  document.addEventListener('keydown', keydown)
  document.addEventListener('mousemove', boxMove)
  document.addEventListener('mouseup', boxEnd)
})

onActivated(activate)
onDeactivated(deactivate)

onUnmounted(() => {
  generation++
  deactivate()
  metadataController?.abort()
  visibilityObserver?.disconnect()
  document.removeEventListener('keydown', keydown)
  document.removeEventListener('mousemove', boxMove)
  document.removeEventListener('mouseup', boxEnd)
})
</script>

<template>
  <section
    ref="root"
    class="panel samples-panel"
    tabindex="0"
    :style="{ '--sample-size': `${preferences.thumbnailSize}px` }"
  >
    <!-- Single-row Compact Toolbar (Direction A + Eagle Top Zoom) -->
    <header class="samples-toolbar">
      <div class="tb-group">
        <h2 class="tb-heading">样例</h2>
        <Badge variant="secondary" class="font-mono text-xs">{{ images.length }}</Badge>
      </div>

      <Separator orientation="vertical" class="h-4" />

      <div class="search-wrap">
        <Search class="search-ico" />
        <Input v-model="filter" type="search" placeholder="筛选文件名或轮次…" aria-label="筛选样例" class="h-8 pl-7 text-xs" />
      </div>

      <!-- Eagle-style Top Zoom Slider -->
      <div class="top-zoom" role="group" aria-label="列表预览图尺寸">
        <Button
          variant="ghost"
          size="icon-sm"
          class="size-6"
          aria-label="缩小预览图"
          :disabled="preferences.thumbnailSize <= 90"
          @click="stepThumbnailSize(-16)"
        >
          <Minus />
        </Button>
        <Slider
          v-model="thumbnailSlider"
          :min="90"
          :max="260"
          :step="4"
          class="w-28"
          aria-label="缩略图尺寸"
        />
        <Button
          variant="ghost"
          size="icon-sm"
          class="size-6"
          aria-label="放大预览图"
          :disabled="preferences.thumbnailSize >= 260"
          @click="stepThumbnailSize(16)"
        >
          <Plus />
        </Button>
      </div>

      <div class="tb-right">
        <!-- Sort ToggleGroup -->
        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          :model-value="preferences.sort"
          aria-label="样例排列顺序"
          @update:model-value="v => { if (v === 'oldest' || v === 'newest' || v === 'custom') preferences.sort = v }"
        >
          <ToggleGroupItem value="oldest" aria-label="最早优先">最早</ToggleGroupItem>
          <ToggleGroupItem value="newest" aria-label="最新优先">最新</ToggleGroupItem>
          <ToggleGroupItem value="custom" aria-label="手动顺序">手动</ToggleGroupItem>
        </ToggleGroup>

        <!-- View Layout Popover -->
        <Popover>
          <PopoverTrigger as-child>
            <Button variant="outline" size="sm" aria-label="视图布局设置">
              <SlidersHorizontal />
              视图
            </Button>
          </PopoverTrigger>
          <PopoverContent align="end" class="w-64 flex flex-col gap-3 p-3">
            <div class="flex flex-col gap-1.5">
              <span class="text-xs text-muted-foreground">组内图片排布</span>
              <ToggleGroup
                type="single"
                variant="outline"
                size="sm"
                class="w-full"
                :model-value="preferences.horizontal ? 'horizontal' : 'vertical'"
                @update:model-value="v => { if (v) preferences.horizontal = v === 'horizontal' }"
              >
                <ToggleGroupItem value="horizontal" class="flex-1" aria-label="组内图片横向排布">
                  <LayoutGrid />
                  行对齐
                </ToggleGroupItem>
                <ToggleGroupItem value="vertical" class="flex-1" aria-label="组内图片纵向排布">
                  <List />
                  纵向列表
                </ToggleGroupItem>
              </ToggleGroup>
            </div>

            <div class="flex flex-col gap-1.5">
              <span class="text-xs text-muted-foreground">Prompt 分组排布</span>
              <ToggleGroup
                type="single"
                variant="outline"
                size="sm"
                class="w-full"
                :model-value="preferences.groupsHorizontal ? 'horizontal' : 'vertical'"
                @update:model-value="v => { if (v) preferences.groupsHorizontal = v === 'horizontal' }"
              >
                <ToggleGroupItem value="vertical" class="flex-1" aria-label="Prompt 分组纵向排布">纵向堆叠</ToggleGroupItem>
                <ToggleGroupItem value="horizontal" class="flex-1" aria-label="Prompt 分组横向排布">横向并列</ToggleGroupItem>
              </ToggleGroup>
            </div>

            <Separator />

            <div class="flex items-center justify-between text-xs text-muted-foreground">
              <span>当前行高</span>
              <span class="font-mono text-foreground">{{ preferences.thumbnailSize }} px</span>
            </div>
          </PopoverContent>
        </Popover>

        <!-- Split Coexist Preview Toggle -->
        <Button
          :variant="preferences.splitOpen ? 'default' : 'outline'"
          size="sm"
          :aria-pressed="preferences.splitOpen"
          aria-label="分栏共存预览"
          @click="preferences.splitOpen = !preferences.splitOpen"
        >
          <Columns2 />
          分栏预览
        </Button>

        <Button variant="ghost" size="icon-sm" :disabled="loading" aria-label="刷新样例" title="刷新" @click="refresh">
          <RefreshCw :class="{ 'animate-spin': loading }" />
        </Button>
      </div>
    </header>

    <!-- Prompt & Rating Filter Row -->
    <nav class="sample-filters" aria-label="Prompt 分组与评分筛选">
      <div class="filter-pills">
        <Button
          size="sm"
          :variant="activePrompt === null ? 'secondary' : 'ghost'"
          class="h-7 px-2.5 text-xs"
          :aria-pressed="activePrompt === null"
          @click="activePrompt = null"
        >
          全部 <span class="ml-1 font-mono opacity-70">{{ allImages.length }}</span>
        </Button>
        <Button
          v-for="group in groups.filter(g => g.images.length)"
          :key="group.key"
          size="sm"
          :variant="activePrompt === group.key ? 'secondary' : 'ghost'"
          class="h-7 px-2.5 text-xs"
          :aria-pressed="activePrompt === group.key"
          @click="activePrompt = group.key"
        >
          {{ groupLabel(group.key) }}
          <span class="ml-1 font-mono opacity-70">{{ group.images.length }}</span>
        </Button>
      </div>

      <Separator orientation="vertical" class="h-4" />

      <div class="filter-pills" role="group" aria-label="按评分筛选">
        <Button
          v-for="opt in [
            { id: 'all', label: '全部评分' },
            { id: 'rated', label: '≥1★' },
            { id: '3+', label: '≥3★' },
            { id: '5', label: '5★' },
            { id: 'unrated', label: '未评分' },
          ] as const"
          :key="opt.id"
          size="sm"
          :variant="ratingFilter === opt.id ? 'secondary' : 'ghost'"
          class="h-7 px-2 text-xs"
          :aria-pressed="ratingFilter === opt.id"
          @click="ratingFilter = opt.id"
        >
          {{ opt.label }}
        </Button>
      </div>

      <span class="filter-hint">单击选中 · 双击大图 · 按 0-5 评分 · 右键对比/删除</span>
    </nav>

    <!-- Floating Bottom Selection Actions Bar (zero layout shift) -->
    <Teleport to="body">
      <div v-if="selected.size" class="sample-selection-actions">
        <span class="text-xs whitespace-nowrap">
          已选 <strong class="font-mono text-primary">{{ selected.size }}</strong> 张
        </span>
        <Separator orientation="vertical" class="h-4" />
        <Button
          variant="secondary"
          size="sm"
          class="h-7 rounded-full px-2.5 text-xs"
          :disabled="selected.size < 2"
          @click="startCompare()"
        >
          <GitCompare />
          多图对比
        </Button>
        <Button variant="ghost" size="sm" class="h-7 rounded-full px-2 text-xs" @click="selected = new Set(images.map(i => i.path))">
          全选可见
        </Button>
        <Button variant="ghost" size="sm" class="h-7 rounded-full px-2 text-xs" @click="selected = new Set()">
          取消选择
        </Button>
        <Button variant="destructive" size="sm" class="h-7 rounded-full px-2.5 text-xs" @click="remove([...selected])">
          <Trash2 />
          删除 ({{ selected.size }})
        </Button>
        <Separator orientation="vertical" class="hidden h-4 sm:block" />
        <span class="hidden text-xs text-muted-foreground whitespace-nowrap sm:inline">按 1-5 评分，0 清除</span>
      </div>
    </Teleport>

    <p v-if="error" class="text-xs text-destructive" role="alert">{{ error }}</p>
    <p v-if="!images.length && !loading" class="py-8 text-center text-sm text-muted-foreground">
      {{ filter || ratingFilter !== 'all' ? '没有匹配的样例。' : '暂无样例图片。' }}
    </p>

    <!-- Main Stage: Direction A Split Layout (Left Gallery + Right Coexist Preview) -->
    <div class="samples-stage" :class="{ 'split-open': preferences.splitOpen && Boolean(splitImage) }">
      <div
        class="gallery sample-gallery-columns"
        :class="{
          'groups-horizontal': preferences.groupsHorizontal,
          'single-prompt': visibleGroups.length === 1,
          horizontal: preferences.horizontal,
        }"
        @mousedown="boxStart"
      >
        <section v-for="group in visibleGroups" :key="group.key" class="sample-group">
          <div class="sample-group-head">
            <h3>{{ groupLabel(group.key) }}</h3>
            <span>{{ group.images.length }} 张</span>
          </div>

          <div class="sample-grid" @dragover.prevent @drop="drop($event, group.key)">
            <ContextMenu v-for="image in group.images" :key="image.path">
              <ContextMenuTrigger as-child>
                <article
                  class="sample-card"
                  :class="{
                    selected: selected.has(image.path),
                    'active-preview': preferences.splitOpen && splitImage?.path === image.path,
                    over: dragOver === image.path,
                  }"
                  :style="{ '--sample-ratio': String(ratios[image.path] ?? 0.78) }"
                  :data-sample-path="image.path"
                  tabindex="0"
                  role="button"
                  :aria-label="`选中 ${image.name}`"
                  :aria-pressed="selected.has(image.path)"
                  draggable="true"
                  @click.stop="clickImage($event, image)"
                  @dblclick.stop="openLightbox(image)"
                  @contextmenu="prepareContextTarget(image)"
                  @keydown.enter.stop.prevent="openLightbox(image)"
                  @keydown.space.stop.prevent="clickImage($event, image)"
                  @dragstart="dragStart($event, image)"
                  @dragover.stop.prevent="dragOver = image.path"
                  @drop="drop($event, group.key, image)"
                  @dragend="dragOver = ''; dragPaths = []"
                >
                  <div class="sample-frame">
                    <img
                      :src="image.thumbnail || image.path"
                      :alt="image.name"
                      loading="lazy"
                      decoding="async"
                      draggable="false"
                      @load="onImageLoad($event, image)"
                      @error="useOriginal($event, image)"
                    />
                    <span class="sample-epoch-pill">{{ imageLabel(image) }}</span>
                    <!-- Hover bottom-right quick zoom button (Eagle Fig 4 -> Fig 5) -->
                    <button
                      type="button"
                      class="quick-zoom-btn"
                      :class="{ 'preview-active': Boolean(hoverPreview) }"
                      aria-label="悬停快速预览大图"
                      @mouseenter="openHoverPreview(image)"
                      @mouseleave="handleHoverLeave"
                      @click.stop="openLightbox(image)"
                    >
                      <ZoomIn class="size-3.5" />
                    </button>
                  </div>

                  <div class="sample-meta">
                    <span class="sample-name" :title="hoverPreview ? undefined : image.name">{{ image.name }}</span>
                    <div class="sample-stars" role="group" :aria-label="`${image.name} 评分`" @click.stop>
                      <button
                        v-for="star in 5"
                        :key="star"
                        type="button"
                        class="card-star"
                        :class="{ filled: (ratings[image.path] || 0) >= star }"
                        :aria-label="`评 ${star} 星`"
                        @click.stop="setRatingForOne(image.path, (ratings[image.path] || 0) === star ? 0 : star)"
                      >
                        <Star class="size-3" :fill="(ratings[image.path] || 0) >= star ? 'currentColor' : 'none'" />
                      </button>
                    </div>
                  </div>
                </article>
              </ContextMenuTrigger>

              <ContextMenuContent class="w-52">
                <ContextMenuGroup>
                  <ContextMenuItem @select="openLightbox(image)">
                    <Maximize2 class="size-3.5" />
                    单图全屏预览
                    <ContextMenuShortcut>双击</ContextMenuShortcut>
                  </ContextMenuItem>
                  <ContextMenuItem @select="openSplitFor(image)">
                    <Columns2 class="size-3.5" />
                    在分栏中查看
                  </ContextMenuItem>
                  <ContextMenuItem @select="startCompare(image)">
                    <GitCompare class="size-3.5" />
                    对比 {{ selected.size >= 2 ? `(${selected.size} 张)` : '(同组轮次)' }}
                  </ContextMenuItem>
                </ContextMenuGroup>

                <ContextMenuSeparator />

                <ContextMenuGroup>
                  <ContextMenuSub>
                    <ContextMenuSubTrigger>
                      <Star class="size-3.5" />
                      设置评分 ({{ ratings[image.path] || 0 }}★)
                    </ContextMenuSubTrigger>
                    <ContextMenuSubContent class="w-36">
                      <ContextMenuItem v-for="star in [5, 4, 3, 2, 1]" :key="star" @select="setRatingForPaths([...selected], star)">
                        {{ '★'.repeat(star) }}{{ '☆'.repeat(5 - star) }}
                        <ContextMenuShortcut>{{ star }}</ContextMenuShortcut>
                      </ContextMenuItem>
                      <ContextMenuSeparator />
                      <ContextMenuItem @select="setRatingForPaths([...selected], 0)">
                        清除评分
                        <ContextMenuShortcut>0</ContextMenuShortcut>
                      </ContextMenuItem>
                    </ContextMenuSubContent>
                  </ContextMenuSub>
                  <ContextMenuItem @select="selectGroup(group.key)">
                    全选 {{ groupShortLabel(group.key) }} 分组
                  </ContextMenuItem>
                  <ContextMenuItem @select="copyFilename(image)">
                    <Copy class="size-3.5" />
                    复制文件名
                  </ContextMenuItem>
                  <ContextMenuItem as-child>
                    <a :href="image.path" :download="image.name" class="flex items-center gap-2">
                      <Download class="size-3.5" />
                      下载原图
                    </a>
                  </ContextMenuItem>
                </ContextMenuGroup>

                <ContextMenuSeparator />

                <ContextMenuGroup>
                  <ContextMenuItem variant="destructive" @select="remove([...selected])">
                    <Trash2 class="size-3.5" />
                    删除 {{ selected.size > 1 ? `所选 (${selected.size})` : '图片' }}
                  </ContextMenuItem>
                </ContextMenuGroup>
              </ContextMenuContent>
            </ContextMenu>
          </div>
        </section>
      </div>

      <!-- Direction A Right Split Coexist Inspector -->
      <aside v-if="preferences.splitOpen && splitImage" class="split-inspector" aria-label="列表共存预览">
        <div class="insp-head">
          <Badge variant="secondary" class="shrink-0 font-mono text-[11px]">{{ groupOfImage(splitImage) }}</Badge>
          <span class="insp-name" :title="splitImage.name">{{ splitImage.name }}</span>
          <div class="ml-auto flex items-center gap-1">
            <!-- Icon-only Lightbox trigger per user request -->
            <Button
              variant="outline"
              size="icon-sm"
              aria-label="浮层全屏预览"
              title="浮层全屏预览"
              @click="openLightbox(splitImage)"
            >
              <Maximize2 />
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="关闭分栏预览"
              title="关闭分栏预览"
              @click="preferences.splitOpen = false"
            >
              <X />
            </Button>
          </div>
        </div>

        <div v-if="splitGroupSiblings.length > 1" class="insp-epochs">
          <span class="text-xs text-muted-foreground shrink-0">同组轮次:</span>
          <div class="flex flex-wrap items-center gap-1">
            <Button
              v-for="sib in splitGroupSiblings"
              :key="sib.path"
              size="sm"
              :variant="sib.path === splitImage.path ? 'default' : 'outline'"
              class="h-6 px-2 font-mono text-[11px]"
              @click="openSplitFor(sib)"
            >
              {{ imageLabel(sib) }}
            </Button>
          </div>
        </div>

        <div class="insp-canvas" @dblclick="openLightbox(splitImage)">
          <img :src="splitImage.path" :alt="splitImage.name" draggable="false" />
        </div>

        <div class="insp-foot">
          <div class="flex items-center gap-0.5" role="group" aria-label="当前预览评分">
            <button
              v-for="star in 5"
              :key="star"
              type="button"
              class="card-star"
              :class="{ filled: (ratings[splitImage.path] || 0) >= star }"
              :aria-label="`评 ${star} 星`"
              @click="setRatingForOne(splitImage.path, (ratings[splitImage.path] || 0) === star ? 0 : star)"
            >
              <Star class="size-3.5" :fill="(ratings[splitImage.path] || 0) >= star ? 'currentColor' : 'none'" />
            </button>
          </div>
          <span class="font-mono text-[11px] text-muted-foreground">单击左侧或轮次按钮即时切换对比</span>
        </div>
      </aside>
    </div>

    <!-- Fullscreen Translucent Lightbox -->
    <SampleViewer
      v-if="lightbox"
      :image="lightbox"
      :metadata="metadata"
      :index="lightboxIndex"
      :count="images.length"
      :rating="ratings[lightbox.path] || 0"
      @close="lightbox = null"
      @navigate="navigateLightbox"
      @switch-to-split="switchFromLightboxToSplit"
      @rate="val => lightbox && setRatingForOne(lightbox.path, val)"
    />

    <!-- Multi-Image Compare Modal -->
    <SampleCompareModal
      v-if="compareImages.length >= 2"
      :images="compareImages"
      :ratings="ratings"
      :group-label-of="groupOfImage"
      :epoch-label-of="imageLabel"
      @close="comparePaths = []"
      @open-lightbox="img => { comparePaths = []; openLightbox(img) }"
      @remove-from-compare="path => { comparePaths = comparePaths.filter(p => p !== path) }"
      @rate="setRatingForOne"
    />

    <!-- Hover Quick Zoom Preview (Eagle Fig 5) -->
    <Teleport to="body">
      <div v-if="hoverPreview" class="hover-quick-preview" aria-hidden="true">
        <div
          class="hover-quick-card"
          @mouseleave="handleHoverLeave"
          @click="openLightbox(hoverPreview)"
        >
          <img :src="hoverPreview.path" :alt="hoverPreview.name" draggable="false" />
        </div>
      </div>
      <div
        v-if="box.active && boxMoved"
        class="sample-selection-box"
        :style="{ left: `${box.left}px`, top: `${box.top}px`, width: `${box.width}px`, height: `${box.height}px` }"
      />
    </Teleport>
  </section>
</template>

<style scoped>
.samples-panel {
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  overflow: visible;
}

.samples-toolbar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  padding: 6px 8px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: color-mix(in srgb, var(--card) 92%, var(--background));
}

.tb-group {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.tb-heading {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
}

.search-wrap {
  position: relative;
  width: 176px;
}

.search-ico {
  position: absolute;
  left: 8px;
  top: 50%;
  transform: translateY(-50%);
  width: 14px;
  height: 14px;
  color: var(--muted-foreground);
  pointer-events: none;
}

.top-zoom {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 6px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--background) 65%, transparent);
  border: 1px solid color-mix(in srgb, var(--border) 75%, transparent);
}

.tb-right {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.sample-filters {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--border);
}

.filter-pills {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  flex-wrap: wrap;
}

.filter-hint {
  margin-left: auto;
  font-size: 12px;
  color: var(--muted-foreground);
}

.sample-selection-actions {
  position: fixed;
  bottom: 18px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 60;
  max-width: calc(100vw - 24px);
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  padding: 6px 12px 6px 14px;
  border-radius: 999px;
  background: color-mix(in srgb, var(--card) 92%, transparent);
  backdrop-filter: blur(12px);
  border: 1px solid color-mix(in srgb, var(--primary) 45%, var(--border));
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
}

.samples-stage {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 10px;
  align-items: start;
}

.samples-stage.split-open {
  grid-template-columns: minmax(320px, 44%) minmax(0, 56%);
}

.gallery {
  min-height: 16rem;
  padding-bottom: 64px;
  user-select: none;
}

.sample-gallery-columns {
  --sample-group-min: 280px;
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 14px;
  align-items: start;
}

.groups-horizontal {
  grid-template-columns: repeat(auto-fit, minmax(min(var(--sample-group-min), 100%), 1fr));
}

.single-prompt {
  grid-template-columns: minmax(0, 1fr);
}

.sample-group {
  min-width: 0;
}

.sample-group-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
  padding-bottom: 4px;
  border-bottom: 1px solid color-mix(in srgb, var(--border) 65%, transparent);
}

.sample-group-head h3 {
  margin: 0;
  font-size: 12px;
  font-weight: 600;
}

.sample-group-head span {
  font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
  font-size: 12px;
  color: var(--muted-foreground);
}

/* Vertical list mode */
.sample-grid {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-height: 3rem;
}

/* Uniform-height row-aligned layout (Eagle Fig 2) */
.horizontal .sample-grid {
  display: flex;
  flex-direction: row;
  flex-wrap: wrap;
  align-items: flex-start;
  gap: 12px 8px;
}

.sample-card {
  display: flex;
  flex-direction: column;
  gap: 4px;
  cursor: pointer;
  outline: none;
  min-width: 0;
}

.horizontal .sample-card {
  width: calc(var(--sample-size) * var(--sample-ratio, 0.78));
  max-width: 100%;
  flex: 0 0 auto;
}

.gallery:not(.horizontal) .sample-card {
  flex-direction: row;
  align-items: center;
  gap: 10px;
  padding: 5px 8px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--card);
}

.gallery:not(.horizontal) .sample-frame {
  width: 64px;
  height: 64px;
  flex-shrink: 0;
}

.gallery:not(.horizontal) .sample-meta {
  align-items: flex-start;
  text-align: left;
}

.sample-frame {
  position: relative;
  width: 100%;
  height: var(--sample-size);
  border-radius: 6px;
  overflow: hidden;
  background: color-mix(in srgb, var(--background) 80%, #000);
  border: 2px solid transparent;
  transition: border-color 0.12s, box-shadow 0.12s;
}

.sample-card:hover .sample-frame {
  border-color: color-mix(in srgb, var(--primary) 45%, transparent);
}

/* Eagle Fig 3 selected state: blue frame border + highlighted filename pill */
.sample-card.selected .sample-frame {
  border-color: var(--primary);
  box-shadow: 0 0 0 1px color-mix(in srgb, var(--primary) 45%, transparent);
}

.sample-card.over .sample-frame img {
  opacity: 0.6;
}

.sample-frame img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.sample-epoch-pill {
  position: absolute;
  top: 5px;
  left: 5px;
  padding: 1px 5px;
  border-radius: 4px;
  background: rgba(10, 14, 22, 0.72);
  color: #f0f4fa;
  font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
  font-size: 11px;
  line-height: 1.35;
  pointer-events: none;
}

/* Eagle Fig 4 hover bottom-right quick zoom button */
.quick-zoom-btn {
  position: absolute;
  right: 5px;
  bottom: 5px;
  width: 24px;
  height: 24px;
  border-radius: 5px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: rgba(12, 16, 24, 0.72);
  color: #f1f5f9;
  border: 1px solid rgba(255, 255, 255, 0.18);
  opacity: 0;
  transition: opacity 0.12s, background 0.12s;
}

.sample-card:hover .quick-zoom-btn,
.sample-card:focus-within .quick-zoom-btn,
.quick-zoom-btn:hover {
  opacity: 1;
}

.quick-zoom-btn:hover {
  background: var(--primary);
  color: var(--primary-foreground);
  border-color: var(--primary);
}

.quick-zoom-btn.preview-active {
  cursor: none;
}

.sample-meta {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  min-width: 0;
}

.sample-name {
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  word-break: break-all;
  text-align: center;
  font-size: 12px;
  line-height: 1.35;
  color: var(--foreground);
  padding: 1px 5px;
  border-radius: 4px;
  max-width: 100%;
  transition: background 0.12s, color 0.12s;
}

.sample-card.selected .sample-name {
  background: var(--primary);
  color: var(--primary-foreground);
  font-weight: 500;
}

.sample-stars {
  display: inline-flex;
  align-items: center;
  gap: 1px;
}

.card-star {
  padding: 1px;
  color: color-mix(in srgb, var(--muted-foreground) 45%, transparent);
  transition: color 0.1s;
}

.card-star:hover,
.card-star.filled {
  color: #f59e0b;
}

/* Direction A Split Coexist Inspector */
.split-inspector {
  position: sticky;
  top: 10px;
  height: calc(100dvh - 150px);
  min-height: 420px;
  display: flex;
  flex-direction: column;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--card);
  overflow: hidden;
}

.insp-head {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 10px;
  border-bottom: 1px solid var(--border);
  background: color-mix(in srgb, var(--muted) 55%, var(--card));
  min-width: 0;
}

.insp-name {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
  font-size: 12px;
}

.insp-epochs {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 10px;
  border-bottom: 1px solid color-mix(in srgb, var(--border) 70%, transparent);
  background: color-mix(in srgb, var(--background) 60%, var(--card));
}

.insp-canvas {
  flex: 1;
  min-height: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 12px;
  background: radial-gradient(circle at center, color-mix(in srgb, var(--muted) 40%, var(--background)), var(--background) 85%);
  overflow: hidden;
}

.insp-canvas img {
  max-width: 100%;
  max-height: 100%;
  object-fit: contain;
  border-radius: 4px;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.4);
}

.insp-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 10px;
  border-top: 1px solid var(--border);
  background: color-mix(in srgb, var(--muted) 55%, var(--card));
}

/* Eagle Fig 5 Hover Quick Preview Overlay */
.hover-quick-preview {
  position: fixed;
  inset: 0;
  z-index: 1200;
  pointer-events: none;
  cursor: none;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(6, 10, 18, 0.72);
  backdrop-filter: blur(4px);
  padding: 20px;
}

.hover-quick-card {
  pointer-events: auto;
  cursor: none;
  max-width: 88vw;
  max-height: 94vh;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 6px;
  overflow: hidden;
  box-shadow: 0 24px 72px rgba(0, 0, 0, 0.7);
  border: 1px solid rgba(255, 255, 255, 0.14);
}

.hover-quick-card img {
  display: block;
  max-width: 88vw;
  max-height: 94vh;
  object-fit: contain;
  cursor: none;
  user-select: none;
}

.sample-selection-box {
  position: fixed;
  pointer-events: none;
  z-index: 1100;
  border: 1px solid var(--primary);
  background: color-mix(in srgb, var(--primary) 20%, transparent);
}

@media (max-width: 1100px) {
  .samples-stage.split-open {
    grid-template-columns: minmax(0, 1fr);
  }
  .split-inspector {
    position: static;
    height: 460px;
  }
}

@media (max-width: 720px) {
  .search-wrap {
    width: 100%;
  }
  .filter-hint {
    display: none;
  }
}
</style>
