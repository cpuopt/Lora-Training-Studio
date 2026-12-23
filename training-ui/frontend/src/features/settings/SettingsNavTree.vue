<script setup lang="ts">
import { computed } from 'vue'
import { ChevronDown, Search, X } from '@lucide/vue'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Input } from '@/components/ui/input'
import { Separator } from '@/components/ui/separator'
import { cn } from '@/lib/utils'

export interface SettingsNavItem {
  id: string
  label: string
  scope: 'immediate' | 'global'
  keywords: string
  dot?: 'ok' | 'warn' | 'err' | 'muted'
  badge?: string
  badgeTone?: 'ok' | 'warn' | 'default'
}

export interface SettingsNavGroup {
  id: string
  title: string
  meta?: string
  items: SettingsNavItem[]
}

const props = defineProps<{
  groups: SettingsNavGroup[]
  activeId: string
  search: string
  openGroups: Record<string, boolean>
}>()

const emit = defineEmits<{
  select: [id: string]
  'update:search': [value: string]
  toggleGroup: [groupId: string]
}>()

const filteredGroups = computed(() => {
  const q = props.search.trim().toLowerCase()
  return props.groups
    .map(group => {
      const items = group.items.filter(item => {
        if (!q) return true
        return `${group.title} ${item.label} ${item.keywords}`.toLowerCase().includes(q)
      })
      return { ...group, items }
    })
    .filter(group => group.items.length > 0)
})

function isGroupOpen(groupId: string) {
  if (props.search.trim()) return true
  return props.openGroups[groupId] !== false
}

function dotClass(dot?: SettingsNavItem['dot']) {
  if (dot === 'ok') return 'bg-[var(--sb-ok-dot)]'
  if (dot === 'warn') return 'bg-[var(--sb-warn)]'
  if (dot === 'err') return 'bg-destructive'
  return 'bg-muted-foreground/50'
}
</script>

<template>
  <div class="flex h-full min-h-0 flex-col bg-card/70">
    <div class="p-2.5">
      <div class="relative flex items-center">
        <Input
          :model-value="search"
          type="search"
          aria-label="搜索设置项"
          placeholder="搜索设置项（Triton / FP8 / 主题）"
          class="st-search-input text-xs"
          @update:model-value="emit('update:search', String($event ?? ''))"
        />
        <Search class="pointer-events-none absolute left-2.5 size-3.5 text-muted-foreground" />
        <Button
          v-if="search"
          type="button"
          variant="ghost"
          size="icon-xs"
          class="absolute right-1"
          aria-label="清空搜索"
          @click="emit('update:search', '')"
        >
          <X />
        </Button>
      </div>
    </div>

    <Separator />

    <nav class="flex-1 overflow-y-auto px-2 py-2" aria-label="设置分类树">
      <div v-if="filteredGroups.length" class="flex flex-col gap-1">
        <Collapsible
          v-for="group in filteredGroups"
          :key="group.id"
          :open="isGroupOpen(group.id)"
          @update:open="emit('toggleGroup', group.id)"
        >
          <CollapsibleTrigger as-child>
            <button
              type="button"
              class="flex w-full items-center gap-1.5 rounded-md px-2 py-1.5 text-left text-xs font-semibold text-foreground transition-colors hover:bg-accent/60"
            >
              <ChevronDown
                :class="cn('size-3.5 shrink-0 text-muted-foreground transition-transform', !isGroupOpen(group.id) && '-rotate-90')"
              />
              <span class="truncate">{{ group.title }}</span>
              <span v-if="group.meta" class="ml-auto font-mono text-xs font-normal text-muted-foreground">
                {{ group.meta }}
              </span>
            </button>
          </CollapsibleTrigger>

          <CollapsibleContent>
            <div class="mt-0.5 flex flex-col gap-0.5 pl-3">
              <button
                v-for="item in group.items"
                :key="item.id"
                type="button"
                :aria-current="activeId === item.id ? 'page' : undefined"
                :class="cn(
                  'relative flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs transition-colors',
                  activeId === item.id
                    ? 'bg-accent font-semibold text-foreground before:absolute before:inset-y-1.5 before:left-0.5 before:w-0.5 before:rounded-full before:bg-primary'
                    : 'text-muted-foreground hover:bg-accent/50 hover:text-foreground',
                )"
                @click="emit('select', item.id)"
              >
                <span v-if="item.dot" :class="cn('size-1.5 shrink-0 rounded-full', dotClass(item.dot))" />
                <span class="min-w-0 flex-1 truncate">{{ item.label }}</span>
                <Badge
                  v-if="item.badge"
                  :variant="item.badgeTone === 'warn' ? 'outline' : 'secondary'"
                  :class="cn(
                    'h-5 px-1.5 font-mono text-[11px]',
                    item.badgeTone === 'ok' && 'border-[var(--sb-ok-dot)]/40 text-[var(--sb-ok-text)]',
                    item.badgeTone === 'warn' && 'border-[var(--sb-warn)]/45 text-[var(--sb-warn)]',
                  )"
                >
                  {{ item.badge }}
                </Badge>
              </button>
            </div>
          </CollapsibleContent>
        </Collapsible>
      </div>

      <p v-else class="px-3 py-6 text-center text-xs text-muted-foreground">
        未找到与“{{ search }}”匹配的设置项
      </p>
    </nav>

    <Separator />

    <div class="flex items-center justify-between gap-2 px-3 py-2 text-xs text-muted-foreground">
      <span>按使用顺序排列</span>
      <span class="font-mono">Ctrl+S 保存</span>
    </div>
  </div>
</template>
