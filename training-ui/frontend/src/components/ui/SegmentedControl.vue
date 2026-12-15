<script setup lang="ts">
defineOptions({ inheritAttrs: false })
export interface SegmentedOption {
  value: string
  label: string
  disabled?: boolean
}

const props = defineProps<{
  modelValue: string
  options: SegmentedOption[]
  ariaLabel?: string
  disabled?: boolean
}>()
const emit = defineEmits<{ 'update:modelValue': [value: string] }>()

function select(opt: SegmentedOption) {
  if (props.disabled || opt.disabled) return
  emit('update:modelValue', opt.value)
}
</script>

<template>
  <div class="ui-segmented" role="radiogroup" :aria-label="props.ariaLabel ?? ($attrs['aria-label'] as string)">
    <button
      v-for="opt in props.options"
      :key="opt.value"
      type="button"
      role="radio"
      :aria-checked="props.modelValue === opt.value ? 'true' : 'false'"
      :aria-label="opt.label"
      :disabled="props.disabled || opt.disabled"
      @click="select(opt)"
    >
      {{ opt.label }}
    </button>
  </div>
</template>

<style scoped>
.ui-segmented {
  display: inline-flex;
  padding: 2px;
  border-radius: 7px;
  background: var(--muted);
  border: 1px solid var(--border);
  gap: 2px;
  width: fit-content;
  flex-wrap: wrap;
}
.ui-segmented button {
  padding: 4px 10px;
  border-radius: 5px;
  font-size: 12px;
  font-weight: 500;
  color: var(--muted-foreground);
  min-height: 28px;
  border: 0;
  background: none;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
}
.ui-segmented button[aria-checked='true'] {
  background: var(--card);
  color: var(--foreground);
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
}
.ui-segmented button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
</style>
