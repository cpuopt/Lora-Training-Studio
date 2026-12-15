<script setup lang="ts">
defineOptions({ inheritAttrs: false })
const props = withDefaults(defineProps<{
  modelValue: number
  min: number
  max: number
  step?: number
  ariaLabel?: string
  disabled?: boolean
}>(), {
  step: 1,
})
const emit = defineEmits<{ 'update:modelValue': [value: number] }>()

function clamp(val: number) {
  if (!Number.isFinite(val)) return props.min
  return Math.min(props.max, Math.max(props.min, val))
}

function bump(delta: number) {
  if (props.disabled) return
  emit('update:modelValue', clamp((Number(props.modelValue) || 0) + delta))
}

function onInput(event: Event) {
  const raw = (event.target as HTMLInputElement).value
  if (raw === '') return
  emit('update:modelValue', clamp(Number(raw)))
}
</script>

<template>
  <div class="ui-stepper">
    <button type="button" :disabled="props.disabled || props.modelValue <= props.min" aria-label="减少" @click="bump(-props.step)">−</button>
    <input
      type="number"
      :value="props.modelValue"
      :min="props.min"
      :max="props.max"
      :step="props.step"
      :aria-label="props.ariaLabel ?? ($attrs['aria-label'] as string)"
      :disabled="props.disabled"
      @input="onInput"
    />
    <button type="button" :disabled="props.disabled || props.modelValue >= props.max" aria-label="增加" @click="bump(props.step)">+</button>
  </div>
</template>

<style scoped>
.ui-stepper {
  display: inline-flex;
  align-items: center;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--background);
  overflow: hidden;
  height: 32px;
  width: fit-content;
}
.ui-stepper button {
  width: 28px;
  height: 100%;
  display: grid;
  place-items: center;
  background: var(--muted);
  font-weight: 600;
  font-size: 14px;
  border: 0;
  color: var(--foreground);
  cursor: pointer;
}
.ui-stepper button:hover:not(:disabled) {
  background: var(--secondary);
}
.ui-stepper button:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
.ui-stepper input {
  width: 56px;
  height: 100%;
  border: 0;
  border-left: 1px solid var(--border);
  border-right: 1px solid var(--border);
  background: transparent;
  text-align: center;
  font-variant-numeric: tabular-nums;
  font-size: 13px;
  color: var(--foreground);
  padding: 0 4px;
}
</style>
