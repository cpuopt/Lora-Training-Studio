<script setup lang="ts">
defineOptions({ inheritAttrs: false })
const props = defineProps<{
  modelValue: boolean
  ariaLabel?: string
  disabled?: boolean
}>()
const emit = defineEmits<{ 'update:modelValue': [value: boolean] }>()
</script>

<template>
  <button
    type="button"
    class="ui-switch"
    role="switch"
    :aria-checked="props.modelValue ? 'true' : 'false'"
    :aria-label="props.ariaLabel ?? ($attrs['aria-label'] as string)"
    :disabled="props.disabled"
    @click="emit('update:modelValue', !props.modelValue)"
  >
    <span class="ui-switch-thumb" />
  </button>
</template>

<style scoped>
.ui-switch {
  position: relative;
  width: 38px;
  height: 22px;
  border-radius: 99px;
  background: var(--secondary);
  border: 1px solid var(--border);
  transition: background 0.18s, border-color 0.18s;
  flex-shrink: 0;
  padding: 0;
  cursor: pointer;
}
.ui-switch[aria-checked='true'] {
  background: var(--primary);
  border-color: var(--primary);
}
.ui-switch:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.ui-switch-thumb {
  position: absolute;
  top: 2px;
  left: 2px;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: #fff;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3);
  transition: transform 0.18s cubic-bezier(0.16, 1, 0.3, 1);
}
.ui-switch[aria-checked='true'] .ui-switch-thumb {
  transform: translateX(16px);
}
</style>
