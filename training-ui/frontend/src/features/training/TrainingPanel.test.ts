import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { mount, flushPromises, type VueWrapper } from '@vue/test-utils'
import { useEditorStore } from '@/stores/editor'
import { Krea2, Moss } from '@/domain/training'
import TrainingPanel from './TrainingPanel.vue'

const wrappers: VueWrapper[] = []
beforeEach(() => {
  setActivePinia(createPinia())
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
})
afterEach(() => {
  wrappers.splice(0).forEach(w => w.unmount())
  vi.unstubAllGlobals()
})

describe('TrainingPanel redesigned controls', () => {
  it('links Train UNet Only to the text encoder input and curve without discarding its LR', async () => {
    const store = useEditorStore()
    store.architecture = 'anima'
    store.config = {
      network_arguments: { network_module: 'networks.lora_anima' },
      training_arguments: { learning_rate: 0.0001, text_encoder_lr: 0.00002 },
    }
    const before = JSON.stringify(store.config)
    const w = mount(TrainingPanel)
    wrappers.push(w)
    const toggle = '[data-tt-field="network_train_unet_only"]'
    const te = '[data-tt-field="text_encoder_lr"] input'
    const curve = 'path[stroke-dasharray="4 3"]'
    expect(JSON.stringify(store.config)).toBe(before)
    expect(w.get(toggle).element.nextElementSibling?.getAttribute('data-tt-field')).toBe('text_encoder_lr')
    expect(w.get(`${toggle} input`).element).toHaveProperty('checked', true)
    expect(w.get(te).element).toHaveProperty('disabled', true)
    expect(w.find(curve).exists()).toBe(false)
    expect(w.find('[data-field-help="network_train_unet_only"]').exists()).toBe(true)

    await w.get(`${toggle} input`).setValue(false)
    expect(store.config.network_arguments.network_train_unet_only).toBe(false)
    expect(w.get(te).element).toHaveProperty('disabled', false)
    expect(w.find(curve).exists()).toBe(true)
    await w.get(`${toggle} input`).setValue(true)
    expect(w.get(te).element).toHaveProperty('disabled', true)
    expect(w.find(curve).exists()).toBe(false)
    expect(store.config.training_arguments.text_encoder_lr).toBe(0.00002)

    delete store.config.network_arguments.network_module
    await flushPromises()
    expect(w.find(toggle).exists()).toBe(false)
    expect(w.get(te).element).toHaveProperty('disabled', false)
    expect(w.find(curve).exists()).toBe(true)
    store.architecture = 'krea2'
    await flushPromises()
    expect(w.find(toggle).exists()).toBe(false)
    expect(w.find(te).exists()).toBe(false)
    expect(w.find(curve).exists()).toBe(false)
  })

  it('offers Muon only for Anima full fine-tuning and preserves the previous optimizer', async () => {
    const store = useEditorStore()
    store.architecture = 'anima'
    store.config = { network_arguments: {}, training_arguments: { optimizer_type: 'AdamW' } }
    const w = mount(TrainingPanel)
    wrappers.push(w)
    const toggle = '[data-tt-field="use_muon"] input'
    await w.get(toggle).setValue(true)
    expect(store.config.training_arguments.use_muon).toBe(true)
    expect(store.config.training_arguments.optimizer_type).toBe('AdamW')
    expect(w.find('[data-tt-field="optimizer_type"]').exists()).toBe(false)
    await w.get(toggle).setValue(false)
    expect(w.find('[data-tt-field="optimizer_type"]').exists()).toBe(true)
    store.config.network_arguments.network_module = 'networks.lora_anima'
    await flushPromises()
    expect(w.find(toggle).exists()).toBe(false)
  })

  it('renders RunTimeline and LearningRateControl across Anima, Krea 2, and MOSS without mutating config', () => {
    for (const arch of ['anima', 'krea2', 'moss_image']) {
      const store = useEditorStore()
      store.name = `job-${arch}`
      store.architecture = arch
      store.config = arch === 'krea2' ? Krea2.defaults() : arch === 'moss_image' ? Moss.defaults() : { training_arguments: { learning_rate: 0.00005, lr_scheduler: 'cosine_with_restarts', lr_scheduler_num_cycles: 3 } }
      const before = JSON.stringify(store.config)
      const w = mount(TrainingPanel)
      wrappers.push(w)
      expect(w.find('.tt-chart-svg').exists(), arch).toBe(true)
      expect(w.find('.tt-gauge[role="slider"]').exists(), arch).toBe(true)
      expect(w.find('button[aria-label="增大 Learning Rate"]').exists(), arch).toBe(true)
      expect(w.find('button[aria-label="减小 Learning Rate"]').exists(), arch).toBe(true)
      expect(JSON.stringify(store.config), arch).toBe(before)
    }
  })

  it('updates learning_rate via +/- steppers and validates non-positive values', async () => {
    const store = useEditorStore()
    store.name = 'lr-test'
    store.architecture = 'anima'
    store.config = { training_arguments: { learning_rate: 0.00005 } }
    const w = mount(TrainingPanel)
    wrappers.push(w)

    await w.get('button[aria-label="增大 Learning Rate"]').trigger('click')
    expect(store.config.training_arguments.learning_rate).toBeCloseTo(0.00006, 9)

    await w.get('button[aria-label="减小 Learning Rate"]').trigger('click')
    expect(store.config.training_arguments.learning_rate).toBeCloseTo(0.00005, 9)

    const input = w.get('.tt-lr-input')
    await input.setValue('-1')
    expect(Object.keys(store.fieldErrors).length).toBe(1)
    expect(w.find('.tt-lr-field .error').text()).toContain('必须大于 0')

    await input.setValue('1e-4')
    expect(store.config.training_arguments.learning_rate).toBeCloseTo(0.0001, 9)
    expect(Object.keys(store.fieldErrors).length).toBe(0)
  })

  it.each(['anima', 'krea2'])('shows Restart Cycles for cosine_with_min_lr in %s and updates timeline', async (arch) => {
    const store = useEditorStore()
    store.name = `min-lr-${arch}`
    store.architecture = arch
    if (arch === 'krea2') {
      store.config = Krea2.defaults()
      store.config.training_arguments.lr_scheduler = 'cosine_with_min_lr'
    } else {
      store.config = { training_arguments: { learning_rate: 0.00005, lr_scheduler: 'cosine_with_min_lr' } }
    }
    const before = JSON.stringify(store.config)
    const w = mount(TrainingPanel)
    wrappers.push(w)

    expect(w.find('[data-tt-field="lr_scheduler_num_cycles"]').exists()).toBe(true)
    expect(w.find('[data-tt-field="lr_scheduler_min_lr_ratio"]').exists()).toBe(true)
    expect(JSON.stringify(store.config)).toBe(before)

    const cyclesInput = w.get('[data-tt-field="lr_scheduler_num_cycles"] input')
    await cyclesInput.setValue('3')
    expect(store.config.training_arguments.lr_scheduler_num_cycles).toBe(3)
    expect(w.find('.tt-recipe-bar').text()).toContain('cosine×3 (min 0)')
    expect(w.find('.tt-chart-svg').text()).toContain('cosine_with_min_lr · 3 cycles')

    store.config.training_arguments.lr_scheduler = 'cosine'
    await flushPromises()
    expect(w.find('[data-tt-field="lr_scheduler_num_cycles"]').exists()).toBe(false)
    expect(w.find('[data-tt-field="lr_scheduler_min_lr_ratio"]').exists()).toBe(false)

    store.config.training_arguments.lr_scheduler = 'cosine_with_restarts'
    await flushPromises()
    expect(w.find('[data-tt-field="lr_scheduler_num_cycles"]').exists()).toBe(true)
    expect(w.find('[data-tt-field="lr_scheduler_min_lr_ratio"]').exists()).toBe(false)
  })

  it('renders cosine_with_restarts timeline with N decay cycles and N - 1 vertical hard restarts', async () => {
    const store = useEditorStore()
    store.name = 'restarts-timeline'
    store.architecture = 'anima'
    store.config = {
      training_arguments: {
        learning_rate: 0.0001,
        lr_scheduler: 'cosine_with_restarts',
        lr_scheduler_num_cycles: 5,
        lr_warmup_steps: 0,
      },
    }
    const w = mount(TrainingPanel)
    wrappers.push(w)

    expect(w.find('.tt-chart-svg').text()).toContain('cosine_with_restarts · 5 周期（4 次重启）')
    expect(w.find('.tt-recipe-bar').text()).toContain('cosine×5（重启4次）')
    const path5 = w.findAll('.tt-chart-svg path.tt-hit-stroke').at(-1)!.attributes('d')!
    expect(path5.match(/L([\d.]+),166\.0 L\1,32\.0/g)).toHaveLength(4)

    store.config.training_arguments.lr_scheduler_num_cycles = 1
    await flushPromises()
    expect(w.find('.tt-chart-svg').text()).toContain('cosine_with_restarts · 1 周期（0 次重启）')
    const path1 = w.findAll('.tt-chart-svg path.tt-hit-stroke').at(-1)!.attributes('d')!
    expect(path1.match(/L([\d.]+),166\.0 L\1,32\.0/g)).toBeNull()
    const annText = w.findAll('.tt-chart-svg text.primary-ink').at(0)!
    const annX = Number(annText.attributes('x'))
    expect(annX).toBeGreaterThanOrEqual(58)
    expect(annX).toBeLessThanOrEqual(960)
  })

  it('exposes Krea 2 ConvRot INT8, Block Swap H2D-only, compile and CUDA controls with help tooltips', async () => {
    const store = useEditorStore()
    store.name = 'krea2-opt'
    store.architecture = 'krea2'
    store.config = Krea2.defaults()
    const w = mount(TrainingPanel)
    wrappers.push(w)

    // Defaults: FP8 on, ConvRot off, H2D-only on, pinned memory off, compile off
    expect(w.get('[data-tt-field="fp8_scaled"] input').element).toHaveProperty('checked', true)
    expect(w.get('[data-tt-field="convrot_int8"] input').element).toHaveProperty('checked', false)
    expect(w.find('[data-tt-field="convrot_int8_bwd"]').exists()).toBe(false)
    expect(w.find('[data-tt-field="convrot_lora_fusion"]').exists()).toBe(false)
    expect(w.get('[data-tt-field="block_swap_h2d_only"] input').element).toHaveProperty('checked', true)
    expect(w.get('[data-tt-field="block_swap_ring_size"] input').element).toHaveProperty('value', '2')
    expect(w.get('[data-tt-field="use_pinned_memory_for_block_swap"] input').element).toHaveProperty('checked', false)
    expect(w.find('[data-tt-field="compile_mode"]').exists()).toBe(false)

    // Mutual exclusion between FP8 and ConvRot INT8
    await w.get('[data-tt-field="convrot_int8"] input').setValue(true)
    expect(store.config.training_arguments.convrot_int8).toBe(true)
    expect(store.config.training_arguments.fp8_base).toBe(false)
    expect(store.config.training_arguments.fp8_scaled).toBe(false)
    expect(w.find('[data-tt-field="convrot_int8_bwd"]').exists()).toBe(true)
    expect(w.find('[data-field-help="convrot_lora_fusion"]').exists()).toBe(true)
    await w.get('[data-tt-field="convrot_lora_fusion"] input').setValue(true)
    expect(store.config.training_arguments.convrot_lora_fusion).toBe(true)
    Krea2.validate(store.config)
    await w.get('[data-tt-field="convrot_int8_bwd"] select').setValue('int8')
    expect(store.config.training_arguments.convrot_int8_bwd).toBe('int8')
    Krea2.validate(store.config)

    // Switching back to FP8 disables ConvRot INT8 and resets backward mode
    await w.get('[data-tt-field="fp8_scaled"] input').setValue(true)
    expect(store.config.training_arguments.convrot_int8).toBe(false)
    expect(store.config.training_arguments.convrot_int8_bwd).toBe('bf16')
    expect(store.config.training_arguments.convrot_lora_fusion).toBe(false)
    Krea2.validate(store.config)

    // Expand compile options & toggle CUDA flags
    await w.get('[data-tt-field="compile"] input').setValue(true)
    expect(w.find('[data-tt-field="compile_backend"]').exists()).toBe(true)
    await w.get('[data-tt-field="compile_mode"] select').setValue('max-autotune-no-cudagraphs')
    await w.get('[data-tt-field="compile_dynamic"] select').setValue('false')
    await w.get('[data-tt-field="compile_cache_size_limit"] input').setValue('64')
    await w.get('[data-tt-field="compile_fullgraph"] input').setValue(true)
    await w.get('[data-tt-field="cuda_allow_tf32"] input').setValue(true)
    await w.get('[data-tt-field="cuda_cudnn_benchmark"] input').setValue(true)
    Krea2.validate(store.config)

    for (const helpKey of [
      'fp8_scaled', 'convrot_int8', 'block_swap_h2d_only', 'block_swap_ring_size',
      'use_pinned_memory_for_block_swap', 'compile', 'compile_backend', 'compile_mode',
      'compile_dynamic', 'compile_cache_size_limit', 'compile_fullgraph', 'cuda_allow_tf32', 'cuda_cudnn_benchmark',
    ]) {
      expect(w.find(`[data-field-help="${helpKey}"]`).exists(), helpKey).toBe(true)
    }

    // Disabling gradient checkpointing also turns off H2D-only block swap
    await w.get('[data-tt-field="gradient_checkpointing"] input').setValue(false)
    expect(store.config.training_arguments.block_swap_h2d_only).toBe(false)
    expect(w.get('[data-tt-field="block_swap_h2d_only"] input').element).toHaveProperty('disabled', true)
    Krea2.validate(store.config)
  })
})
