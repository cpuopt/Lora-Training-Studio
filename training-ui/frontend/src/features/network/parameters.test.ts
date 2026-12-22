// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import Field from '@/components/forms/ConfigField.vue'
import { Krea2 } from '@/domain/training'
import { api } from '@/services/api'
import { useEditorStore } from '@/stores/editor'
import NetworkPanel from './NetworkPanel.vue'
import KreaLayerEditor from './KreaLayerEditor.vue'
import TrainingPanel from '../training/TrainingPanel.vue'
import MultiGpuPanel from '../multi-gpu/MultiGpuPanel.vue'
vi.mock('@/services/api', () => ({
  api: vi.fn(async () => ({ block_count:1, layers:['blocks.0.self_attn.q_proj'] })),
  jobUrl: (name: string, suffix = '') => `/api/jobs/${encodeURIComponent(name)}${suffix}`,
}))

function field(wrapper: VueWrapper, label: string) {
  const match = wrapper.findAllComponents(Field).find(item => item.props('label') === label)
  if (!match) throw Error(`Field not found: ${label}`)
  return match
}
function select(wrapper: VueWrapper, label: string) {
  const match = wrapper.findAll('label').find(item => item.text().startsWith(label) && item.find('select').exists())
  if (!match) throw Error(`Select not found: ${label}`)
  return match.find('select')
}

describe('parameter components preserve complete documents', () => {
  beforeEach(() => { setActivePinia(createPinia()) })
  it('supports Krea 2 presets, type overrides and individual filtered edits', async () => {
    const store = useEditorStore()
    store.architecture = 'krea2'; store.config = Krea2.defaults()
    const n = store.config.network_arguments
    const wrapper = mount(NetworkPanel)
    const editor = wrapper.getComponent(KreaLayerEditor)
    const preset = select(wrapper, '训练层预设')
    for (const key of ['attn-mlp', 'attn-only', 'blocks', 'full']) {
      await preset.setValue(key)
      expect(n.layer_preset ?? 'full').toBe(key)
      expect(editor.get('[role=status]').text()).toContain(Krea2.layerPreset(key).length + ' /')
      expect(n.layer_selection).toBeUndefined()
    }
    await editor.get('[aria-label="attn.wq rank"]').setValue(8)
    expect(n.layer_overrides['blocks.0.attn.wq']).toEqual({rank:8})
    expect(n.layer_overrides['blocks.1.attn.wq']).toEqual({rank:8})
    expect(editor.get('[aria-label="attn.wq alpha"]').attributes('placeholder')).toBe('8')
    await select(wrapper, '配置模式').setValue('layer')
    await editor.get('input[type=search]').setValue('blocks.0.attn.wq')
    expect(editor.findAll('.row')).toHaveLength(1)
    await editor.get('[aria-label="blocks.0.attn.wq alpha"]').setValue(4)
    expect(n.layer_overrides['blocks.0.attn.wq']).toEqual({rank:8,alpha:4})
    Krea2.validate(store.config)
    await editor.get('[aria-label="blocks.0.attn.wq 训练"]').setValue(false)
    expect(n.layer_preset).toBe('custom')
    expect(n.layer_selection).not.toContain('blocks.0.attn.wq')
    expect(n.layer_selection).toContain('blocks.1.attn.wq')
    expect(n.layer_overrides['blocks.0.attn.wq']).toBeUndefined()
    Krea2.validate(store.config)
    await select(wrapper, '配置模式').setValue('type')
    expect((editor.get('[aria-label="attn.wq 训练"]').element as HTMLInputElement).indeterminate).toBe(true)
    await preset.setValue('attn-only')
    expect(n.layer_selection).toBeUndefined()
    await editor.get('button').trigger('click')
    expect(n.layer_overrides).toBeUndefined()
    expect(n.layer_preset).toBeUndefined()
    wrapper.unmount()
  })
  it('keeps manual filters until explicitly cleared and respects locked state', async () => {
    const store = useEditorStore()
    store.config = Krea2.defaults()
    const network = store.config.network_arguments
    network.network_args = ['include_patterns=["attn"]', 'rank_dropout=0.1', 'exclude_patterns=["gate"]']
    const wrapper = mount(KreaLayerEditor, {props:{network, disabled:true}})
    expect(wrapper.find('select').exists()).toBe(false)
    expect(wrapper.get('button').attributes('disabled')).toBeDefined()
    await wrapper.setProps({disabled:false})
    await wrapper.get('button').trigger('click')
    expect(network.network_args).toEqual(['rank_dropout=0.1'])
    await wrapper.findAll('button').find(b => b.text() === '取消当前结果')!.trigger('click')
    expect(network.layer_selection).toEqual([])
    expect(wrapper.get('[role=alert]').text()).toContain('至少选择')
    await wrapper.setProps({disabled:true})
    expect(wrapper.get('select').attributes('disabled')).toBeDefined()
    expect(wrapper.findAll('button,input[type=checkbox],input[type=number]').every(el => el.attributes('disabled') !== undefined)).toBe(true)
    wrapper.unmount()
  })
  it('disables ConvRot LoRA fusion when switching a Krea 2 task to LoKr', async () => {
    const store = useEditorStore()
    store.architecture = 'krea2'; store.config = Krea2.defaults()
    Object.assign(store.config.training_arguments, { fp8_base:false, fp8_scaled:false, convrot_int8:true, convrot_lora_fusion:true })
    const wrapper = mount(NetworkPanel)
    await select(wrapper, '训练层预设').setValue('attn-only')
    await wrapper.get('[aria-label="attn.wq rank"]').setValue(4)
    await select(wrapper,'Network Module').setValue(Krea2.LOKR_MODULE)
    expect(wrapper.findComponent(KreaLayerEditor).exists()).toBe(false)
    expect(store.config.network_arguments.layer_preset).toBeUndefined()
    expect(store.config.network_arguments.layer_overrides).toBeUndefined()
    expect(store.config.training_arguments.convrot_lora_fusion).toBe(false)
    Krea2.validate(store.config)
    wrapper.unmount()
  })
  it('selects the Krea resume source and mode from available state files', async () => {
    const store = useEditorStore()
    store.name = 'kana'; store.architecture = 'krea2'; store.config = Krea2.defaults()
    vi.mocked(api).mockResolvedValueOnce([
      { name:'a', file:'a.safetensors', state:null, epoch:12, steps:600 },
      { name:'b', file:'b.safetensors', state:'b-state', epoch:18, steps:900 },
    ])
    const wrapper = mount(NetworkPanel)
    await flushPromises()
    const mode = select(wrapper,'续训模式')
    await wrapper.get('[data-resume-file="a.safetensors"]').trigger('click')
    expect(store.config.network_arguments).toMatchObject({resume:'a.safetensors',resume_mode:'weights'})
    expect(mode.find('option[value="full"]').attributes('disabled')).toBeDefined()
    await wrapper.get('[data-resume-file="b.safetensors"]').trigger('click')
    expect(store.config.network_arguments).toMatchObject({resume:'b-state',resume_mode:'full'})
    await mode.setValue('weights')
    expect(store.config.network_arguments).toMatchObject({resume:'b-state',resume_mode:'weights'})
    await wrapper.get('.rt-clear').trigger('click')
    expect(store.config.network_arguments.resume).toBeUndefined()
    expect(store.config.network_arguments.resume_mode).toBe('full')
    wrapper.unmount()
  })
  it('reading defaults does not create omitted sections or overwrite values', async () => {
    const store = useEditorStore()
    store.config = { architecture:'lumina', training_arguments:{ learning_rate:0.0001, custom:0 } }
    store.architecture = 'lumina'; store.registry = { architectures:{ lumina:{ training_section:'lumina_arguments' } } }
    const before = JSON.stringify(store.config)
    const wrapper = mount(TrainingPanel)
    expect(JSON.stringify(store.config)).toBe(before)
    await field(wrapper,'Flow Shift').find('input').setValue('6')
    expect(store.config.lumina_arguments).toEqual({ discrete_flow_shift:6 })
    expect(store.config.anima_arguments).toBeUndefined()
    wrapper.unmount()
  })
  it('clearing a dedicated LoKR factor removes that token while retaining unrelated arguments', async () => {
    const store = useEditorStore()
    store.config = { training_arguments:{}, network_arguments:{ network_module:'networks.lokr', network_dim:32, network_alpha:32, network_args:['factor=3','custom=false'] } }
    const wrapper = mount(NetworkPanel)
    expect(wrapper.text()).toContain('65,540')
    await field(wrapper,'LoKR Factor').find('input').setValue('')
    expect(store.config.network_arguments.network_args).toEqual(['custom=false'])
    wrapper.unmount()
  })
  it('Krea full mode disables rank and calculates full factors without unsupported Anima fields', async () => {
    const store = useEditorStore()
    store.architecture = 'krea2'; store.config = Krea2.defaults()
    store.config.network_arguments.network_module = Krea2.LOKR_MODULE
    store.config.network_arguments.network_args = ['factor=16']
    const wrapper = mount(NetworkPanel)
    await field(wrapper,'Full Matrix').find('input').setValue(true)
    expect(field(wrapper,'Network Dim (Rank)').find('input').attributes('disabled')).toBeDefined()
    expect(wrapper.text()).toContain('147,712')
    expect(wrapper.text()).not.toContain('Use DoKr')
    expect(store.config.network_arguments.network_args).toEqual(['factor=16','full_matrix=true'])
    wrapper.unmount()
  })
  it('keeps adapter settings across a full-finetune tab unmount/remount', async () => {
    const store = useEditorStore()
    store.config = { training_arguments:{}, network_arguments:{ network_module:'networks.lokr', network_dim:64, network_args:['factor=3'], resume:'state' } }
    let wrapper = mount(NetworkPanel)
    await select(wrapper,'Training Type').setValue('full_finetune')
    expect(store.config.network_arguments).toEqual({ resume:'state' })
    wrapper.unmount(); wrapper = mount(NetworkPanel)
    await select(wrapper,'Training Type').setValue('lora')
    expect(store.config.network_arguments).toEqual({ network_module:'networks.lokr', network_dim:64, network_args:['factor=3'], resume:'state' })
    wrapper.unmount()
  })
  it('edits layer-type ranks and reloads their inventory through the shared API', async () => {
    const store = useEditorStore()
    store.config = { training_arguments:{}, network_arguments:{ network_module:'networks.lora_anima', network_dim:32, network_alpha:32 } }
    const wrapper = mount(NetworkPanel)
    const toggle = wrapper.findAll('label').find(item => item.text().includes('高级分层设置'))!
    await toggle.find('input').setValue(true); await flushPromises()
    await wrapper.get('input[aria-label="self_attn rank"]').setValue('16')
    const token = store.config.network_arguments.network_args.find((arg: string) => arg.startsWith('layer_configs='))
    expect(JSON.parse(token.slice(token.indexOf('=') + 1)).types.self_attn.rank).toBe(16)
    expect(wrapper.text()).toContain('1 个可配置层')
    wrapper.unmount()
  })
  it('selects exactly one Krea GPU from the automatic state', async () => {
    const store = useEditorStore()
    store.architecture = 'krea2'; store.config = Krea2.defaults()
    store.gpus = [{ index:0,name:'First',memory:'16GB' }, { index:1,name:'Second',memory:'16GB' }]
    const wrapper = mount(MultiGpuPanel)
    await wrapper.findAll('.gpu-card input')[1]!.setValue(true)
    expect(store.config.gpu_ids).toBe('1')
    await wrapper.findAll('.gpu-card input')[0]!.setValue(true)
    expect(store.config.gpu_ids).toBe('0')
    expect(store.config.training_arguments.multigpu_mode).toBeUndefined()
    wrapper.unmount()
  })
})
