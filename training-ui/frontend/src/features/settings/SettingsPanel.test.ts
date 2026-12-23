import { flushPromises, mount } from '@vue/test-utils'
import { reactive } from 'vue'
import { beforeEach, expect, it, vi } from 'vitest'
const state=vi.hoisted(()=>({store:null as any,api:vi.fn()}))
vi.mock('@/stores/editor',()=>({useEditorStore:()=>state.store}))
vi.mock('@/services/api',()=>({api:state.api,jobUrl:(name:string,suffix='')=>`/api/jobs/${name}${suffix}`}))
vi.mock('@/components/forms/ConfigField.vue',()=>({default:{props:['object','field','label'],template:'<label>{{label}}<input :value="object[field]" @input="object[field]=$event.target.value"/></label>'}}))
import SettingsPanel from './SettingsPanel.vue'
beforeEach(()=>{state.store=reactive({globalConfig:{},registry:{architectures:{}},saveGlobal:vi.fn().mockResolvedValue(undefined)});state.api.mockReset().mockImplementation(async (url:string)=>url==='/api/annotations/providers'?[]:{installed:true})})
it('edits Krea 2 RAW and Turbo paths independently for all three precisions',async()=>{
  const keys=['raw','turbo'].flatMap(base=>['','_int8','_fp8'].map(suffix=>`krea2_${base}${suffix}_path`))
  state.store.registry.architectures.krea2={display_name:'Krea 2',global_paths:Object.fromEntries(keys.map(key=>[key,{label:key}]))}
  const wrapper=mount(SettingsPanel);await flushPromises()
  for(const key of keys) await wrapper.findAll('label').find(l=>l.text()===key)!.find('input').setValue(key+'.safetensors')
  await wrapper.findAll('button').find(b=>b.text()==='保存全局设置')!.trigger('click');await flushPromises()
  expect(state.store.saveGlobal).toHaveBeenCalledOnce()
  expect(state.store.globalConfig.model_paths).toEqual(Object.fromEntries(keys.map(key=>[key,key+'.safetensors'])))
  wrapper.unmount()
})
it('can open without a job and leaves absent global sections untouched until editing',async()=>{
  const wrapper=mount(SettingsPanel);await flushPromises()
  expect(state.store.globalConfig).toEqual({})
  const language=wrapper.findAll('label').find(l=>l.text().includes('训练日志语言'))!
  await language.find('input').setValue('en');await flushPromises()
  expect(state.store.globalConfig.ui.log_language).toBe('en')
  expect(state.store.globalConfig.model_paths).toBeUndefined()
  wrapper.unmount()
})
it('saves validated default estimate targets only on explicit save',async()=>{
  const wrapper=mount(SettingsPanel);await flushPromises()
  await wrapper.findAll('button').find(b=>b.text()==='保存全局设置')!.trigger('click');await flushPromises()
  expect(state.store.globalConfig.ui.lbai_targets.length).toBeGreaterThan(0)
  expect(state.store.saveGlobal).toHaveBeenCalledOnce();wrapper.unmount()
})
it('edits the isolated Anima/Lumina environment independently of other backends',async()=>{
  state.store.globalConfig={krea2_venv_path:'krea',moss_venv_path:'moss'}
  const wrapper=mount(SettingsPanel);await flushPromises()
  const environment=wrapper.findAll('label').find(l=>l.text().includes('Anima / Lumina Python 环境'))!
  await environment.find('input').setValue('/env/anima-lumina')
  expect(state.store.globalConfig.anima_lumina_venv_path).toBe('/env/anima-lumina')
  expect(state.store.globalConfig.krea2_venv_path).toBe('krea')
  expect(state.store.globalConfig.moss_venv_path).toBe('moss')
  wrapper.unmount()
})
it('confirms reset, warns about unsaved edits, and reloads the same job only after success',async()=>{
  Object.assign(state.store,{name:'example',dirty:true,running:false,selectJob:vi.fn().mockResolvedValue(undefined)})
  const confirm=vi.spyOn(window,'confirm').mockReturnValue(false)
  const wrapper=mount(SettingsPanel);await flushPromises()
  const reset=wrapper.findAll('button').find(b=>b.text()==='恢复模板默认配置')!
  await reset.trigger('click');await flushPromises()
  expect(confirm).toHaveBeenCalledWith(expect.stringContaining('未保存'))
  expect(state.api.mock.calls.some(c=>c[0].endsWith('/reset-config'))).toBe(false)
  confirm.mockReturnValue(true);await reset.trigger('click');await flushPromises()
  expect(state.api).toHaveBeenCalledWith('/api/jobs/example/reset-config',{method:'POST'})
  expect(state.store.selectJob).toHaveBeenCalledWith('example');wrapper.unmount()
})

it('orders settings chronologically starting with environment setup, supports search filter and history nav',async()=>{
  state.store.registry.architectures.anima={display_name:'Anima',global_paths:{dit_path:{label:'DiT Model Path'}}}
  const wrapper=mount(SettingsPanel);await flushPromises()

  // Default landing node is Stage 1: 环境准备 / 运行环境管理
  const breadcrumb=wrapper.find('nav[aria-label="breadcrumb"]')
  expect(breadcrumb.text()).toContain('环境准备')
  expect(breadcrumb.text()).toContain('运行环境管理')

  // Chronological group ordering: 环境准备 -> 模型路径 -> 图像标注 -> 训练与评测 -> 外观与系统
  const treeText=wrapper.find('aside[aria-label="全局设置导航树"]').text()
  const positions=['环境准备','模型路径','图像标注','训练与评测','外观与系统'].map(title=>treeText.indexOf(title))
  expect(positions.every(p=>p>=0)).toBe(true)
  expect(positions).toEqual([...positions].sort((a,b)=>a-b))

  // Click Anima node -> breadcrumb updates & scope switches to global save
  await wrapper.findAll('aside[aria-label="全局设置导航树"] button').find(b=>b.text().includes('Anima'))!.trigger('click')
  expect(wrapper.find('nav[aria-label="breadcrumb"]').text()).toContain('模型路径')
  expect(wrapper.find('nav[aria-label="breadcrumb"]').text()).toContain('Anima')

  // History back returns to 运行环境管理, forward returns to Anima
  await wrapper.get('button[aria-label="上一个设置项"]').trigger('click')
  expect(wrapper.find('nav[aria-label="breadcrumb"]').text()).toContain('运行环境管理')
  await wrapper.get('button[aria-label="下一个设置项"]').trigger('click')
  expect(wrapper.find('nav[aria-label="breadcrumb"]').text()).toContain('Anima')

  // Search filters tree items by keyword (e.g. GEMM -> GPU 性能测试)
  const searchInput=wrapper.get('aside[aria-label="全局设置导航树"] input[aria-label="搜索设置项"]')
  await searchInput.setValue('GEMM')
  expect(wrapper.find('aside[aria-label="全局设置导航树"]').text()).toContain('GPU 性能测试')
  expect(wrapper.find('aside[aria-label="全局设置导航树"]').text()).not.toContain('局域网访问')
  wrapper.unmount()
})
