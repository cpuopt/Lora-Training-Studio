import { mount } from '@vue/test-utils'
import { reactive } from 'vue'
import { expect, it, vi } from 'vitest'
const store=reactive({
  name:'demo', architecture:'krea2', running:false, connected:true, logs:'',
  config:{krea2_arguments:{} as Record<string,unknown>},
})
vi.mock('@/stores/editor',()=>({useEditorStore:()=>store}))
import ConsolePanel from './ConsolePanel.vue'

it.each(['anima','moss_image'])('lazily persists %s monitoring without Krea options', async architecture => {
  store.architecture = architecture
  store.running = false
  store.config = {} as typeof store.config
  const wrapper = mount(ConsolePanel)
  expect(store.config).toEqual({})
  await wrapper.get('select[aria-label="性能记录"]').setValue('detail')
  await wrapper.get('.perf-settings input').setValue('12')
  expect(store.config).toEqual({performance_arguments:{perf_mode:'detail',perf_start_step:12}})
  expect(wrapper.find('.perf-nav').exists()).toBe(true)
  wrapper.unmount()
  store.architecture = 'krea2'
  store.config = { krea2_arguments:{} }
})

it('leaves legacy tasks untouched, stores the requested detail window and locks during training',async()=>{
  const wrapper=mount(ConsolePanel)
  const select=wrapper.get('select[aria-label="性能记录"]')
  expect((select.element as HTMLSelectElement).value).toBe('off')
  expect(store.config.krea2_arguments).toEqual({})
  await select.setValue('detail')
  await wrapper.get('.perf-settings input').setValue('451')
  expect(store.config.krea2_arguments).toEqual({perf_mode:'detail',perf_start_step:451})
  store.running=true
  await wrapper.vm.$nextTick()
  expect(select.attributes('disabled')).toBeDefined()
  expect(wrapper.get('.perf-settings input').attributes('disabled')).toBeDefined()
  wrapper.unmount()
})
