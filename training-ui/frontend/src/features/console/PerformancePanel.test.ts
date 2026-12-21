import { mount, flushPromises } from '@vue/test-utils'
import { reactive } from 'vue'
import { it, expect, vi } from 'vitest'
const mocked = vi.hoisted(()=>({api:vi.fn()}))
vi.mock('@/services/api',()=>({api:mocked.api,jobUrl:(j:string,s:string)=>'/api/jobs/'+j+s}))
const state=reactive({running:false,connected:true,perfDelta:null as any})
vi.mock('@/stores/editor',()=>({useEditorStore:()=>state}))
import PerformancePanel from './PerformancePanel.vue'

it('keeps live frames when history has stopped and hides stale elapsed time',async()=>{
  const start=Date.now()-80000
  const meta={runId:'locked',start,settings:{mode:'light'},status:'running',cursor:2,primary:0}
  const events=[
    {cursor:1,type:'stage',phase:'data_wait',step:41,tsMs:start+1000},
    {cursor:2,type:'resource',primary:0,tsMs:start+1100,gpus:[{index:0}]}
  ]
  mocked.api.mockImplementation(async(url:string)=>url.endsWith('runs')?[meta]:{events,nextCursor:2,hasMore:false})
  const w=mount(PerformancePanel,{props:{job:'test',eventsOnly:false}})
  await flushPromises()
  expect(w.text()).toContain('监控数据未更新')
  expect(w.text()).not.toContain('当前更新已持续')
  state.perfDelta={job:'test',meta:{...meta,cursor:99,storageError:'历史写入失败'},events:[
    {cursor:99,type:'resource',primary:0,tsMs:Date.now()-100,gpus:[{index:0,pcieRxMBps:123}]}
  ]}
  await flushPromises()
  expect(w.text()).toContain('123.0 MB/s')
  expect(w.text()).not.toContain('当前更新已持续')
  expect(w.text()).not.toContain('监控数据未更新')
  w.unmount()
  state.perfDelta=null
})

it('loads history, distinguishes zero from missing, opens the event window and ignores other jobs',async()=>{
  const start=Date.now()-180000
  const meta={runId:'demo',start,settings:{mode:'light'},status:'completed',cursor:4,end:start+180000,n:1,primary:0}
  const events=[
    {cursor:1,type:'stage',phase:'data_wait',step:496,tsMs:start+1000},
    {cursor:2,type:'stage',phase:'backward',step:496,tsMs:start+3000},
    {cursor:3,type:'alert',code:'R01',on:true,phase:'backward',tsMs:start+123000,reason:'更新未完成'},
    {cursor:4,type:'resource',primary:0,tsMs:start+125000,gpus:[{index:0,pcieRxMBps:0,pcieTxMBps:null}]}
  ]
  mocked.api.mockImplementation(async(url:string)=>url.endsWith('runs')?[meta]:{events,nextCursor:4,hasMore:false})
  const w=mount(PerformancePanel,{props:{job:'test',eventsOnly:false}})
  await flushPromises()
  expect(w.text()).toContain('反向')
  expect(w.text()).toContain('0.0 MB/s')
  expect(w.text()).toContain('PCIe TX—')
  expect(w.findAll('a')[0].attributes('href')).toContain('/test/perf/demo/export')
  state.perfDelta={job:'other',meta:{runId:'other'}}
  await w.setProps({eventsOnly:true});await flushPromises()
  expect(w.text()).toContain('更新未完成')
  await w.get('.event').trigger('click')
  expect(w.emitted('inspect')).toHaveLength(1)
  await w.setProps({eventsOnly:false});await flushPromises()
  expect(w.text()).toContain('返回最新')
  w.unmount()
})

it('shows full run by default and supports zoom + range slider across entire timeline',async()=>{
  const start=1_700_000_000_000
  const duration=40*60*1000 // 40 minutes (> old 15m default)
  const meta={runId:'longrun',start,end:start+duration,settings:{mode:'detail',swap:16},status:'completed',cursor:4,n:2,primary:0}
  const events=[
    {cursor:1,type:'stage',phase:'init',step:0,tsMs:start+1000},
    {cursor:2,type:'step',step:1,bucket:'1024x1024',wallMs:8800,tsMs:start+60000,hostMs:{forward:2700}},
    {cursor:3,type:'stage',phase:'vae',step:50,tsMs:start+20*60*1000},
    {cursor:4,type:'step',step:61,bucket:'1024x1024',wallMs:19000,tsMs:start+duration-1000,hostMs:{forward:5400}},
  ]
  mocked.api.mockReset()
  mocked.api.mockImplementation(async(url:string)=>url.endsWith('runs')?[meta]:{events,nextCursor:4,hasMore:false})
  const w=mount(PerformancePanel,{props:{job:'test',eventsOnly:false}})
  await flushPromises()

  // Initial load requests full run from start (fromMs=0)
  const eventCalls=mocked.api.mock.calls.map(c=>String(c[0])).filter(u=>u.includes('/events'))
  expect(eventCalls[0]).toContain('fromMs=0')

  // Full run: selected-time slider covers full 40 minutes, range slider disabled at 100%
  const scrub=w.get('input[aria-label="选中时间"]')
  const range=w.get('input[aria-label="显示范围"]')
  expect(Number(scrub.attributes('min'))).toBe(start)
  expect(Number(scrub.attributes('max'))).toBe(start+duration)
  expect(range.attributes('disabled')).toBeDefined()

  // Zoom in (halves 40m -> 20m): range slider becomes active and pans to earliest half
  await w.get('button[aria-label="放大时间范围"]').trigger('click')
  expect(range.attributes('disabled')).toBeUndefined()
  expect(Number(range.attributes('min'))).toBe(start)
  expect(Number(range.attributes('max'))).toBe(start+duration/2)

  // Pan to the beginning of the run via range slider
  await range.setValue(String(start))
  expect(Number(scrub.attributes('min'))).toBe(start)
  expect(Number(scrub.attributes('max'))).toBe(start+duration/2)

  // Scrub to early step at start+60000 and verify earlier step data is shown
  await scrub.setValue(String(start+65000))
  expect(w.text()).toContain('8.80 s')

  // Reset to full run
  await w.get('button[aria-label="显示全部时段"]').trigger('click')
  expect(Number(scrub.attributes('min'))).toBe(start)
  expect(Number(scrub.attributes('max'))).toBe(start+duration)
  expect(range.attributes('disabled')).toBeDefined()
  w.unmount()
})
