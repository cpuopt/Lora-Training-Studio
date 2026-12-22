import { afterEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import SampleViewer from './SampleViewer.vue'

afterEach(() => { document.body.style.overflow = ''; vi.restoreAllMocks() })
function open() {
  const wrapper = mount(SampleViewer,{attachTo:document.body,props:{image:{name:'example.png',path:'/example.png',mtime:1},metadata:'actual parameters',index:0,count:2}})
  const stage = document.querySelector<HTMLElement>('.viewer-stage')!
  Object.defineProperties(stage,{clientWidth:{value:1024,configurable:true},clientHeight:{value:724,configurable:true}})
  const img = document.querySelector<HTMLImageElement>('.viewer-stage img')!
  Object.defineProperties(img,{naturalWidth:{value:1000,configurable:true},naturalHeight:{value:1400,configurable:true}})
  img.dispatchEvent(new Event('load'))
  return {wrapper,stage}
}
describe('sample image viewport', () => {
  it('zooms around the cursor, isolates wheel events, and restores body scroll', async () => {
    document.body.style.overflow = 'auto'
    const {wrapper,stage} = open()
    await flushPromises()
    const before = Number(stage.dataset.scale)
    const event = new WheelEvent('wheel',{deltaY:-120,clientX:200,clientY:150,bubbles:true,cancelable:true})
    stage.dispatchEvent(event)
    await flushPromises()
    expect(event.defaultPrevented).toBe(true)
    expect(Number(stage.dataset.scale)).toBeGreaterThan(before)
    expect(stage.dataset.pan).not.toBe('0,0')
    const zoomed = stage.dataset.scale
    document.querySelector('.viewer-inspector')!.dispatchEvent(new WheelEvent('wheel',{deltaY:120,bubbles:true}))
    await flushPromises()
    expect(stage.dataset.scale).toBe(zoomed)
    expect(document.body.style.overflow).toBe('hidden')
    wrapper.unmount()
    expect(document.body.style.overflow).toBe('auto')
  })
  it('supports fit, actual size, keyboard navigation and image-change reset', async () => {
    const {wrapper,stage} = open()
    await flushPromises()
    document.querySelectorAll<HTMLButtonElement>('.viewer-zoom button')[3]!.click()
    await flushPromises()
    expect(Number(stage.dataset.scale)).toBe(1)
    document.dispatchEvent(new KeyboardEvent('keydown',{key:'0'}))
    await flushPromises()
    expect(Number(stage.dataset.scale)).toBeCloseTo(.5)
    document.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}))
    expect(wrapper.emitted('navigate')).toEqual([['ArrowRight']])
    document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'}))
    expect(wrapper.emitted('close')).toHaveLength(1)
    await wrapper.setProps({image:{name:'next.png',path:'/next.png',mtime:2}})
    const next = document.querySelector<HTMLImageElement>('.viewer-stage img')!
    Object.defineProperties(next,{naturalWidth:{value:1400},naturalHeight:{value:800}})
    next.dispatchEvent(new Event('load'))
    await flushPromises()
    expect(Number(stage.dataset.scale)).toBeCloseTo(1000/1400)
    expect(stage.dataset.pan).toBe('0,0')
    wrapper.unmount()
  })
  it('closes when clicking the translucent backdrop outside the image', async () => {
    const { wrapper, stage } = open()
    await flushPromises()
    const img = document.querySelector<HTMLImageElement>('.viewer-stage img')!
    vi.spyOn(img, 'getBoundingClientRect').mockReturnValue({
      left: 300, top: 100, right: 700, bottom: 600, width: 400, height: 500, x: 300, y: 100, toJSON: () => ({}),
    } as DOMRect)
    stage.dispatchEvent(new PointerEvent('pointerdown', { button: 0, pointerId: 1, clientX: 50, clientY: 50, bubbles: true }))
    stage.dispatchEvent(new PointerEvent('pointerup', { button: 0, pointerId: 1, clientX: 50, clientY: 50, bubbles: true }))
    await flushPromises()
    expect(wrapper.emitted('close')).toHaveLength(1)
    wrapper.unmount()
  })
  it('copies image to clipboard via Ctrl+C shortcut', async () => {
    const write = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { write }, configurable: true })
    class MockClipboardItem {
      data: Record<string, Blob>
      constructor(data: Record<string, Blob>) { this.data = data }
    }
    vi.stubGlobal('ClipboardItem', MockClipboardItem)
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, blob: async () => new Blob(['png'], { type: 'image/png' }) }))
    const { wrapper } = open()
    await flushPromises()
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'c', ctrlKey: true }))
    await flushPromises()
    expect(write).toHaveBeenCalledTimes(1)
    expect(document.querySelector('.viewer-notice')?.textContent).toContain('已复制图片到剪贴板')
    vi.unstubAllGlobals()
    wrapper.unmount()
  })
})
