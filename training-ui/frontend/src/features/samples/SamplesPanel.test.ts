import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { reactive } from 'vue'
import { flushPromises, mount } from '@vue/test-utils'
import SamplesPanel from './SamplesPanel.vue'

let state: any
const mocks = vi.hoisted(() => ({ api: vi.fn() }))

vi.mock('@/stores/editor', () => ({ useEditorStore: () => state }))
vi.mock('@/services/api', () => ({
  api: mocks.api,
  jobUrl: (name: string, suffix = '') => `/api/jobs/${encodeURIComponent(name)}${suffix}`,
}))

beforeAll(() => {
  if (typeof globalThis.ResizeObserver === 'undefined') {
    globalThis.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver
  }
})

describe('sample gallery interactions and isolation', () => {
  beforeEach(() => {
    state = reactive({ name: 'samples', runtimeTick: 0 })
    mocks.api.mockReset()
    localStorage.clear()
  })

  it('selects on single click, clears on empty-space click, and opens lightbox with metadata on double-click', async () => {
    const path = '/api/jobs/samples/samples/samples/example.png'
    mocks.api.mockImplementation(url =>
      Promise.resolve(
        url.endsWith('/metadata/samples/example.png')
          ? { parameters: 'test metadata' }
          : [{ path, name: 'example.png', mtime: 1 }],
      ),
    )
    const wrapper = mount(SamplesPanel, { attachTo: document.body })
    vi.spyOn(wrapper.element, 'getClientRects').mockReturnValue([{ width: 1000, height: 800 }] as unknown as DOMRectList)
    await flushPromises()

    const card = wrapper.get('.sample-card')
    await card.trigger('click')
    expect(card.classes()).toContain('selected')
    expect(document.querySelector('.sample-lightbox')).toBeNull()

    // Click empty gallery area clears selection
    const gallery = wrapper.get('.gallery')
    await gallery.trigger('mousedown', { button: 0, clientX: 10, clientY: 10 })
    document.dispatchEvent(new MouseEvent('mouseup', { clientX: 10, clientY: 10 }))
    await flushPromises()
    expect(card.classes()).not.toContain('selected')

    // Double-click opens lightbox and loads metadata
    await card.trigger('dblclick')
    await flushPromises()
    expect(mocks.api).toHaveBeenCalledWith(
      '/api/jobs/samples/metadata/samples/example.png',
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    )
    expect(document.querySelector('.sample-lightbox')?.textContent).toContain('test metadata')
    wrapper.unmount()
    expect(document.querySelector('.sample-lightbox')).toBeNull()
  })

  it('ignores late sample listings from the previous task', async () => {
    let finish: (value: any) => void = () => {}
    mocks.api.mockImplementation(url =>
      url === '/api/jobs/samples/samples'
        ? new Promise(resolve => { finish = resolve })
        : Promise.resolve([{ path: '/api/jobs/next/samples/new.png', name: 'new.png', mtime: 1 }]),
    )
    const wrapper = mount(SamplesPanel)
    state.name = 'next'
    await flushPromises()
    finish([{ path: '/api/jobs/samples/samples/old.png', name: 'old.png', mtime: 1 }])
    await flushPromises()
    expect(wrapper.text()).toContain('new.png')
    expect(wrapper.text()).not.toContain('old.png')
    wrapper.unmount()
  })

  it('filters Prompt tabs, searches, sorts, and resets filters on task change', async () => {
    mocks.api.mockResolvedValue([
      { path: '/a.png', name: 'task_e000001_00_20261115120000.png', mtime: 1 },
      { path: '/b.png', name: 'task_e000002_00_20261115120000.png', mtime: 2 },
      { path: '/c.png', name: 'task_e000001_01_20261115120000.png', mtime: 3 },
    ])
    const wrapper = mount(SamplesPanel)
    await flushPromises()

    const promptBtn = wrapper.findAll('.sample-filters button').find(b => b.text().startsWith('Prompt 1'))!
    await promptBtn.trigger('click')
    expect(wrapper.get('.gallery').classes()).toContain('single-prompt')
    expect(wrapper.findAll('.sample-card')).toHaveLength(2)

    await wrapper.get('input[type=search]').setValue('E02')
    expect(wrapper.findAll('.sample-card')).toHaveLength(1)
    expect(wrapper.get('.sample-card').attributes('data-sample-path')).toBe('/b.png')

    await wrapper.get('input[type=search]').setValue('')
    await wrapper.get('button[aria-label="最新优先"]').trigger('click')
    expect(wrapper.findAll('.sample-card')[0]!.attributes('data-sample-path')).toBe('/b.png')

    await wrapper.get('button[aria-label="最早优先"]').trigger('click')
    expect(wrapper.findAll('.sample-card')[0]!.attributes('data-sample-path')).toBe('/a.png')

    await wrapper.findAll('.sample-filters button')[0]!.trigger('click')
    expect(wrapper.findAll('.sample-card')).toHaveLength(3)
    expect(wrapper.get('.gallery').classes()).not.toContain('single-prompt')

    await promptBtn.trigger('click')
    state.name = 'next'
    await flushPromises()
    expect(wrapper.findAll('.sample-card')).toHaveLength(3)
    wrapper.unmount()
  })

  it('supports keyboard 0-5 ratings, hover quick preview, and split coexist preview', async () => {
    mocks.api.mockResolvedValue([
      { path: '/a.png', name: 'task_e000001_00_20261115120000.png', mtime: 1 },
      { path: '/b.png', name: 'task_e000002_00_20261115120000.png', mtime: 2 },
    ])
    const wrapper = mount(SamplesPanel, { attachTo: document.body })
    vi.spyOn(wrapper.element, 'getClientRects').mockReturnValue([{ width: 1000, height: 800 }] as unknown as DOMRectList)
    await flushPromises()

    const firstCard = wrapper.findAll('.sample-card')[0]!
    expect(firstCard.find('.delete-card').exists()).toBe(false)

    // Select & rate with keyboard 4 then clear with 0
    await firstCard.trigger('click')
    document.dispatchEvent(new KeyboardEvent('keydown', { key: '4' }))
    await flushPromises()
    expect(firstCard.findAll('.card-star.filled')).toHaveLength(4)

    document.dispatchEvent(new KeyboardEvent('keydown', { key: '0' }))
    await flushPromises()
    expect(firstCard.findAll('.card-star.filled')).toHaveLength(0)

    // Hover bottom-right quick zoom button triggers full quick preview and stays open while hovering preview card
    const zoomBtn = firstCard.get('.quick-zoom-btn')
    expect(zoomBtn.attributes('title')).toBeUndefined()
    await zoomBtn.trigger('mouseenter')
    const previewCard = document.querySelector<HTMLElement>('.hover-quick-card')!
    expect(document.querySelector('.hover-quick-preview img')?.getAttribute('src')).toBe('/a.png')
    await zoomBtn.trigger('mouseleave', { relatedTarget: previewCard })
    expect(document.querySelector('.hover-quick-preview')).not.toBeNull()
    previewCard.dispatchEvent(new MouseEvent('mouseleave', { bubbles: false }))
    await flushPromises()
    expect(document.querySelector('.hover-quick-preview')).toBeNull()

    // Toggle split coexist preview
    await wrapper.get('button[aria-label="分栏共存预览"]').trigger('click')
    expect(wrapper.find('.split-inspector').exists()).toBe(true)
    expect(wrapper.get('.split-inspector img').attributes('src')).toBe('/a.png')
    expect(wrapper.find('.split-inspector button[aria-label="浮层全屏预览"]').exists()).toBe(true)

    wrapper.unmount()
  })

  it('persists zoom size and sort preferences per task', async () => {
    mocks.api.mockResolvedValue([
      { path: '/new.png', name: 'new.png', mtime: 2 },
      { path: '/old.png', name: 'old.png', mtime: 1 },
    ])
    let wrapper = mount(SamplesPanel)
    await flushPromises()
    expect((wrapper.element as HTMLElement).style.getPropertyValue('--sample-size')).toBe('156px')

    await wrapper.get('button[aria-label="放大预览图"]').trigger('click')
    await wrapper.get('button[aria-label="最新优先"]').trigger('click')
    expect((wrapper.element as HTMLElement).style.getPropertyValue('--sample-size')).toBe('172px')
    expect(wrapper.get('.sample-card').attributes('data-sample-path')).toBe('/new.png')

    state.name = 'next'
    await flushPromises()
    expect((wrapper.element as HTMLElement).style.getPropertyValue('--sample-size')).toBe('156px')

    state.name = 'samples'
    await flushPromises()
    expect((wrapper.element as HTMLElement).style.getPropertyValue('--sample-size')).toBe('172px')
    expect(wrapper.get('.sample-card').attributes('data-sample-path')).toBe('/new.png')

    wrapper.unmount()
    wrapper = mount(SamplesPanel)
    await flushPromises()
    expect((wrapper.element as HTMLElement).style.getPropertyValue('--sample-size')).toBe('172px')
    wrapper.unmount()
  })
})
