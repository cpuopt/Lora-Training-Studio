import { flushPromises, mount } from '@vue/test-utils'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
const mocks = vi.hoisted(() => ({ api: vi.fn() }))
vi.mock('@/services/api', () => ({ api: mocks.api }))
import AnnotationSettings from './AnnotationSettings.vue'
beforeEach(() => { vi.useFakeTimers(); mocks.api.mockReset() })
afterEach(() => { vi.useRealTimers() })
it('keeps only tagger management on the Settings tab and never loads captioner settings', async () => {
  mocks.api.mockResolvedValue({ installed: true, downloaded: true })
  const w = mount(AnnotationSettings); await flushPromises()
  expect(w.text()).toContain('图像标注 · 模型管理')
  expect(w.find('input').exists()).toBe(false)
  expect(mocks.api).not.toHaveBeenCalledWith('/api/annotations/settings')
  w.unmount()
})
it('starts model download and disables conflicting management while operation is running', async () => {
  mocks.api.mockResolvedValue({ installed: true, downloaded: false, task: null })
  const w = mount(AnnotationSettings); await flushPromises()
  await w.findAll('button').find(b => b.text() === '下载 / 续传模型')!.trigger('click'); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/models/download', { method: 'POST', body: { profile: 'cpu' } })
  mocks.api.mockResolvedValue({ installed: true, task: { status: 'running' } }); await vi.advanceTimersByTimeAsync(2000)
  expect(w.findAll('button').find(b => b.text() === '安装 / 修复环境')!.attributes('disabled')).toBeDefined()
  w.unmount()
})

it('offers CPU and GPU install choices and submits the chosen profile', async () => {
  mocks.api.mockResolvedValue({ profile: 'cpu', environments: [{ profile: 'cpu', installed: true, supported: true }, { profile: 'cuda', installed: false, supported: true }, { profile: 'directml', installed: false, supported: true }] })
  const w = mount(AnnotationSettings); await flushPromises()
  await w.find('select[aria-label="Tagger 安装环境"]').setValue('cuda')
  await w.findAll('button').find(b => b.text() === '安装 / 修复环境')!.trigger('click'); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/models/install', { method: 'POST', body: { profile: 'cuda' } })
  expect(w.text()).toContain('未安装')
  w.unmount()
})
