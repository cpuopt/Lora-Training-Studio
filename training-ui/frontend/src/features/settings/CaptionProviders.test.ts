import { mount, flushPromises } from '@vue/test-utils'
import { expect, it, vi } from 'vitest'
import CaptionProviders from './CaptionProviders.vue'

const { api } = vi.hoisted(() => ({ api: vi.fn() }))
vi.mock('@/services/api', () => ({ api }))

it('saves a global connection before discovery and clears the entered key', async () => {
  const builtin = { id: 'codex', kind: 'codex', enabled: true, name: 'Codex', models: [] }
  const row = { id: 'new', name: 'Local', enabled: true, endpoint: 'http://localhost/v1', kind: 'openai', has_key: true, models: [] }
  api.mockResolvedValueOnce([builtin])
    .mockResolvedValueOnce({ id: row.id, providers: [builtin, row] })
    .mockResolvedValueOnce([builtin, { ...row, models: ['test-vision'] }])
  const w = mount(CaptionProviders)
  await flushPromises()
  expect(w.text()).toContain('codex login')
  const click = async (text: string) => w.findAll('button').find(b => b.text() === text)!.trigger('click')
  await click('新增 OpenAI 兼容')
  await w.get('[aria-label="提供商名称"]').setValue('Local')
  await w.get('[aria-label="全局 API 基址"]').setValue(row.endpoint)
  await w.get('[aria-label="全局 API Key"]').setValue('test-secret')
  await click('保存并获取模型')
  await flushPromises()
  expect(api).toHaveBeenNthCalledWith(2, '/api/annotations/providers', expect.objectContaining({
    method: 'PUT', body: expect.objectContaining({ api_key: 'test-secret', name: 'Local' }),
  }))
  expect(api).toHaveBeenLastCalledWith('/api/annotations/providers/new/models', expect.objectContaining({ method: 'POST' }))
  expect((w.get('[aria-label="全局 API Key"]').element as HTMLInputElement).value).toBe('')
  expect(w.text()).toContain('test-vision')
  w.unmount()
})
