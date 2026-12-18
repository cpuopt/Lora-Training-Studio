import { flushPromises, mount } from '@vue/test-utils'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
const mocks = vi.hoisted(() => ({ api: vi.fn() }))
vi.mock('@/services/api', () => ({ api: mocks.api }))
import CaptionerConfig from './CaptionerConfig.vue'
async function setSwitch(w: ReturnType<typeof mount>, label: string, value: boolean) {
  const btn = w.find(`button[role="switch"][aria-label="${label}"]`)
  if ((btn.attributes('aria-checked') === 'true') !== value) await btn.trigger('click')
}
const settings = { endpoint: 'http://localhost:1234/v1', model: 'saved-vision', has_key: true, include_tags: true,
  prompts: [{ id: 'default', name: '默认', system: 'System exactly', user: 'Plain exactly', user_with_tags: 'Grounded exactly {tags}', output_format: 'nl_caption' }], prompt_id: 'default', max_tokens: 512, timeout: 120 }
beforeEach(() => { mocks.api.mockReset() })
afterEach(() => vi.useRealTimers())
it('uses global models and effort while retaining the independent project connection', async () => {
  const providers = [{ id: 'agy', kind: 'agy', enabled: true, name: 'AGY', models: ['vision'], efforts: { vision: ['low'] } }]
  mocks.api.mockImplementation((_url: string, options: any) => Promise.resolve(options?.method === 'PUT' ? { has_key: true } : { ...structuredClone(settings), providers }))
  const w = mount(CaptionerConfig, { props: { project: 'A' } })
  await flushPromises()
  await w.get('[aria-label="打标提供商"]').setValue('agy')
  expect(w.find('[aria-label="API Key"]').exists()).toBe(false)
  await w.get('[aria-label="推理强度"]').setValue('low')
  await w.vm.save()
  expect(mocks.api).toHaveBeenLastCalledWith('/api/annotations/settings?project=A', expect.objectContaining({
    body: expect.objectContaining({ provider_id: 'agy', provider_model: 'vision', effort: 'low', model: 'saved-vision' }),
  }))
  await w.get('[aria-label="打标提供商"]').setValue('')
  expect((w.get('[aria-label="Captioner 模型"]').element as HTMLSelectElement).value).toBe('saved-vision')
  w.unmount()
})
it('keeps grounded and plain prompts independently, hides the inactive one and saves both per dataset', async () => {
  mocks.api.mockImplementation((_url: string, options: any) => Promise.resolve(options?.method === 'PUT' ? { ...options.body, api_key: undefined } : structuredClone(settings)))
  const w = mount(CaptionerConfig, { props: { directory: '/images A' } }); await flushPromises()
  expect(w.find('textarea[aria-label="用户提示词（不带标签上下文）"]').exists()).toBe(false)
  await w.find('textarea[aria-label="用户提示词（带标签上下文）"]').setValue('My grounded {tags}')
  await setSwitch(w, '把 danbooru 标签作为上下文喂给 VLM', false)
  expect(w.find('textarea[aria-label="用户提示词（带标签上下文）"]').exists()).toBe(false)
  await w.find('textarea[aria-label="用户提示词（不带标签上下文）"]').setValue('My plain caption')
  await setSwitch(w, '把 danbooru 标签作为上下文喂给 VLM', true)
  expect((w.find('textarea[aria-label="用户提示词（带标签上下文）"]').element as HTMLTextAreaElement).value).toBe('My grounded {tags}')
  await w.findAll('button').find(b => b.text() === '立即保存 Captioner 配置')!.trigger('click'); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/settings?directory=%2Fimages+A', expect.objectContaining({ method: 'PUT', body: expect.objectContaining({ api_key: '', include_tags: true, prompts: [expect.objectContaining({ user: 'My plain caption', user_with_tags: 'My grounded {tags}' })] }) }))
  w.unmount()
})
it('fetches available models using the draft connection and uses a model select', async () => {
  mocks.api.mockImplementation((url: string) => Promise.resolve(url.startsWith('/api/annotations/captioner-models') ? { models: ['new-vision', 'other-vision'] } : structuredClone(settings)))
  const w = mount(CaptionerConfig, { props: { directory: '/images' } }); await flushPromises()
  await w.find('input[aria-label="API 基址"]').setValue('http://new-server/v1')
  await w.find('input[aria-label="API Key"]').setValue('new-key')
  await w.findAll('button').find(b => b.text() === '获取可用模型')!.trigger('click'); await flushPromises()
  const select = w.find('select[aria-label="Captioner 模型"]')
  expect(select.findAll('option').map(o => o.text())).toContain('new-vision')
  await select.setValue('other-vision')
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/captioner-models?directory=%2Fimages', expect.objectContaining({ method: 'POST', body: expect.objectContaining({ endpoint: 'http://new-server/v1', api_key: 'new-key' }) }))
  w.unmount()
})

it('automatically persists prompt edits without starting tagging or pressing save', async () => {
  vi.useFakeTimers()
  mocks.api.mockImplementation((_url: string, options: any) => Promise.resolve(options?.method === 'PUT' ? { ...options.body, has_key: true } : structuredClone(settings)))
  const w = mount(CaptionerConfig, { props: { directory: '/images', project: 'Project A' } }); await flushPromises()
  await w.find('textarea[aria-label="系统提示词"]').setValue('Automatically saved system')
  await vi.advanceTimersByTimeAsync(350); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/settings?directory=%2Fimages&project=Project+A', expect.objectContaining({ method: 'PUT', body: expect.objectContaining({ prompts: [expect.objectContaining({ system: 'Automatically saved system' })] }) }))
  expect(w.text()).toContain('配置已自动保存')
  w.unmount()
})

it('detects custom placeholders across system and user prompts in real time, deduplicates them, and persists values', async () => {
  vi.useFakeTimers()
  const customSettings = {
    ...structuredClone(settings),
    prompts: [{
      id: 'krea2_char',
      name: 'Krea2 角色 Lora VLM 自然语言',
      system: 'Keep {"description": "x", "tags": "y"} and name {角色名} ({角色名}).',
      user: 'Plain {角色名}.',
      user_with_tags: 'Describe {角色名} with {tags} and {filename}.',
      output_format: 'nl_caption',
    }],
    prompt_id: 'krea2_char',
    prompt_variables: {},
  }
  mocks.api.mockImplementation((_url: string, options: any) => Promise.resolve(options?.method === 'PUT' ? { ...options.body, has_key: true } : structuredClone(customSettings)))
  const w = mount(CaptionerConfig, { props: { project: 'Project A' } }); await flushPromises()

  const section = w.find('section[aria-label="占位符注入设置"]')
  expect(section.exists()).toBe(true)
  expect(section.text()).toContain('还有 1 项未填写')
  expect(section.text()).toContain('{角色名}')
  expect(section.text()).toContain('系统 2 处 · 用户 1 处')
  expect(section.findAll('input')).toHaveLength(1)

  await section.get('input[aria-label="占位符 角色名"]').setValue('rem')
  expect(section.text()).toContain('已全部填写')
  await vi.advanceTimersByTimeAsync(350); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/settings?project=Project+A', expect.objectContaining({
    method: 'PUT',
    body: expect.objectContaining({ prompt_variables: { '角色名': 'rem' } }),
  }))
  w.unmount()
})

it('shows inline error near the prompt and bottom save button when tagged prompt lacks {tags} or save fails', async () => {
  mocks.api.mockImplementation((_url: string, options: any) => {
    if (options?.method === 'PUT') return Promise.reject(Error('带标签的用户提示词必须包含 {tags}'))
    return Promise.resolve(structuredClone(settings))
  })
  const w = mount(CaptionerConfig, { props: { project: 'Project A' } }); await flushPromises()
  await w.find('textarea[aria-label="用户提示词（带标签上下文）"]').setValue('No tags token here')
  expect(w.text()).toContain('带标签的用户提示词必须包含 {tags} 才能保存')
  await w.findAll('button').find(b => b.text() === '立即保存 Captioner 配置')!.trigger('click'); await flushPromises()
  expect(w.get('.cc-foot-meta [role="alert"]').text()).toContain('带标签的用户提示词必须包含 {tags}')
  w.unmount()
})
