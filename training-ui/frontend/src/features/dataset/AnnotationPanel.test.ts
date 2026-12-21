import { flushPromises, mount, shallowMount } from '@vue/test-utils'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { reactive } from 'vue'
const mocks = vi.hoisted(() => ({ api: vi.fn() }))
let state: any
vi.mock('@/services/api', () => ({ api: mocks.api }))
vi.mock('@/stores/editor', () => ({ useEditorStore: () => state }))
import AnnotationPanel from './AnnotationPanel.vue'
import DatasetPanel from './DatasetPanel.vue'
async function setSwitch(w: ReturnType<typeof mount>, label: string, value: boolean) {
  const btn = w.find(`button[role="switch"][aria-label="${label}"]`)
  if ((btn.attributes('aria-checked') === 'true') !== value) await btn.trigger('click')
}
function getSwitch(w: ReturnType<typeof mount>, label: string) {
  return w.find(`button[role="switch"][aria-label="${label}"]`).attributes('aria-checked') === 'true'
}
async function setSegment(w: ReturnType<typeof mount>, groupLabel: string, optionLabel: string) {
  await w.find(`[role="radiogroup"][aria-label="${groupLabel}"] button[role="radio"][aria-label="${optionLabel}"]`).trigger('click')
}
function getSegmentChecked(w: ReturnType<typeof mount>, groupLabel: string, optionLabel: string) {
  return w.find(`[role="radiogroup"][aria-label="${groupLabel}"] button[role="radio"][aria-label="${optionLabel}"]`).attributes('aria-checked') === 'true'
}
beforeEach(() => { vi.useFakeTimers(); mocks.api.mockReset(); localStorage.clear(); state = reactive({ name: 'Project A', running: false, locked: false }) })
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })
const model = { installed: true, downloaded: true }
const config = { directory: '/images', endpoint: 'http://local/v1', model: 'vision-model', include_tags: true, prompts: [{ id: 'default', name: '训练描述', system: 'System', user: 'Plain', user_with_tags: 'Tags: {tags}', output_format: 'nl_caption' }], prompt_id: 'default', max_tokens: 512, timeout: 120 }
const result = { id: 'job-1', status: 'completed', total: 1, processed: 1, written: 1, succeeded: 1, failed: 0, options: { booru: true, nl: false }, items: [{ path: 'one.png', caption_path: '/images/one.txt', written: true }], next: 1, count: 1 }
it('keeps the dataset subset list free of tagging entry points', () => {
  Object.assign(state, { dataset: { datasets: [{ subsets: [{ image_dir: '/images' }] }] }, config: {}, architecture: 'anima', globalConfig: {}, fieldErrors: {}, touch: vi.fn() })
  mocks.api.mockResolvedValue({ count: 1 })
  const w = shallowMount(DatasetPanel)
  expect(w.findAll('button').some(b => b.text().includes('打标'))).toBe(false)
  w.unmount()
})
it('scans the selected path, ignores stale results and browses file details in the same tab', async () => {
  let finishOld!: (value: unknown) => void
  let oldSignal: AbortSignal | undefined
  mocks.api.mockImplementation(async (url: string, options: any) => {
    if (url.endsWith('/models')) return model
    if (url.startsWith('/api/annotations/settings')) return structuredClone(config)
    if (url === '/api/annotations/inspect') {
      if (options.body.directory === '/images') {
        oldSignal = options.signal
        return new Promise(resolve => { finishOld = resolve })
      }
      return { images: 4, tagged: 2, described: 3, unreadable: 0 }
    }
    if (url === '/api/datasets/bind') return { id: 'root', path: '/new' }
    return { folders: [{ name: 'nested', path: 'nested' }], items: [{ name: 'one.png', path: 'one.png', caption: 'one.txt', kind: 'image' }], total: 1, pageSize: 60, images: 1, missing: 0, orphan: 0 }
  })
  vi.stubGlobal('fetch', vi.fn(async () => new Response('solo\nA portrait in bright morning light.')))
  const w = mount(AnnotationPanel)
  await flushPromises(); await vi.advanceTimersByTimeAsync(300)
  await w.get('input[placeholder="输入服务器上的数据集绝对路径"]').setValue('/new')
  await setSwitch(w, '包含子目录', true)
  await vi.advanceTimersByTimeAsync(300)
  expect(oldSignal?.aborted).toBe(true)
  finishOld({ images: 99, tagged: 99, described: 99, unreadable: 0 }); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/inspect', expect.objectContaining({ body: { directory: '/new', recursive: true } }))
  expect(w.get('.ad-directory-stats').text()).toBe('图片 4已有 Tags 2已有 VLM 自然语言 3')
  await w.findAll('button').find(b => b.text() === '查看文件')!.trigger('click'); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/datasets/bind', expect.objectContaining({ body: { path: '/new' } }))
  expect(w.get('.folder-list').text()).toContain('nested')
  expect(w.get('nav[aria-label="文件列表分页"]').text()).toContain('1 / 1')
  await w.get('button[aria-label="预览 one.png"]').trigger('click'); await flushPromises()
  expect(w.get('.caption-tags').text()).toBe('solo')
  expect(w.get('.caption-natural-language').text()).toBe('A portrait in bright morning light.')
  w.unmount()
})

it('allows only Captioner-only starts during training, including locked training projects', async () => {
  Object.assign(state, { running: true, locked: true, loading: false, saving: false })
  mocks.api.mockImplementation(async (url: string) => url.endsWith('/models') ? model : { ...structuredClone(config), directory: '/images' })
  const w = mount(AnnotationPanel)
  await flushPromises()
  const start = w.findAll('button').find(b => b.text() === '开始打标')!
  await setSwitch(w, '启用自然语言 Captioner', true)
  expect(start.attributes('disabled')).toBeDefined()
  await setSwitch(w, '启用 Booru 标签', false)
  expect(start.attributes('disabled')).toBeUndefined()
  w.unmount()
})

it('starts direct tagging and shows write receipts without draft, export, selection or skip controls', async () => {
  mocks.api.mockImplementation((url: string, options: any) => {
    if (url.endsWith('/models')) return Promise.resolve(model)
    if (url.startsWith('/api/annotations/settings')) return Promise.resolve({ ...structuredClone(config), directory: '' })
    if (options?.method === 'POST') return Promise.resolve({ ...result, items: [] })
    return Promise.resolve(structuredClone(result))
  })
  const w = mount(AnnotationPanel)
  await flushPromises()
  const start = w.findAll('button').find(b => b.text() === '开始打标')!
  expect(start.attributes('disabled')).toBeDefined()
  await w.get('input[placeholder="输入服务器上的数据集绝对路径"]').setValue('  /images  ')
  expect(getSwitch(w, '标签下划线转空格')).toBe(false)
  await setSwitch(w, '标签下划线转空格', true)
  await start.trigger('click'); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/jobs', expect.objectContaining({ body: expect.objectContaining({ directory: '/images', project: 'Project A', booru: true, nl: false, replace_underscores: true }) }))
  const startCall = mocks.api.mock.calls.find(([url, options]) => url === '/api/annotations/jobs' && options?.method === 'POST')!
  expect(startCall[1].body).not.toHaveProperty('skip_existing')
  expect(w.text()).toContain('已写入 1')
  expect(w.find('article').text()).toContain('one.png · 已更新 TXT')
  expect(w.find('article textarea').exists()).toBe(false)
  expect(w.text()).not.toContain('草稿')
  expect(w.text()).not.toContain('导出')
  expect(w.text()).not.toContain('跳过已有')
  w.unmount()
})

it('automatically saves captioner configuration before starting, without saving again during progress polling', async () => {
  const captionJob = { ...result, status: 'running', phase: 'vlm', total: 3, vlm_active: 2, options: { booru: true, nl: true, caption_format: 'nl_caption', vlm_concurrency: 3 } }
  mocks.api.mockImplementation((url: string, options: any) => {
    if (url.endsWith('/models')) return Promise.resolve(model)
    if (url.startsWith('/api/annotations/settings')) return Promise.resolve(options?.method === 'PUT' ? { ...options.body } : structuredClone(config))
    return Promise.resolve(structuredClone(captionJob))
  })
  const w = mount(AnnotationPanel)
  await flushPromises()
  await setSwitch(w, '启用自然语言 Captioner', true)
  await w.find('input[aria-label="VLM 队列并发数"]').setValue(3)
  await setSwitch(w, '把 danbooru 标签作为上下文喂给 VLM', false)
  await w.find('textarea[aria-label="用户提示词（不带标签上下文）"]').setValue('My plain prompt')
  await w.findAll('button').find(b => b.text() === '开始打标')!.trigger('click'); await flushPromises()
  const saves = mocks.api.mock.calls.filter(([url, options]) => url.startsWith('/api/annotations/settings') && options?.method === 'PUT' && options.body.prompts)
  expect(saves).toHaveLength(1)
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/jobs', expect.objectContaining({ body: expect.objectContaining({ vlm_concurrency: 3 }) }))
  expect(w.get('.ad-track-name .ad-chip').text()).toBe('并发 3')
  expect(w.get('.ad-slots').text()).toContain('2/3 活跃')
  expect(w.findAll('.ad-slot-pill')).toHaveLength(3)
  expect(w.findAll('.ad-slot-pill.busy')).toHaveLength(2)
  expect(saves[0]![1].body).toMatchObject({ include_tags: false, prompts: [expect.objectContaining({ user: 'My plain prompt', user_with_tags: 'Tags: {tags}' })] })
  const saveIndex = mocks.api.mock.calls.findIndex(([url, options]) => url.startsWith('/api/annotations/settings') && options?.method === 'PUT')
  const startIndex = mocks.api.mock.calls.findIndex(([url, options]) => url === '/api/annotations/jobs' && options?.method === 'POST')
  expect(saveIndex).toBeLessThan(startIndex)
  expect(w.find('article').text()).toContain('已更新 TXT')
  w.unmount()
})

it('persists the path and controls, restores them without old job overrides, and isolates projects', async () => {
  const saved = new Map<string, any>()
  const defaults = { ...config, prompts: [...config.prompts, { id: 'other', name: 'Other', system: 'Other system', user: 'Other plain', user_with_tags: 'Other {tags}', output_format: 'nl_caption' }] }
  const gpuModel = { ...model, profile: 'cpu', environments: [{ profile: 'cpu', label: 'CPU', installed: true }, { profile: 'cuda', label: 'GPU NVIDIA', installed: true }] }
  mocks.api.mockImplementation((url: string, options: any) => {
    if (url.endsWith('/models')) return Promise.resolve(gpuModel)
    const project = new URL(url, 'http://test').searchParams.get('project') || ''
    if (url.startsWith('/api/annotations/captioner-models')) return Promise.resolve({ models: ['vision-model', 'vision-other'] })
    if (url.startsWith('/api/annotations/settings')) {
      const previous = saved.get(project) || structuredClone(defaults)
      const body = options?.body ? JSON.parse(JSON.stringify(options.body)) : {}
      const next = options?.method === 'PUT' ? { ...previous, ...body, api_key: body.api_key || previous.api_key || '' } : previous
      if (options?.method === 'PUT') saved.set(project, structuredClone(next))
      return Promise.resolve({ ...structuredClone(next), api_key: undefined, has_key: !!next.api_key })
    }
    return Promise.resolve(structuredClone(result))
  })
  const mountPanel = (project: string) => { state.name = project; return mount(AnnotationPanel) }
  let w = mountPanel('Project A'); await flushPromises()
  await w.get('input[placeholder="输入服务器上的数据集绝对路径"]').setValue('/shared')
  await setSwitch(w, '启用 Booru 标签', false)
  await setSwitch(w, '启用自然语言 Captioner', true)
  await w.find('input[aria-label="VLM 队列并发数"]').setValue(4)
  await setSwitch(w, '包含子目录', true)
  await setSwitch(w, '标签下划线转空格', true)
  await w.find('input[aria-label="普通标签阈值"]').setValue(0)
  await w.find('input[aria-label="角色标签阈值"]').setValue(.72)
  await w.find('input[aria-label="最多标签"]').setValue(0)
  await setSegment(w, 'Booru 推理环境', 'GPU NVIDIA')
  await w.find('input[aria-label="Booru GPU 编号"]').setValue(3)
  await setSwitch(w, '使用 GPU 推理', false)
  await w.find('input[aria-label="API 基址"]').setValue('http://project-a/v1')
  await w.find('input[aria-label="API Key"]').setValue('private-key-A')
  await w.findAll('button').find(b => b.text() === '获取可用模型')!.trigger('click'); await flushPromises()
  await w.find('select[aria-label="Captioner 模型"]').setValue('vision-other')
  await w.find('select[aria-label="提示词预设"]').setValue('other')
  await w.find('textarea[aria-label="系统提示词"]').setValue('Saved system')
  await w.find('textarea[aria-label="用户提示词（带标签上下文）"]').setValue('Saved grounded {tags}')
  await setSwitch(w, '把 danbooru 标签作为上下文喂给 VLM', false)
  await w.find('textarea[aria-label="用户提示词（不带标签上下文）"]').setValue('Saved plain')
  await w.find('input[aria-label="最大输出 Tokens"]').setValue(1024)
  await w.find('input[aria-label="请求超时"]').setValue(210)
  w.unmount(); await flushPromises()
  expect(saved.get('Project A').tagging).toMatchObject({ booru: false, nl: true, recursive: true, replace_underscores: true, general_threshold: 0, character_threshold: .72, max_tags: 0, runtime_profile: 'cuda', use_gpu: false, gpu_id: 3 })
  expect(saved.get('Project A')).toMatchObject({ directory: '/shared', model: 'vision-other', api_key: 'private-key-A', include_tags: false, max_tokens: 1024, timeout: 210, available_models: ['vision-model', 'vision-other'] })
  localStorage.setItem('anima-annotation-project:Project A', 'old-job')
  w = mountPanel('Project A'); await flushPromises()
  expect(w.get('input[placeholder="输入服务器上的数据集绝对路径"]').element).toHaveProperty('value', '/shared')
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/jobs/old-job')
  expect((w.find('input[aria-label="VLM 队列并发数"]').element as HTMLInputElement).value).toBe('4')
  expect(getSwitch(w, '启用 Booru 标签')).toBe(false)
  expect((w.find('input[aria-label="普通标签阈值"]').element as HTMLInputElement).value).toBe('0')
  expect(getSwitch(w, '包含子目录')).toBe(true)
  expect(getSwitch(w, '标签下划线转空格')).toBe(true)
  expect(getSegmentChecked(w, 'Booru 推理环境', 'GPU NVIDIA')).toBe(true)
  expect(getSwitch(w, '使用 GPU 推理')).toBe(false)
  expect((w.find('select[aria-label="Captioner 模型"]').element as HTMLSelectElement).value).toBe('vision-other')
  expect(w.find('select[aria-label="Captioner 模型"]').findAll('option').map(o => o.text())).toContain('vision-model')
  expect((w.find('textarea[aria-label="用户提示词（不带标签上下文）"]').element as HTMLTextAreaElement).value).toBe('Saved plain')
  await setSwitch(w, '把 danbooru 标签作为上下文喂给 VLM', true)
  expect((w.find('textarea[aria-label="用户提示词（带标签上下文）"]').element as HTMLTextAreaElement).value).toBe('Saved grounded {tags}')
  w.unmount(); await flushPromises()
  w = mountPanel('Project B'); await flushPromises()
  expect(w.get('input[placeholder="输入服务器上的数据集绝对路径"]').element).toHaveProperty('value', '/images')
  expect(getSwitch(w, '启用 Booru 标签')).toBe(true)
  expect(getSwitch(w, '标签下划线转空格')).toBe(false)
  expect((w.find('input[aria-label="普通标签阈值"]').element as HTMLInputElement).value).toBe('0.35')
  expect((w.find('input[aria-label="API 基址"]').element as HTMLInputElement).value).toBe('http://local/v1')
  w.unmount()
})

it('shows a save error and does not start if persistence fails', async () => {
  mocks.api.mockImplementation((url: string, options: any) => options?.method === 'PUT' ? Promise.reject(Error('disk unavailable')) : Promise.resolve(url.endsWith('/models') ? model : structuredClone(config)))
  const w = mount(AnnotationPanel)
  await flushPromises(); await w.find('input[aria-label="普通标签阈值"]').setValue(.6)
  await w.findAll('button').find(b => b.text() === '开始打标')!.trigger('click'); await flushPromises()
  expect(mocks.api.mock.calls.some(([url]) => url === '/api/annotations/jobs')).toBe(false)
  expect(w.text()).toContain('配置尚未保存：disk unavailable')
  w.unmount()
})

it('submits GPU environment and device number, then displays the actual CPU fallback instead of claiming GPU execution', async () => {
  const gpuModel = { ...model, profile: 'cuda', environments: [{ profile: 'cpu', label: 'CPU', installed: true }, { profile: 'cuda', label: 'GPU NVIDIA', installed: true }] }
  const fallback = { ...result, tagger_runtime: { provider: 'CPUExecutionProvider', warning: 'GPU initialization failed; using CPU', gpu_id: 2 } }
  mocks.api.mockImplementation((url: string) => Promise.resolve(url.endsWith('/models') ? gpuModel : url.startsWith('/api/annotations/settings') ? structuredClone(config) : structuredClone(fallback)))
  const w = mount(AnnotationPanel)
  await flushPromises()
  expect(getSwitch(w, '使用 GPU 推理')).toBe(true)
  await w.find('input[aria-label="Booru GPU 编号"]').setValue(2)
  await w.findAll('button').find(b => b.text() === '开始打标')!.trigger('click'); await flushPromises()
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/jobs', expect.objectContaining({ body: expect.objectContaining({ runtime_profile: 'cuda', use_gpu: true, gpu_id: 2 }) }))
  expect(w.text()).toContain('实际推理：CPUExecutionProvider')
  expect(w.text()).toContain('GPU initialization failed; using CPU')
  w.unmount()
})

it('shows partial channel writes separately from failed unwritten files', async () => {
  mocks.api.mockImplementation((url: string) => Promise.resolve(url.endsWith('/models') ? model : url.startsWith('/api/annotations/settings') ? structuredClone(config) : {
    ...result, status: 'warning', total: 2, processed: 2, written: 1, failed: 2, items: [{ path: 'one.png', written: true, error: 'VLM failure' }, { path: 'two.png', written: false, error: 'Tagger failure' }], next: 2, count: 2,
  }))
  const w = mount(AnnotationPanel)
  await flushPromises()
  await w.findAll('button').find(b => b.text() === '开始打标')!.trigger('click'); await flushPromises()
  const receipts = w.findAll('article')
  expect(receipts[0]!.text()).toContain('部分完成，TXT 已更新')
  expect(receipts[1]!.text()).toContain('未更新 TXT')
  w.unmount()
})

it('blocks starting VLM tagging when custom prompt placeholders are empty and allows start once filled', async () => {
  const placeholderConfig = {
    ...structuredClone(config),
    prompts: [{
      id: 'krea2_char',
      name: 'Krea2 角色 Lora VLM 自然语言',
      system: 'Character is {角色名}.',
      user: 'Describe {角色名}.',
      user_with_tags: 'Describe {角色名} with {tags}.',
      output_format: 'nl_caption',
    }],
    prompt_id: 'krea2_char',
    prompt_variables: {},
  }
  mocks.api.mockImplementation((url: string, options: any) => {
    if (url.endsWith('/models')) return Promise.resolve(model)
    if (url.startsWith('/api/annotations/settings')) return Promise.resolve(options?.method === 'PUT' ? { ...options.body, has_key: true } : structuredClone(placeholderConfig))
    return Promise.resolve(structuredClone({ ...result, options: { booru: false, nl: true } }))
  })
  const w = mount(AnnotationPanel)
  await flushPromises()
  await setSwitch(w, '启用 Booru 标签', false)
  await setSwitch(w, '启用自然语言 Captioner', true)
  expect(w.text()).toContain('待填占位符 1 项')
  expect(w.text()).toContain('尚有未填写的提示词占位符：{角色名}')

  await w.findAll('button').find(b => b.text() === '开始打标')!.trigger('click'); await flushPromises()
  expect(mocks.api.mock.calls.some(([url]) => url === '/api/annotations/jobs')).toBe(false)
  expect(w.get('.ad-alert-err').text()).toContain('请先填写提示词占位符：{角色名}')

  await w.get('input[aria-label="占位符 角色名"]').setValue('alice')
  expect(w.text()).not.toContain('待填占位符 1 项')
  await w.findAll('button').find(b => b.text() === '开始打标')!.trigger('click'); await flushPromises()
  expect(mocks.api.mock.calls.some(([url]) => url === '/api/annotations/jobs')).toBe(true)
  w.unmount()
})

it('flushes both annotation and captioner settings when Ctrl+S save event is dispatched', async () => {
  mocks.api.mockImplementation((url: string, options: any) => {
    if (url.endsWith('/models')) return Promise.resolve(model)
    if (url.startsWith('/api/annotations/settings')) return Promise.resolve(options?.method === 'PUT' ? { ...options.body, has_key: true } : structuredClone(config))
    return Promise.resolve(structuredClone(result))
  })
  const w = mount(AnnotationPanel)
  await flushPromises()
  await w.find('textarea[aria-label="系统提示词"]').setValue('Ctrl+S saved system')
  const detail: { promises: Promise<unknown>[] } = { promises: [] }
  window.dispatchEvent(new CustomEvent('anima-save-annotations', { detail }))
  await Promise.all(detail.promises)
  expect(mocks.api).toHaveBeenCalledWith('/api/annotations/settings?project=Project+A', expect.objectContaining({
    method: 'PUT',
    body: expect.objectContaining({ prompts: [expect.objectContaining({ system: 'Ctrl+S saved system' })] }),
  }))
  w.unmount()
})
