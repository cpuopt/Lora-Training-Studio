const fs = require('node:fs');
const fsp = fs.promises;
const path = require('node:path');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const { DATASET_IMAGE_EXTENSIONS } = require('./dataset-images');
const { pythonAt } = require('./environment-manager');
const { killProcess } = require('./process-killer');
const { CaptionProviders, bridge } = require('./caption-providers');
const { readCaption, writeCaption } = require('./annotation-sidecars');
const { missingPlaceholders, renderPrompt } = require('../shared/annotation-placeholders');

const MODEL = 'eva02-large-tagger-v3';
const RUNTIMES = {
    cpu: { label: 'CPU', package: 'onnxruntime==1.22.1', provider: 'CPUExecutionProvider' },
    cuda: { label: 'GPU · NVIDIA CUDA', package: 'onnxruntime-gpu[cuda,cudnn]==1.22.0', provider: 'CUDAExecutionProvider' },
    directml: { label: 'GPU · AMD / Intel DirectML', package: 'onnxruntime-directml==1.22.0', provider: 'DmlExecutionProvider' },
};
function runtimeProfile(value) { if (!Object.hasOwn(RUNTIMES, value)) fail('无效的 tagger 环境类型'); return value; }
function workerReport(stdout) {
    for (const line of String(stdout || '').trim().split(/\r?\n/).reverse()) {
        try { const value = JSON.parse(line); if (value.ready) return value; } catch { /* Runtime diagnostics are not JSON records. */ }
    }
    fail('环境检测未返回有效结果，请查看安装日志');
}
const DEFAULT_PROMPTS = [{ id: 'default', name: '训练图像描述',
    system: 'Describe only what is visible in the image. Write a factual English caption for image model training. Return only the caption, without headings, lists or explanations.',
    user: 'Describe the subject, appearance, clothing, pose, composition and background in 2–3 sentences.',
    user_with_tags: 'Describe the subject, appearance, clothing, pose, composition and background in 2–3 sentences. Reference tags (may contain mistakes): {tags}', output_format: 'nl_caption' },
    ...require('./annotation-prompt-presets.json')];
const OUTPUT_FORMATS = ['nl_caption', 'danbooru_tags', 'both'];
function migrateSettings(value) {
    const result = { include_tags: true, ...value, prompts: (value.prompts || []).map(p => ({ ...p,
        user: p.user?.includes('{tags}') && p.user_with_tags === undefined ? DEFAULT_PROMPTS[0].user : p.user,
        user_with_tags: p.user_with_tags ?? (p.user?.includes('{tags}') ? p.user : `${p.user}\n\nDanbooru tags for reference: {tags}`),
        output_format: p.output_format || 'nl_caption' })) };
    if (value.presets_version !== 2) {
        const ids = new Set(result.prompts.map(p => p.id));
        result.prompts.push(...structuredClone(DEFAULT_PROMPTS.filter(p => !ids.has(p.id))));
    }
    result.presets_version = 2;
    return result;
}
function apiBase(endpoint) { return endpoint.replace(/\/+$/, '').replace(/\/chat\/completions$/, ''); }
function normalizeTagging(value, profile = 'cpu') {
    const defaults = { booru: true, nl: false, recursive: false, replace_underscores: false, general_threshold: 0.35, character_threshold: 0.85, max_tags: 50, runtime_profile: profile, use_gpu: profile !== 'cpu', gpu_id: 0, vlm_concurrency: 1 };
    const result = Object.fromEntries(Object.keys(defaults).map(key => [key, value?.[key] ?? defaults[key]]));
    for (const key of ['booru', 'nl', 'recursive', 'use_gpu', 'replace_underscores']) if (typeof result[key] !== 'boolean') fail(`打标选项 ${key} 必须为布尔值`);
    for (const key of ['general_threshold', 'character_threshold']) if (typeof result[key] !== 'number' || !Number.isFinite(result[key]) || result[key] < 0 || result[key] > 1) fail('标签阈值必须为 0–1');
    if (!Number.isInteger(result.max_tags) || result.max_tags < 0 || result.max_tags > 2000) fail('标签上限必须为 0–2000');
    if (!Number.isInteger(result.gpu_id) || result.gpu_id < 0 || result.gpu_id > 63) fail('GPU 编号必须为 0–63');
    if (!Number.isInteger(result.vlm_concurrency) || result.vlm_concurrency < 1 || result.vlm_concurrency > 64) fail('VLM 并发数必须为 1–64');
    runtimeProfile(result.runtime_profile);
    if (result.runtime_profile === 'cpu' && result.use_gpu) fail('CPU 环境不能启用 GPU');
    return result;
}
function fail(message, status = 400) { throw Object.assign(Error(message), { status }); }
function atomicJSON(file, value) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const tmp = `${file}.${crypto.randomUUID()}.tmp`;
    try { fs.writeFileSync(tmp, JSON.stringify(value, null, 2), { mode: 0o600 }); fs.renameSync(tmp, file); }
    finally { if (fs.existsSync(tmp)) fs.unlinkSync(tmp); }
}
function normalizeSettings(input, previous = {}) {
    const endpoint = String(input.endpoint || '').trim();
    if (endpoint) {
        let url; try { url = new URL(endpoint); } catch { fail('API 地址无效'); }
        if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) fail('API 地址须为 HTTP(S)，不能包含认证、查询或片段');
    }
    if (!Array.isArray(input.prompts) || !input.prompts.length || input.prompts.length > 50) fail('请保留 1–50 个提示词预设');
    const ids = new Set();
    const prompts = input.prompts.map(p => {
        if (!p || typeof p.id !== 'string' || !/^[a-zA-Z0-9_-]{1,80}$/.test(p.id) || ids.has(p.id)) fail('提示词 ID 无效或重复');
        ids.add(p.id);
        for (const k of ['name', 'system', 'user']) if (typeof p[k] !== 'string') fail('提示词格式无效');
        const tagged = p.user_with_tags ?? (p.user.includes('{tags}') ? p.user : `${p.user}\n\nDanbooru tags: {tags}`);
        for (const value of [p.name, p.system, p.user, tagged]) if (typeof value !== 'string' || value.length > 30000) fail('提示词格式无效');
        if (!p.name.trim() || !p.user.trim()) fail('预设名称和用户提示词不能为空');
        if (!tagged.includes('{tags}')) fail('带标签的用户提示词必须包含 {tags}');
        if (!OUTPUT_FORMATS.includes(p.output_format || 'nl_caption')) fail('预设输出格式无效');
        return { id: p.id, name: p.name.trim(), system: p.system, user: p.user, user_with_tags: tagged,
            output_format: p.output_format || 'nl_caption', ...(p.source ? { source: p.source } : {}) };
    });
    if (!ids.has(input.prompt_id)) fail('请选择有效提示词预设');
    const tokens = Number(input.max_tokens ?? 512), timeout = Number(input.timeout ?? 120);
    if (!Number.isInteger(tokens) || tokens < 32 || tokens > 8192 || !Number.isFinite(timeout) || timeout < 10 || timeout > 600) fail('Token 上限为 32–8192，超时为 10–600 秒');
    if (typeof input.model !== 'string' || input.model.length > 200) fail('模型名称无效');
    if (input.api_key !== undefined && (typeof input.api_key !== 'string' || input.api_key.length > 4096)) fail('API Key 无效');
    const availableModels = input.available_models ?? previous.available_models ?? [];
    if (!Array.isArray(availableModels) || availableModels.length > 10000 || availableModels.some(id => typeof id !== 'string' || !id.trim() || id.length > 1000)) fail('缓存模型列表无效');
    const directory = input.directory ?? previous.directory ?? '';
    if (typeof directory !== 'string' || directory.includes('\0')) fail('数据集路径无效');
    const selection = {};
    for (const field of ['provider_id', 'provider_model', 'effort']) {
        const value = input[field] ?? '';
        if (typeof value !== 'string' || value.length > 1000) fail('提供商配置无效');
        selection[field] = value;
    }
    const rawVars = input.prompt_variables ?? previous.prompt_variables ?? {};
    if (!rawVars || typeof rawVars !== 'object' || Array.isArray(rawVars)) fail('提示词占位符配置无效');
    const prompt_variables = {};
    const varEntries = Object.entries(rawVars);
    if (varEntries.length > 100) fail('提示词占位符数量不能超过 100');
    for (const [k, v] of varEntries) {
        const key = String(k).trim();
        if (!key || key.length > 80 || typeof v !== 'string' || v.length > 2000) fail('提示词占位符配置无效');
        prompt_variables[key] = v;
    }
    return { ...selection, endpoint, model: input.model.trim(), api_key: input.clear_key ? '' : input.api_key || previous.api_key || '',
        prompts, prompt_id: input.prompt_id, prompt_variables, max_tokens: tokens, timeout, include_tags: input.include_tags !== false, presets_version: 2,
        directory: directory.trim(), tagging: normalizeTagging(input.tagging ?? previous.tagging), available_models: [...new Set(availableModels)] };
}

class AnnotationService {
    constructor({ root, getConfig = () => ({}), isBusy = () => false, nativePath = v => v, fetchImpl = fetch, spawnProcess = spawn }) {
        Object.assign(this, { root, getConfig, isBusy, nativePath, fetchImpl, spawnProcess });
        this.base = path.join(root, '.runtime', 'annotations');
        this.providers = new CaptionProviders(this, atomicJSON);
        this.models = path.join(this.base, 'models', MODEL);
        this.script = path.join(root, 'scripts', 'eva02_tagger.py');
        this.jobs = new Map(); this.active = null; this.maintenance = null;
    }
    busy() { return !!this.active || this.maintenance?.status === 'running'; }
    localBusy() { return !!this.active?.options.booru || this.maintenance?.status === 'running'; }
    profile() {
        const file = path.join(this.base, 'selected-runtime.json');
        return fs.existsSync(file) ? runtimeProfile(JSON.parse(fs.readFileSync(file, 'utf8')).profile) : 'cpu';
    }
    environment(profile = this.profile()) { return path.join(this.base, runtimeProfile(profile) === 'cpu' ? 'venv' : `venv-${profile}`); }
    get env() { return this.environment(); }
    receiptFile(profile) { return path.join(this.base, profile === 'cpu' ? 'environment-ready.json' : `environment-ready-${runtimeProfile(profile)}.json`); }
    environmentStatus(profile) {
        const file = this.receiptFile(profile), checkFile = path.join(this.base, `check-${profile}.json`);
        const receipt = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : null;
        const supported = profile === 'cpu' || process.arch === 'x64' && (profile === 'directml' ? process.platform === 'win32' : ['win32', 'linux'].includes(process.platform));
        return { profile, label: RUNTIMES[profile].label, path: this.environment(profile), supported,
            installed: !!receipt && fs.existsSync(pythonAt(this.environment(profile))), providers: receipt?.providers || [],
            check: fs.existsSync(checkFile) ? JSON.parse(fs.readFileSync(checkFile, 'utf8')) : null };
    }
    idle() { if (this.localBusy() || this.isBusy()) fail('请先等待本地打标、环境操作、训练或采样结束', 409); }
    settingsFile(directory, project) {
        if (project !== undefined && project !== null) {
            if (typeof project !== 'string' || !project.trim() || project.length > 256) fail('项目标识无效');
            const id = process.platform === 'win32' ? project.trim().toLowerCase() : project.trim();
            return path.join(this.base, 'projects', crypto.createHash('sha256').update(id).digest('hex') + '.json');
        }
        if (!directory) return path.join(this.base, 'settings.json');
        const native = this.nativePath(String(directory).trim());
        if (!path.isAbsolute(native)) fail('Captioner 配置需要数据集绝对目录');
        const canonical = process.platform === 'win32' ? path.resolve(native).toLowerCase() : path.resolve(native);
        return path.join(this.base, 'captioners', crypto.createHash('sha256').update(canonical).digest('hex') + '.json');
    }
    settings(directory, project) {
        const candidates = [this.settingsFile(directory, project), this.settingsFile(directory), this.settingsFile()];
        const file = candidates.find(file => fs.existsSync(file));
        const result = migrateSettings(file ? JSON.parse(fs.readFileSync(file, 'utf8')) : { endpoint: '', model: '', api_key: '', prompts: structuredClone(DEFAULT_PROMPTS), prompt_id: 'lora_training', max_tokens: 512, timeout: 120, include_tags: true });
        result.tagging = normalizeTagging(result.tagging, this.profile());
        result.available_models ??= [];
        result.prompt_variables = result.prompt_variables && typeof result.prompt_variables === 'object' && !Array.isArray(result.prompt_variables) ? result.prompt_variables : {};
        result.directory = project && file === candidates[0] && typeof result.directory === 'string' ? result.directory : '';
        return result;
    }
    publicSettings(directory, project) {
        const { api_key, ...rest } = this.settings(directory, project);
        return { ...rest, has_key: !!api_key, providers: this.providers.list() };
    }
    saveSettings(value, directory, project) {
        // Running jobs already own a settings snapshot. Saving configuration does
        // not mutate the active model or the current job's behavior.
        const previous = this.settings(directory, project);
        atomicJSON(this.settingsFile(directory, project), normalizeSettings({ ...previous, ...value }, previous));
        return this.publicSettings(directory, project);
    }
    cloneProjectSettings(sourceProject, targetProject) {
        const sourceFile = this.settingsFile(undefined, sourceProject);
        const targetFile = this.settingsFile(undefined, targetProject);
        let source;
        try {
            source = fs.readFileSync(sourceFile, 'utf8');
        } catch (error) {
            if (error.code !== 'ENOENT') throw error;
            // A reused project name may still have a settings file from an older project.
            fs.rmSync(targetFile, { force: true });
            return;
        }
        let settings;
        try {
            settings = JSON.parse(source);
        } catch {
            fail('源项目的打标配置无法读取');
        }
        atomicJSON(targetFile, settings);
    }
    async availableModels(value, directory, project) {
        const previous = this.settings(directory, project);
        const settings = normalizeSettings({ ...previous, ...value }, previous);
        return this.httpModels(settings);
    }
    async httpModels(settings) {
        if (!settings.endpoint) fail('请先填写 API 基址');
        const response = await this.fetchImpl(`${apiBase(settings.endpoint)}/models`, { signal: AbortSignal.timeout(30000),
            headers: settings.api_key ? { Authorization: `Bearer ${settings.api_key}` } : {} });
        if (!response.ok) fail(`获取可用模型失败：HTTP ${response.status}`);
        const result = await response.json();
        if (!Array.isArray(result.data)) fail('模型列表响应无效，接口需兼容 GET /models');
        const models = [...new Set(result.data.filter(m => typeof m?.id === 'string' && m.id.trim()).map(m => m.id))].sort();
        if (!models.length) fail('接口没有返回可用模型');
        return { models };
    }
    status() {
        const profile = this.profile(), environments = Object.keys(RUNTIMES).map(id => this.environmentStatus(id)), current = environments.find(e => e.profile === profile);
        return { model: MODEL, repository: 'SmilingWolf/wd-eva02-large-tagger-v3', environment: current.path, profile, environments,
            installed: current.installed, downloaded: ['model.onnx', 'selected_tags.csv'].every(n => fs.existsSync(path.join(this.models, n))),
            model_directory: this.models, provider: current.check?.provider || null, task: this.maintenance,
            active_job: this.active?.id || null, local_job: !!this.active?.options.booru };
    }
    async command(command, args, task, signal) {
        if (signal?.aborted) fail('操作已取消');
        return await new Promise((resolve, reject) => {
            const child = this.spawnProcess(command, args, { cwd: this.root, shell: false, windowsHide: true, detached: process.platform !== 'win32',
                env: { ...process.env, PYTHONIOENCODING: 'utf-8', UV_CACHE_DIR: path.join(this.root, '.runtime', 'uv-cache') } });
            this.child = child; let stdout = '';
            const add = b => { task.log = (task.log + b.toString()).slice(-24000); };
            child.stdout?.on('data', b => { add(b); stdout = (stdout + b.toString()).slice(-256000); }); child.stderr?.on('data', add);
            const abort = () => { void killProcess(child.pid, 0); }; signal?.addEventListener('abort', abort, { once: true });
            child.once('error', reject);
            child.once('close', code => { signal?.removeEventListener('abort', abort); if (this.child === child) this.child = null;
                code === 0 && !signal?.aborted ? resolve(stdout) : reject(Error(signal?.aborted ? '操作已取消' : `命令失败（${code}），请查看日志`)); });
        });
    }
    maintain(action, body = {}) {
        this.idle(); if (!['install', 'activate', 'download', 'check', 'remove-model'].includes(action)) fail('无效的模型管理操作');
        if (Object.keys(body).some(k => k !== 'profile')) fail('模型管理参数无效');
        const profile = runtimeProfile(body.profile || this.profile());
        if (profile === 'directml' && process.platform !== 'win32') fail('DirectML 环境仅支持 Windows');
        if (profile !== 'cpu' && !['win32', 'linux'].includes(process.platform)) fail('GPU 环境仅支持 Windows / Linux');
        if (profile !== 'cpu' && process.arch !== 'x64') fail('当前 GPU 环境安装包仅支持 x64');
        const task = { id: crypto.randomUUID(), action, profile, status: 'running', log: '', started: Date.now() };
        this.maintenance = task;
        this.controller = new AbortController();
        this.runMaintenance(task, this.controller.signal).catch(() => {}); return task;
    }
    async runMaintenance(task, signal) {
        try {
            const profile = runtimeProfile(task.profile || this.profile()), environment = this.environment(profile);
            task.profile = profile;
            if (task.action === 'remove-model') {
                const target = path.resolve(this.models), expected = path.resolve(this.base, 'models', MODEL);
                if (target !== expected || !target.startsWith(path.resolve(this.base) + path.sep)) fail('模型路径异常');
                await fsp.rm(target, { recursive: true, force: true });
            } else if (task.action === 'install') {
                for (const file of [this.receiptFile(profile), path.join(this.base, `check-${profile}.json`)]) await fsp.unlink(file).catch(error => { if (error.code !== 'ENOENT') throw error; });
                const config = this.getConfig();
                const main = pythonAt(this.nativePath(config.main_venv_path || path.join(this.root, 'venv')));
                const uv = fs.existsSync(main) ? [main, ['-m', 'uv']] : ['uv', []];
                if (!fs.existsSync(pythonAt(environment))) await this.command(uv[0], [...uv[1], 'venv', '--python', '3.11', environment], task, signal);
                // These distributions share the same Python module and must never coexist.
                await this.command(uv[0], [...uv[1], 'pip', 'uninstall', '--python', pythonAt(environment), 'onnxruntime', 'onnxruntime-gpu', 'onnxruntime-directml'], task, signal);
                await this.command(uv[0], [...uv[1], 'pip', 'install', '--python', pythonAt(environment), '--link-mode', 'hardlink',
                    'numpy==2.2.6', 'pillow==11.3.0', RUNTIMES[profile].package, 'huggingface-hub==0.34.4'], task, signal);
                const report = workerReport(await this.command(pythonAt(environment), [this.script, '--model-dir', this.models, '--probe', '--device', profile], task, signal));
                if (!report.providers?.includes(RUNTIMES[profile].provider)) fail('安装环境缺少所选执行 Provider');
                if (signal.aborted) fail('操作已取消');
                atomicJSON(this.receiptFile(profile), { checked: Date.now(), python: pythonAt(environment), profile, ...report });
                atomicJSON(path.join(this.base, 'selected-runtime.json'), { profile });
                task.report = report;
            } else if (task.action === 'activate') {
                if (!this.environmentStatus(profile).installed) fail('请先安装所选环境');
                atomicJSON(path.join(this.base, 'selected-runtime.json'), { profile });
            } else {
                if (!this.environmentStatus(profile).installed) fail('请先安装所选 tagger 独立环境');
                const stdout = await this.command(pythonAt(environment), [this.script, '--model-dir', this.models, task.action === 'download' ? '--download' : '--check', '--device', profile], task, signal);
                if (task.action === 'check') {
                    task.report = workerReport(stdout);
                    atomicJSON(path.join(this.base, `check-${profile}.json`), { checked: Date.now(), ...task.report });
                    if (task.report.warning) task.warning = task.report.warning;
                }
            }
            task.status = signal.aborted ? 'cancelled' : 'completed';
        } catch (error) { task.status = signal.aborted ? 'cancelled' : 'failed'; task.error = error.message; }
        finally { task.finished = Date.now(); }
    }
    async scan(directory, recursive = false, signal) {
        const native = this.nativePath(String(directory || '').trim());
        if (!path.isAbsolute(native)) fail('请输入服务器数据集的绝对目录');
        const root = await fsp.realpath(native); if (!(await fsp.stat(root)).isDirectory()) fail('路径不是目录');
        const images = []; let visited = 0;
        const visit = async (folder, depth) => {
            signal?.throwIfAborted();
            if (depth > 32) fail('目录层级超过 32');
            for (const entry of await fsp.readdir(folder, { withFileTypes: true })) {
                if (++visited > 50000) fail('目录条目过多，请选择较小的子集');
                if (entry.isSymbolicLink()) continue;
                const file = path.join(folder, entry.name);
                if (entry.isDirectory() && recursive) await visit(file, depth + 1);
                if (entry.isFile() && DATASET_IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) images.push(file);
                if (images.length > 10000) fail('每次最多处理 10000 张图片，请拆分子集');
            }
        };
        await visit(root, 0); images.sort();
        return { root, images };
    }
    async inspectDirectory({ directory, recursive }, signal) {
        const { root, images } = await this.scan(directory, recursive === true, signal);
        const stats = { images: images.length, tagged: 0, described: 0, unreadable: 0 };
        let cursor = 0;
        await Promise.all(Array.from({ length: Math.min(images.length, 16) }, async () => {
            while (cursor < images.length) {
                signal?.throwIfAborted();
                const image = images[cursor++];
                try {
                    const caption = await readCaption(root, image);
                    if (caption.tags) stats.tagged++;
                    if (caption.nl) stats.described++;
                } catch { stats.unreadable++; }
            }
        }));
        return stats;
    }
    async start(body) {
        if (this.active) fail('请先等待当前打标任务结束', 409);
        if (body.booru === true) this.idle();
        // Reserve before asynchronous discovery so two starts cannot race.
        this.active = { id: 'scanning', options: { booru: body.booru === true } };
        try {
            if (body.booru !== true && body.nl !== true) fail('请至少启用一个标注通道');
            const options = { booru: body.booru === true, nl: body.nl === true,
                replace_underscores: body.replace_underscores ?? false,
                general_threshold: Number(body.general_threshold ?? 0.35), character_threshold: Number(body.character_threshold ?? 0.85), max_tags: Number(body.max_tags ?? 50) };
            if (typeof options.replace_underscores !== 'boolean') fail('replace_underscores 必须为布尔值');
            options.runtime_profile = runtimeProfile(body.runtime_profile || this.profile());
            options.use_gpu = body.use_gpu === undefined ? options.runtime_profile !== 'cpu' : body.use_gpu;
            if (typeof options.use_gpu !== 'boolean') fail('use_gpu 必须为布尔值');
            options.gpu_id = Number(body.gpu_id ?? 0);
            options.vlm_concurrency = Number(body.vlm_concurrency ?? 1);
            if (!Number.isInteger(options.vlm_concurrency) || options.vlm_concurrency < 1 || options.vlm_concurrency > 64) fail('VLM 并发数必须为 1–64');
            if (!Number.isInteger(options.gpu_id) || options.gpu_id < 0 || options.gpu_id > 63) fail('GPU 编号必须为 0–63');
            if (options.booru && options.use_gpu && options.runtime_profile === 'cpu') fail('请先安装并选择 GPU 环境');
            for (const key of ['general_threshold', 'character_threshold']) if (!Number.isFinite(options[key]) || options[key] < 0 || options[key] > 1) fail('阈值必须为 0–1');
            if (!Number.isInteger(options.max_tags) || options.max_tags < 0 || options.max_tags > 2000) fail('标签上限必须为 0–2000');
            const saved = this.settings(body.directory, body.project);
            const settings = options.nl ? this.providers.resolve(saved) : saved;
            const preset = settings.prompts.find(p => p.id === settings.prompt_id);
            options.caption_format = preset?.output_format || 'nl_caption';
            if (options.nl && !settings.provider_id && (!settings.endpoint || !settings.model)) fail('请先在打标页配置 Captioner 地址和模型');
            if (options.nl && preset) {
                const activeUser = settings.include_tags === false ? preset.user : preset.user_with_tags;
                const missing = missingPlaceholders(preset.system, activeUser, settings.prompt_variables);
                if (missing.length) fail(`请先填写提示词占位符：${missing.map(name => `{${name}}`).join('、')}`);
            }
            if (options.booru && (!this.environmentStatus(options.runtime_profile).installed || !this.status().downloaded)) fail('请先在设置中安装所选环境并下载 EVA02 模型');
            const scan = await this.scan(body.directory, body.recursive === true);
            if (!scan.images.length) fail('该目录没有支持的图片');
            const stems = new Set();
            for (const image of scan.images) { const stem = image.slice(0, -path.extname(image).length).toLowerCase(); if (stems.has(stem)) fail('存在同名不同扩展名图片，会竞争同一个 TXT，请先重命名'); stems.add(stem); }
            const job = { id: crypto.randomUUID(), root: scan.root, status: 'running', total: scan.images.length, processed: 0, written: 0, succeeded: 0, failed: 0, items: [], options, started: Date.now() };
            this.jobs.set(job.id, job); this.active = job;
            while (this.jobs.size > 10) this.jobs.delete(this.jobs.keys().next().value);
            job.controller = new AbortController();
            this.run(job, scan.images, settings).catch(() => {});
            return this.view(job);
        } catch (error) { this.active = null; throw error; }
    }
    view(job, offset = 0) { const { controller, ...data } = job; return { ...data, items: job.items.slice(offset, offset + 100), next: Math.min(offset + 100, job.items.length), count: job.items.length }; }
    get(id) { const job = this.jobs.get(id); if (!job) fail('处理记录不存在或服务已重启，请重新打开打标窗口', 404); return job; }
    async worker(signal, options = {}) {
        if (signal.aborted) fail('已取消');
        const profile = runtimeProfile(options.runtime_profile || this.profile());
        const device = options.use_gpu === false ? 'cpu' : profile;
        const child = this.spawnProcess(pythonAt(this.environment(profile)), [this.script, '--model-dir', this.models, '--device', device, '--gpu-id', String(options.gpu_id ?? 0)], { windowsHide: true, shell: false,
            env: { ...process.env, PYTHONIOENCODING: 'utf-8' } });
        this.workerChild = child; let pending, runtime, problem = '', exited = false;
        const lines = createInterface({ input: child.stdout });
        const abort = () => child.kill(); signal.addEventListener('abort', abort, { once: true });
        const reject = error => { problem = error.message; if (pending) { clearTimeout(pending.timer); pending.reject(error); pending = null; } };
        child.stderr.on('data', b => { problem = (problem + b.toString()).slice(-4000); });
        child.stdin.on('error', reject);
        child.once('error', reject);
        let resolveClosed;
        const closed = new Promise(resolve => { resolveClosed = resolve; });
        child.once('close', () => { exited = true; reject(Error(signal.aborted ? '已取消' : problem || 'Tagger 进程已退出')); signal.removeEventListener('abort', abort); lines.close(); resolveClosed(); });
        const close = async () => {
            if (!exited) child.kill();
            let timer;
            try { await Promise.race([closed, new Promise((_, rejectClose) => { timer = setTimeout(() => rejectClose(Error('Tagger 进程未退出，已停止后续 VLM 阶段')), 30000); })]); }
            finally { clearTimeout(timer); }
        };
        const wait = () => new Promise((resolve, rejectPromise) => {
            if (exited || problem && !child.pid) return rejectPromise(Error(problem || 'Tagger 已退出'));
            pending = { resolve, reject: rejectPromise, timer: setTimeout(() => { reject(Error('Tagger 响应超时')); child.kill(); }, 300000) };
        });
        lines.on('line', line => {
            try {
                const value = JSON.parse(line);
                if (value.provider) runtime = { provider: value.provider, warning: value.warning || '', requested: value.requested, gpu_id: value.gpu_id };
                if (pending) { const current = pending; pending = null; clearTimeout(current.timer); value.error ? current.reject(Error(value.error)) : current.resolve(value); }
            }
            catch { reject(Error('Tagger 输出格式错误')); }
        });
        try { const ready = await wait(); if (!runtime) runtime = ready; } catch (error) { await close(); throw error; }
        return { get runtime() { return runtime; }, tag: async (file, options) => { const result = wait(); child.stdin.write(JSON.stringify({ path: file, ...options }) + '\n'); return result; }, close };
    }
    async caption(file, tags, settings, signal) {
        const sharp = require('sharp');
        const data = await sharp(file, { limitInputPixels: 64 * 1024 ** 2 }).rotate().flatten({ background: '#ffffff' }).resize(1536, 1536, { fit: 'inside', withoutEnlargement: true }).jpeg({ quality: 90 }).toBuffer();
        const preset = settings.prompts.find(p => p.id === settings.prompt_id);
        const userPrompt = settings.include_tags === false ? preset.user : preset.user_with_tags;
        const builtins = { tags: settings.include_tags === false ? '' : tags, filename: path.basename(file) };
        const renderedSystem = renderPrompt(preset.system, settings.prompt_variables, builtins);
        const renderedUser = renderPrompt(userPrompt, settings.prompt_variables, builtins);
        const messages = [...(renderedSystem ? [{ role: 'system', content: renderedSystem }] : []), { role: 'user', content: [
            { type: 'text', text: renderedUser },
            { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${data.toString('base64')}` } }] }];
        let text;
        if (settings.kind === 'agy' || settings.kind === 'codex') {
            const request = { model: settings.model, messages, reasoning_effort: settings.effort };
            text = (await bridge(this, settings.kind, request, settings.timeout, signal)).text;
        } else {
            const timeout = AbortSignal.timeout(settings.timeout * 1000);
            const response = await this.fetchImpl(`${apiBase(settings.endpoint)}/chat/completions`, {
                method: 'POST', signal: AbortSignal.any([signal, timeout]),
                headers: { 'Content-Type': 'application/json', ...(settings.api_key ? { Authorization: `Bearer ${settings.api_key}` } : {}) },
                body: JSON.stringify({ model: settings.model, stream: false, max_tokens: settings.max_tokens, messages }) });
            if (!response.ok) fail(`Caption API 返回 HTTP ${response.status}；请检查地址、模型和认证`);
            text = (await response.json()).choices?.[0]?.message?.content;
        }
        if (typeof text !== 'string' || !text.trim()) fail('Caption API 未返回有效描述（模型须支持图片输入）');
        if (text.length > 100000) fail('描述超过大小限制');
        if (preset.output_format === 'danbooru_tags') return { tags: text.trim(), nl: '' };
        if (preset.output_format === 'both') {
            let parsed; try { parsed = JSON.parse(text.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '')); } catch { fail('Hybrid 预设需要返回包含 description 和 tags 的 JSON'); }
            if (typeof parsed.description !== 'string' || !parsed.description.trim() || typeof parsed.tags !== 'string' || !parsed.tags.trim()) fail('Hybrid 响应缺少 description 或 tags');
            return { tags: parsed.tags.trim(), nl: parsed.description.trim() };
        }
        return text.trim();
    }
    async run(job, images, settings) {
        let worker;
        const signal = job.controller.signal;
        const records = images.map(file => ({ path: path.relative(job.root, file), written: false }));
        const finalized = new Set();
        const finish = record => {
            if (finalized.has(record)) return;
            finalized.add(record);
            if (signal.aborted && !record.error) record.cancelled = true;
            if (record.written || !signal.aborted) {
                job.items.push({ ...record }); job.processed++;
                if (record.error) job.failed++;
                else if (!record.cancelled) job.succeeded++;
            }
        };
        const persist = async (file, record, tags, nl) => {
            record.caption_path = await writeCaption(job.root, file, tags, nl, signal);
            if (!record.written) { record.written = true; job.written++; }
        };
        job.tagged = 0; job.vlm_processed = 0; job.vlm_active = 0;
        try {
            if (job.options.booru) {
                job.phase = 'tagging';
                for (const [index, file] of images.entries()) {
                    if (signal.aborted) break;
                    const record = records[index]; job.current = record.path;
                    try {
                        const { nl } = await readCaption(job.root, file);
                        if (!worker) worker = await this.worker(signal, job.options);
                        const result = await worker.tag(file, job.options);
                        job.tagger_runtime = { ...worker.runtime, ...(result.provider ? { provider: result.provider, warning: result.warning || '', requested: result.requested, gpu_id: result.gpu_id } : {}), profile: job.options.runtime_profile };
                        const tags = result.tags.map(row => job.options.replace_underscores ? row.tag.replaceAll('_', ' ') : row.tag).join(', ');
                        await persist(file, record, tags, nl);
                    } catch (error) {
                        if (worker?.runtime?.provider) job.tagger_runtime = { ...worker.runtime, profile: job.options.runtime_profile };
                        if (!signal.aborted) record.error = error.message;
                    }
                    job.tagged++;
                    if (!job.options.nl || record.error) finish(record);
                }
                // A kill request alone does not release VRAM: wait for process exit.
                job.phase = 'unloading'; job.current = '';
                await worker?.close(); worker = null; this.workerChild = null;
            }
            if (job.options.nl && !signal.aborted) {
                job.phase = 'vlm'; job.current = '';
                const queue = images.map((file, index) => ({ file, record: records[index] })).filter(({ record }) => !finalized.has(record));
                job.vlm_total = queue.length;
                let cursor = 0;
                const consume = async () => {
                    while (!signal.aborted && cursor < queue.length) {
                        const { file, record } = queue[cursor++];
                        job.vlm_active++;
                        try {
                            let { tags, nl } = await readCaption(job.root, file);
                            if (signal.aborted) break;
                            const caption = await this.caption(file, settings.include_tags === false ? '' : tags, settings, signal);
                            if (typeof caption === 'string') nl = caption;
                            else { tags = caption.tags; if (job.options.caption_format === 'both') nl = caption.nl; }
                            await persist(file, record, tags, nl);
                        } catch (error) { if (!signal.aborted) record.error = error.message; }
                        finally { job.vlm_active--; job.vlm_processed++; finish(record); }
                    }
                };
                await Promise.all(Array.from({ length: Math.min(job.options.vlm_concurrency || 1, queue.length) }, consume));
            }
            if (signal.aborted) for (const record of records) if (record.written) finish(record);
            job.status = signal.aborted ? 'cancelled' : job.failed === job.total ? 'failed' : job.failed || job.tagger_runtime?.warning ? 'warning' : 'completed';
        } catch (error) { job.status = 'failed'; job.error = error.message; }
        finally {
            try { await worker?.close(); } catch (error) { job.status = 'failed'; job.error = error.message; }
            for (const record of records) if (record.written && !finalized.has(record)) { record.cancelled = true; finish(record); }
            this.workerChild = null; job.finished = Date.now(); job.current = ''; job.phase = ''; job.vlm_active = 0;
            if (this.active === job) this.active = null;
        }
    }
    mount(app) {
        app.use('/api/annotations', (req, res, next) => req.uiAccess ? next() : res.status(401).json({ error: '标注功能需要登录' }));
        const route = fn => async (req, res) => { try { await fn(req, res); } catch (error) { if (!res.headersSent && !res.destroyed) res.status(error.status || 400).json({ error: error.message }); } };
        app.get('/api/annotations/settings', route((req, res) => res.json(this.publicSettings(req.query.directory, req.query.project))));
        const providers = '/api/annotations/providers';
        app.get(providers, route((_req, res) => res.json(this.providers.list())));
        app.put(providers, route((req, res) => res.json(this.providers.save(req.body))));
        app.delete(providers + '/:id', route((req, res) => res.json(this.providers.remove(req.params.id))));
        app.post(providers + '/:id/models', route(async (req, res) => res.json(await this.providers.refresh(req.params.id))));
        app.put('/api/annotations/settings', route((req, res) => res.json(this.saveSettings(req.body, req.query.directory, req.query.project))));
        app.post('/api/annotations/captioner-models', route(async (req, res) => res.json(await this.availableModels(req.body, req.query.directory, req.query.project))));
        app.get('/api/annotations/models', route((_req, res) => res.json(this.status())));
        app.post('/api/annotations/models/:action', route((req, res) => res.status(202).json(this.maintain(req.params.action, req.body || {}))));
        app.post('/api/annotations/models-cancel', route((_req, res) => { this.controller?.abort(); res.json({ ok: true }); }));
        app.post('/api/annotations/inspect', route(async (req, res) => {
            const controller = new AbortController();
            res.once('close', () => controller.abort());
            const stats = await this.inspectDirectory(req.body || {}, controller.signal);
            if (!controller.signal.aborted) res.json(stats);
        }));
        app.post('/api/annotations/jobs', route(async (req, res) => res.status(202).json(await this.start(req.body))));
        app.get('/api/annotations/jobs/:id', route((req, res) => { const offset = Number(req.query.offset || 0); if (!Number.isSafeInteger(offset) || offset < 0) fail('分页参数无效'); res.json(this.view(this.get(req.params.id), offset)); }));
        app.post('/api/annotations/jobs/:id/cancel', route((req, res) => { this.get(req.params.id).controller?.abort(); res.json({ ok: true }); }));
    }
}
module.exports = { AnnotationService, normalizeSettings, RUNTIMES };
