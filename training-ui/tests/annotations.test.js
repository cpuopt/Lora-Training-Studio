const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const express = require('express');
const { EventEmitter } = require('node:events');
const { PassThrough } = require('node:stream');
const { AnnotationService, normalizeSettings } = require('../lib/annotations');
const { renderCaption, parseCaption, writeCaption } = require('../lib/annotation-sidecars');

test('global HTTP credentials stay out of projects and cannot follow a changed endpoint', async t => {
    const { service, root } = await fixture(t, { fetchImpl: async (url, options) => {
        assert.equal(url, 'https://example.test/v1/models');
        assert.equal(options.headers.Authorization, 'Bearer private-key');
        return Response.json({ data: [{ id: 'vision' }] });
    } });
    const row = { name: 'Shared', endpoint: 'https://example.test/v1', api_key: 'private-key' };
    const { id } = service.providers.save(row);
    await service.providers.refresh(id);
    for (const project of ['A', 'B']) {
        const view = service.saveSettings({ provider_id: id, provider_model: 'vision' }, undefined, project);
        assert.ok(!JSON.stringify(view).includes('private-key'));
        assert.ok(!(await fs.readFile(service.settingsFile(undefined, project), 'utf8')).includes('private-key'));
    }
    const reopened = new AnnotationService({ root });
    const saved = reopened.settings(undefined, 'A');
    assert.equal(reopened.providers.resolve(saved).api_key, 'private-key');
    reopened.providers.save({ id, name: 'Shared', endpoint: 'https://other.test/v1' });
    assert.equal(reopened.providers.get(id).api_key, '');
    assert.throws(() => reopened.providers.resolve(saved), /模型/);
    reopened.providers.remove(id);
    assert.throws(() => reopened.providers.resolve(saved), /删除/);
});

for (const kind of ['agy', 'codex']) test(kind + ' receives the image and effort only via stdin and writes Hybrid captions', async t => {
    const calls = [];
    const { service, directory } = await fixture(t, { spawnProcess: (_python, args) => {
        assert.equal(path.basename(args[1]), 'caption_bridge.py');
        const child = Object.assign(new EventEmitter(), { stdin: new PassThrough(), stdout: new PassThrough() });
        child.stdin.on('data', bytes => {
            const data = JSON.parse(bytes);
            calls.push(data);
            const response = data.action === 'models' ? { models: ['v'], efforts: { v: ['low'] } }
                : { text: JSON.stringify({ description: 'Blue square', tags: 'blue' }) };
            child.stdout.end(JSON.stringify(response));
            setImmediate(() => child.emit('close', 0));
        });
        return child;
    } });
    await service.providers.refresh(kind);
    const settings = service.publicSettings();
    settings.prompts.find(p => p.id === settings.prompt_id).output_format = 'both';
    configure(service, { prompts: settings.prompts, provider_id: kind, provider_model: 'v', effort: 'low' });
    const job = await service.start({ directory, nl: true, booru: false, vlm_concurrency: 16 });
    assert.equal(job.options.vlm_concurrency, 16);
    assert.equal((await finish(service, job.id)).succeeded, 1);
    assert.equal(calls[1].kind, kind);
    assert.equal(calls[1].request.reasoning_effort, 'low');
    assert.match(JSON.stringify(calls[1]), /data:image\/jpeg;base64,/);
    assert.ok(!JSON.stringify(calls).includes('secret-fixture-key'));
    assert.equal((await fs.readFile(path.join(directory, 'one.txt'), 'utf8')).trim(), 'blue\nBlue square');
    for (const name of ['two.png', 'three.png', 'four.png']) await fs.writeFile(path.join(directory, name), PNG);
    const gate = deferred();
    let started = 0;
    service.caption = async () => { started++; await gate.promise; return 'Updated'; };
    const queued = await service.start({ directory, nl: true, booru: false, vlm_concurrency: 3 });
    try {
        await until(() => started >= 3);
        assert.equal(service.get(queued.id).vlm_active, 3);
    } finally { gate.resolve(); }
    assert.equal((await finish(service, queued.id)).succeeded, 4);
    service.providers.save({ id: kind, name: kind, enabled: false });
    await assert.rejects(service.start({ directory, booru: false, nl: true }), /停用/);
});

const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAACXBIWXMAAAPoAAAD6AG1e1JrAAAADElEQVQImWP4//8/AAX+Av5Y8msOAAAAAElFTkSuQmCC', 'base64');
async function fixture(t, options = {}) {
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'anima-annotations-'));
    const service = new AnnotationService({ root, ...options });
    const directory = path.join(root, 'images'); await fs.mkdir(directory);
    await fs.writeFile(path.join(directory, 'one.png'), PNG);
    t.after(async () => { service.active?.controller?.abort(); service.controller?.abort(); assert.equal(path.dirname(root), os.tmpdir()); assert.match(path.basename(root), /^anima-annotations-/); await fs.rm(root, { recursive: true, force: true }); });
    return { root, directory, service };
}
async function finish(service, id) {
    const deadline = Date.now() + 5000;
    while (service.get(id).status === 'running') { if (Date.now() > deadline) throw Error('Job did not finish'); await new Promise(r => setTimeout(r, 5)); }
    return service.get(id);
}
function configure(service, extra = {}) {
    const settings = service.publicSettings();
    return service.saveSettings({ ...settings, endpoint: 'http://localhost:11434/v1', model: 'vision-model', api_key: 'secret-fixture-key', ...extra });
}
const deferred = () => { let resolve, reject; const promise = new Promise((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject }; };
async function until(condition) {
    const deadline = Date.now() + 3000;
    while (!condition()) { if (Date.now() > deadline) throw Error('Condition not reached'); await new Promise(resolve => setTimeout(resolve, 2)); }
}
test('VLM-only jobs keep the writer lock without reserving local compute', async t => {
    const { service, directory } = await fixture(t, { isBusy: () => true });
    configure(service);
    const caption = deferred();
    service.caption = () => caption.promise;
    const request = { directory, nl: true, booru: false };
    await assert.rejects(service.start({ ...request, booru: true }), { status: 409 });
    service.maintenance = { status: 'running' };
    const pending = service.start(request);
    assert.equal(service.localBusy(), true);
    service.maintenance.status = 'completed';
    assert.equal(service.localBusy(), false);
    await assert.rejects(service.start(request), { status: 409 });
    const job = await pending;
    assert.equal(service.busy(), true);
    assert.equal(service.localBusy(), false);
    await assert.rejects(service.start(request), { status: 409 });
    caption.resolve('Description.');
    assert.equal((await finish(service, job.id)).succeeded, 1);
    assert.equal(service.busy(), false);
});
test('all tags are saved and the tagger exit is awaited before any VLM request', async t => {
    const { service, directory } = await fixture(t); configure(service);
    await fs.writeFile(path.join(directory, 'two.png'), PNG);
    service.environmentStatus = () => ({ installed: true }); service.status = () => ({ downloaded: true });
    const exit = deferred(), events = []; let unloaded = false;
    service.worker = async () => ({ runtime: {}, tag: async file => { events.push(path.basename(file)); return { tags: [{ tag: 'new_tag' }] }; }, close: async () => { events.push('unload'); await exit.promise; unloaded = true; } });
    service.caption = async (_file, tags) => { assert.equal(unloaded, true); assert.equal(tags, 'new_tag'); events.push('vlm'); return 'Description.'; };
    const snapshot = await service.start({ directory, booru: true, nl: true, vlm_concurrency: 2 });
    await until(() => events.includes('unload'));
    assert.deepEqual(events, ['one.png', 'two.png', 'unload']);
    assert.equal(service.get(snapshot.id).phase, 'unloading');
    for (const name of ['one', 'two']) assert.equal(await fs.readFile(path.join(directory, name + '.txt'), 'utf8'), 'new_tag\n');
    exit.resolve(); const job = await finish(service, snapshot.id);
    assert.equal(job.succeeded, 2); assert.equal(job.written, 2); assert.equal(job.vlm_processed, 2);
});
test('Booru underscore conversion is optional, persists in settings, and reaches TXT and VLM context', async t => {
    const { service, directory } = await fixture(t); configure(service);
    service.environmentStatus = () => ({ installed: true }); service.status = () => ({ downloaded: true });
    service.worker = async () => ({ runtime: {}, tag: async () => ({ tags: [{ tag: 'blue_eyes' }, { tag: 'long_hair' }] }), close() {} });
    assert.equal(service.publicSettings().tagging.replace_underscores, false);
    for (const enabled of [true, false]) {
        const expected = enabled ? 'blue eyes, long hair' : 'blue_eyes, long_hair';
        service.saveSettings({ tagging: { replace_underscores: enabled } });
        assert.equal(service.publicSettings().tagging.replace_underscores, enabled);
        service.caption = async (_file, tags) => { assert.equal(tags, expected); return 'A girl with blue_eyes.'; };
        const snapshot = await service.start({ directory, booru: true, nl: true, replace_underscores: enabled });
        const job = await finish(service, snapshot.id);
        assert.equal(job.status, 'completed');
        assert.equal(job.options.replace_underscores, enabled);
        assert.equal(await fs.readFile(path.join(directory, 'one.txt'), 'utf8'), `${expected}\nA girl with blue_eyes.`);
    }
    await assert.rejects(service.start({ directory, booru: true, replace_underscores: 'true' }), /布尔值/);
    assert.throws(() => service.saveSettings({ tagging: { replace_underscores: 'true' } }), /布尔值/);
});
test('VLM concurrency continuously refills slots without waiting for a batch, including failures', async t => {
    const { service, directory } = await fixture(t); configure(service);
    for (const name of ['two', 'three', 'four', 'five']) await fs.writeFile(path.join(directory, name + '.png'), PNG);
    const calls = []; let active = 0, peak = 0;
    service.caption = async file => {
        const gate = deferred(); calls.push({ file, ...gate }); active++; peak = Math.max(peak, active);
        try { return await gate.promise; } finally { active--; }
    };
    const snapshot = await service.start({ directory, nl: true, vlm_concurrency: 2 });
    await until(() => calls.length === 2); assert.equal(active, 2);
    calls[1].resolve('Second finishes first.');
    await until(() => calls.length === 3); assert.equal(active, 2);
    calls[2].reject(Error('API failure'));
    await until(() => calls.length === 4); assert.equal(active, 2);
    calls[3].resolve('Fourth.'); await until(() => calls.length === 5);
    calls[4].resolve('Fifth.'); calls[0].resolve('First finishes last.');
    const job = await finish(service, snapshot.id);
    assert.equal(peak, 2); assert.equal(job.succeeded, 4); assert.equal(job.failed, 1); assert.equal(job.processed, 5); assert.equal(job.vlm_active, 0);
    assert.equal(job.status, 'warning');
    for (const call of calls.filter((_, index) => index !== 2)) assert.match(await fs.readFile(call.file.replace(/\.png$/, '.txt'), 'utf8'), /^\n.+/);
});
test('cancelling concurrent VLM work aborts in-flight calls, stops replenishing and keeps all tags', async t => {
    const { service, directory } = await fixture(t); configure(service);
    for (const name of ['two', 'three', 'four']) await fs.writeFile(path.join(directory, name + '.png'), PNG);
    service.environmentStatus = () => ({ installed: true }); service.status = () => ({ downloaded: true });
    service.worker = async () => ({ runtime: {}, tag: async () => ({ tags: [{ tag: 'saved_tag' }] }), close() {} });
    let calls = 0, aborted = 0;
    service.caption = async (_file, _tags, _settings, signal) => { calls++; return new Promise((_, reject) => signal.addEventListener('abort', () => { aborted++; reject(Error('aborted')); }, { once: true })); };
    const snapshot = await service.start({ directory, booru: true, nl: true, vlm_concurrency: 2 });
    await until(() => calls === 2); service.get(snapshot.id).controller.abort();
    const job = await finish(service, snapshot.id);
    assert.equal(calls, 2); assert.equal(aborted, 2); assert.equal(job.status, 'cancelled'); assert.equal(job.written, 4); assert.equal(job.items.length, 4);
    for (const name of ['one', 'two', 'three', 'four']) assert.equal(await fs.readFile(path.join(directory, name + '.txt'), 'utf8'), 'saved_tag\n');
});
test('VLM concurrency defaults to one and rejects invalid start and saved settings values', async t => {
    const { service, directory } = await fixture(t); configure(service);
    assert.equal(service.publicSettings().tagging.vlm_concurrency, 1);
    for (const value of [0, 65, 1.5, 'bad']) {
        await assert.rejects(service.start({ directory, nl: true, vlm_concurrency: value }), /并发数/);
        assert.throws(() => service.saveSettings({ tagging: { vlm_concurrency: value } }), /并发数/);
    }
});
test('settings preserve secrets without returning keys and manage exact prompts', async t => {
    const { service } = await fixture(t);
    const result = configure(service);
    assert.equal(result.has_key, true); assert.equal(result.api_key, undefined);
    service.saveSettings({ ...result, api_key: '' }); assert.equal(service.settings().api_key, 'secret-fixture-key');
    service.saveSettings({ ...result, clear_key: true }); assert.equal(service.settings().api_key, '');
    assert.throws(() => normalizeSettings({ ...result, endpoint: 'file:///etc/passwd' }));
    assert.throws(() => normalizeSettings({ ...result, prompts: [] }));
    assert.throws(() => normalizeSettings({ ...result, max_tokens: -1 }));
});
test('TXT always has a tag line and a description line, including missing channels', () => {
    assert.equal(renderCaption('1girl, blue_eyes,', 'A girl, smiling.\nShe waves.'), '1girl, blue_eyes\nA girl, smiling. She waves.');
    assert.equal(renderCaption('1girl', ''), '1girl\n');
    assert.equal(renderCaption('', 'She smiles.'), '\nShe smiles.');
    assert.equal(renderCaption('', ''), '\n');
    assert.deepEqual(parseCaption('1girl, blue_eyes,\r\nA girl smiles.\r\nMore description.'), { tags: '1girl, blue_eyes', nl: 'A girl smiles. More description.' });
    assert.deepEqual(parseCaption('1girl, blue_eyes'), { tags: '1girl, blue_eyes', nl: '' });
    assert.deepEqual(parseCaption('A girl smiles.'), { tags: '', nl: 'A girl smiles.' });
    assert.deepEqual(parseCaption('1girl, blue_eyes, A girl with blue eyes stands nearby.'), { tags: '1girl, blue_eyes', nl: 'A girl with blue eyes stands nearby.' });
});
test('VLM immediately replaces the description line of existing TXT, preserves tags and creates no backups', async t => {
    const { directory, service } = await fixture(t); configure(service);
    const target = path.join(directory, 'one.txt'); await fs.writeFile(target, 'old_tag\nOriginal description.');
    service.caption = async (_file, tags) => { assert.equal(tags, 'old_tag'); return 'A girl, smiling, waves.'; };
    const first = await service.start({ directory, nl: true }); await finish(service, first.id);
    assert.equal(service.get(first.id).written, 1); assert.equal(service.get(first.id).succeeded, 1);
    assert.equal(await fs.readFile(target, 'utf8'), 'old_tag\nA girl, smiling, waves.');
    assert.deepEqual((await fs.readdir(directory)).sort(), ['one.png', 'one.txt']);
    assert.equal(service.export, undefined);
    assert.equal(service.get(first.id).items[0].tags, undefined, 'job receipts must not hold caption drafts');
    assert.equal(service.get(first.id).items[0].nl, undefined);
    assert.deepEqual(await fs.readFile(path.join(directory, 'one.png')), PNG);
});
test('OpenAI-compatible request uses saved prompts, tag context and image without leaking key in public state', async t => {
    let request;
    const { service, directory } = await fixture(t, { fetchImpl: async (url, options) => { request = { url, ...options, body: JSON.parse(options.body) }; return { ok: true, json: async () => ({ choices: [{ message: { content: 'Visible description.' } }] }) }; } });
    configure(service);
    const result = await service.caption(path.join(directory, 'one.png'), 'blue_eyes', service.settings(), new AbortController().signal);
    assert.equal(result, 'Visible description.'); assert.equal(request.url, 'http://localhost:11434/v1/chat/completions');
    assert.equal(request.body.messages[0].content, service.settings().prompts.find(p => p.id === service.settings().prompt_id).system);
    assert.match(request.body.messages[1].content[0].text, /blue_eyes/);
    assert.match(request.body.messages[1].content[1].image_url.url, /^data:image\/jpeg;base64,/);
    assert.equal(request.headers.Authorization, 'Bearer secret-fixture-key');
    assert.ok(!JSON.stringify(service.status()).includes('secret-fixture-key'));
});
test('failed or cancelled VLM calls never replace the previous TXT', async t => {
    const { service, directory } = await fixture(t); configure(service);
    const target = path.join(directory, 'one.txt'); await fs.writeFile(target, 'old_tag\nOld description.');
    service.caption = async () => { throw Error('fixture failure'); };
    let snapshot = await service.start({ directory, nl: true }); let job = await finish(service, snapshot.id);
    assert.equal(job.failed, 1); assert.equal(job.status, 'failed'); assert.match(job.items[0].error, /fixture failure/);
    assert.equal(await fs.readFile(target, 'utf8'), 'old_tag\nOld description.'); assert.equal(job.written, 0);
    service.caption = async () => { service.active.controller.abort(); return 'Not committed after cancellation'; };
    snapshot = await service.start({ directory, nl: true }); job = await finish(service, snapshot.id);
    assert.equal(job.status, 'cancelled'); assert.equal(job.items.length, 0);
    assert.equal(await fs.readFile(target, 'utf8'), 'old_tag\nOld description.');
});
test('simultaneous starts and training conflict are rejected, same-stem images cannot collide', async t => {
    const { service, directory } = await fixture(t); configure(service);
    service.caption = async () => 'Description';
    const first = service.start({ directory, nl: true });
    await assert.rejects(service.start({ directory, nl: true }), error => error.status === 409);
    const snapshot = await first; await finish(service, snapshot.id);
    service.isBusy = () => true; await assert.rejects(service.start({ directory, booru: true }), error => error.status === 409);
    service.isBusy = () => false;
    await fs.writeFile(path.join(directory, 'one.jpg'), PNG);
    await assert.rejects(service.start({ directory, nl: true }), /同名/);
});
test('scan is nonrecursive by default and direct writes reject symlink targets', async t => {
    const { service, directory, root } = await fixture(t); configure(service);
    await fs.mkdir(path.join(directory, 'nested')); await fs.writeFile(path.join(directory, 'nested', 'two.png'), PNG);
    assert.equal((await service.scan(directory)).images.length, 1); assert.equal((await service.scan(directory, true)).images.length, 2);
    service.caption = async () => 'Description';
    await fs.writeFile(path.join(root, 'outside.txt'), 'Do not modify');
    try { await fs.symlink(path.join(root, 'outside.txt'), path.join(directory, 'one.txt')); }
    catch (error) { if (error.code === 'EPERM') return; throw error; }
    const snapshot = await service.start({ directory, nl: true }); const job = await finish(service, snapshot.id);
    assert.equal(job.written, 0); assert.equal(job.failed, 1);
    assert.equal(await fs.readFile(path.join(root, 'outside.txt'), 'utf8'), 'Do not modify');
    await assert.rejects(writeCaption(directory, path.join(root, 'outside.png'), 'tag', '', new AbortController().signal));
});
test('annotation API requires authenticated access', async t => {
    const { service } = await fixture(t), app = express(); app.use(express.json()); service.mount(app);
    const server = app.listen(0, '127.0.0.1'); await new Promise(r => server.on('listening', r));
    t.after(() => new Promise(r => server.close(r)));
    const result = await fetch(`http://127.0.0.1:${server.address().port}/api/annotations/settings`);
    assert.equal(result.status, 401);
});

test('tagger worker exchanges JSONL, respects zero thresholds and surfaces per-image failures', async t => {
    let request;
    const child = new EventEmitter(); child.pid = 12345;
    child.stdout = new PassThrough(); child.stderr = new PassThrough(); child.stdin = new PassThrough();
    child.kill = () => { child.emit('close', 0); return true; };
    child.stdin.on('data', data => {
        request = JSON.parse(data.toString());
        child.stdout.write(JSON.stringify(request.path === 'bad.png' ? { error: 'bad image' } : { tags: [{ tag: '1girl', confidence: .9 }] }) + '\n');
    });
    const { service } = await fixture(t, { spawnProcess: (_command, args, options) => { assert.ok(args.includes('--model-dir')); assert.equal(options.shell, false); queueMicrotask(() => child.stdout.write('{"ready":true}\n')); return child; } });
    const worker = await service.worker(new AbortController().signal);
    const result = await worker.tag('one.png', { general_threshold: 0, character_threshold: 0, max_tags: 0 });
    assert.equal(result.tags[0].tag, '1girl'); assert.equal(request.general_threshold, 0);
    await assert.rejects(worker.tag('bad.png', { general_threshold: .35 }), /bad image/);
    worker.close();
});
test('worker close resolves only after the child process has actually closed', async t => {
    const child = new EventEmitter(); child.pid = 12345;
    child.stdout = new PassThrough(); child.stderr = new PassThrough(); child.stdin = new PassThrough();
    let killed = false;
    child.kill = () => { killed = true; return true; };
    const { service } = await fixture(t, { spawnProcess: () => { queueMicrotask(() => child.stdout.write('{"ready":true}\n')); return child; } });
    const worker = await service.worker(new AbortController().signal);
    let closed = false;
    const closing = worker.close().then(() => { closed = true; });
    await Promise.resolve(); assert.equal(killed, true); assert.equal(closed, false);
    child.emit('close', 0); await closing; assert.equal(closed, true);
});
test('uv installs into a separate environment, records readiness only after dependency verification', async t => {
    const { service, root } = await fixture(t); const calls = [];
    service.command = async (command, args) => { calls.push([command, ...args]); if (args.includes('--probe')) return JSON.stringify({ ready: true, providers: ['CPUExecutionProvider'] }); };
    const task = { action: 'install', status: 'running', log: '' };
    await service.runMaintenance(task, new AbortController().signal);
    assert.equal(task.status, 'completed');
    assert.ok(calls[0].includes('venv')); assert.ok(calls[0].includes(path.join(root, '.runtime', 'annotations', 'venv')));
    assert.ok(calls[1].includes('uninstall'));
    assert.ok(calls[2].includes('hardlink')); assert.ok(calls[2].includes('onnxruntime==1.22.1'));
    assert.ok(calls[3].includes('--probe')); assert.ok(JSON.parse(await fs.readFile(path.join(service.base, 'environment-ready.json'))).python);
    service.command = async () => { throw Error('installer failure'); };
    await service.runMaintenance({ action: 'install', log: '' }, new AbortController().signal);
    await assert.rejects(fs.access(path.join(service.base, 'environment-ready.json')));
});

test('CUDA installs bundled runtime dependencies in a separate uv environment and never overwrites CPU readiness', async t => {
    const { service } = await fixture(t), calls = [];
    await fs.mkdir(service.base, { recursive: true });
    await fs.writeFile(service.receiptFile('cpu'), '{"cpu-preserved":true}');
    service.command = async (command, args) => { calls.push([command, ...args]); if (args.includes('--probe')) return JSON.stringify({ ready: true, providers: ['CUDAExecutionProvider', 'CPUExecutionProvider'] }); };
    const task = { action: 'install', profile: 'cuda', status: 'running', log: '' };
    await service.runMaintenance(task, new AbortController().signal);
    assert.equal(task.status, 'completed'); assert.equal(service.profile(), 'cuda');
    assert.equal(service.env, path.join(service.base, 'venv-cuda'));
    assert.ok(calls[2].includes('onnxruntime-gpu[cuda,cudnn]==1.22.0'));
    assert.ok(!calls[2].includes('onnxruntime==1.22.1'));
    assert.equal(JSON.parse(await fs.readFile(service.receiptFile('cpu')))['cpu-preserved'], true);
    const failed = { action: 'install', profile: 'directml', log: '' };
    service.command = async () => { throw Error('failed installation'); };
    await service.runMaintenance(failed, new AbortController().signal);
    assert.equal(failed.status, 'failed'); assert.equal(service.profile(), 'cuda');
    assert.throws(() => service.maintain('install', { profile: '../escape' }), /环境类型/);
});

test('model checks persist the actual CPU fallback and warning even in a CUDA environment', async t => {
    const { service } = await fixture(t);
    await fs.mkdir(path.dirname(require('../lib/environment-manager').pythonAt(service.environment('cuda'))), { recursive: true });
    await fs.writeFile(require('../lib/environment-manager').pythonAt(service.environment('cuda')), 'fixture');
    await fs.writeFile(service.receiptFile('cuda'), '{}');
    service.command = async () => JSON.stringify({ ready: true, provider: 'CPUExecutionProvider', requested: 'cuda', warning: 'CUDA initialization failed; using CPU' });
    const task = { action: 'check', profile: 'cuda', log: '' };
    await service.runMaintenance(task, new AbortController().signal);
    assert.equal(task.status, 'completed'); assert.match(task.warning, /using CPU/);
    assert.equal(service.environmentStatus('cuda').check.provider, 'CPUExecutionProvider');
});

test('GPU worker arguments select the isolated environment and device ID; a GPU environment can force CPU', async t => {
    const children = [];
    const { service } = await fixture(t, { spawnProcess: (command, args) => {
        const child = new EventEmitter(); child.pid = 123;
        child.stdout = new PassThrough(); child.stderr = new PassThrough(); child.stdin = new PassThrough(); child.kill = () => child.emit('close', 0);
        children.push({ command, args }); queueMicrotask(() => child.stdout.write('{"ready":true,"provider":"CUDAExecutionProvider"}\n'));
        return child;
    } });
    let worker = await service.worker(new AbortController().signal, { runtime_profile: 'cuda', use_gpu: true, gpu_id: 3 }); worker.close();
    assert.ok(children[0].command.includes('venv-cuda'));
    assert.equal(children[0].args[children[0].args.indexOf('--device') + 1], 'cuda');
    assert.equal(children[0].args[children[0].args.indexOf('--gpu-id') + 1], '3');
    worker = await service.worker(new AbortController().signal, { runtime_profile: 'cuda', use_gpu: false }); worker.close();
    assert.equal(children[1].args[children[1].args.indexOf('--device') + 1], 'cpu');
});

test('requested GPU fallback remains visible in job progress and CPU-only environments cannot pretend to run CUDA', async t => {
    const { service, directory } = await fixture(t);
    await assert.rejects(service.start({ directory, booru: true, runtime_profile: 'cpu', use_gpu: true }), /选择 GPU 环境/);
    service.environmentStatus = profile => ({ profile, installed: true });
    service.status = () => ({ downloaded: true });
    service.worker = async () => ({ runtime: { provider: 'CUDAExecutionProvider' }, tag: async () => ({ tags: [{ tag: 'solo' }], provider: 'CPUExecutionProvider', requested: 'cuda', gpu_id: 1, warning: 'GPU inference failed; using CPU: out of memory' }), close() {} });
    const snapshot = await service.start({ directory, booru: true, runtime_profile: 'cuda', use_gpu: true, gpu_id: 1 });
    const job = await finish(service, snapshot.id);
    assert.equal(job.status, 'warning'); assert.equal(await fs.readFile(path.join(directory, 'one.txt'), 'utf8'), 'solo\n');
    assert.equal(job.tagger_runtime.provider, 'CPUExecutionProvider'); assert.match(job.tagger_runtime.warning, /out of memory/);
});

test('captioner settings are isolated by dataset directory; legacy presets migrate without losing either user prompt', async t => {
    const { service, directory, root } = await fixture(t);
    await fs.mkdir(service.base, { recursive: true });
    await fs.writeFile(path.join(service.base, 'settings.json'), JSON.stringify({ endpoint: 'http://legacy/v1', model: 'legacy', api_key: 'old-key', prompt_id: 'mine', prompts: [{ id: 'mine', name: 'Mine', system: 'My system', user: 'Reference: {tags}' }] }));
    const migrated = service.publicSettings(directory);
    assert.equal(migrated.prompts.find(p => p.id === 'mine').user_with_tags, 'Reference: {tags}');
    assert.ok(!migrated.prompts.find(p => p.id === 'mine').user.includes('{tags}'));
    assert.equal(migrated.prompts.filter(p => p.source?.startsWith('sorter-')).length, 16);
    const saved = service.saveSettings({ ...migrated, model: 'dataset-A', include_tags: false }, directory);
    assert.equal(saved.include_tags, false); assert.equal(saved.api_key, undefined);
    assert.equal(service.settings(directory).api_key, 'old-key');
    assert.equal(service.settings(path.join(root, 'other')).model, 'legacy');
    service.saveSettings({ ...saved, prompts: saved.prompts.filter(p => p.id !== 'short_caption') }, directory);
    assert.ok(!service.settings(directory).prompts.some(p => p.id === 'short_caption'), 'deleted imported presets should not reappear after saving');
});

test('available-model discovery uses unsaved endpoint, scoped saved key and returns sorted unique IDs', async t => {
    const requests = [];
    const { service, directory } = await fixture(t, { fetchImpl: async (url, options) => { requests.push({ url, ...options }); return { ok: true, json: async () => ({ data: [{ id: 'vision-b' }, { id: 'vision-a' }, { id: 'vision-b' }, { bad: 1 }] }) }; } });
    service.saveSettings({ ...service.publicSettings(directory), api_key: 'scoped-key' }, directory);
    const result = await service.availableModels({ endpoint: 'http://new-server/v1/chat/completions', api_key: '' }, directory);
    assert.deepEqual(result.models, ['vision-a', 'vision-b']);
    assert.equal(requests[0].url, 'http://new-server/v1/models'); assert.equal(requests[0].headers.Authorization, 'Bearer scoped-key');
    assert.equal(service.settings(directory).endpoint, '', 'fetching models must not silently save the connection');
    await service.availableModels({ endpoint: 'http://local/v1', clear_key: true }, directory);
    assert.equal(requests[1].headers.Authorization, undefined);
});

test('context switch chooses separately saved templates and never sends tags when disabled', async t => {
    const messages = [];
    const { service, directory } = await fixture(t, { fetchImpl: async (_url, options) => { messages.push(JSON.parse(options.body).messages); return { ok: true, json: async () => ({ choices: [{ message: { content: 'A visible subject.' } }] }) }; } });
    const settings = { ...service.publicSettings(), endpoint: 'http://local/v1', model: 'vision', prompt_id: 'pair', prompts: [{ id: 'pair', name: 'Pair', system: 'Exact system', user: 'Plain caption for {filename}', user_with_tags: 'Grounded caption: {tags}', output_format: 'nl_caption' }] };
    service.saveSettings({ ...settings, include_tags: false });
    await service.caption(path.join(directory, 'one.png'), 'SECRET_TAG_CONTEXT', service.settings(), new AbortController().signal);
    assert.equal(messages[0][1].content[0].text, 'Plain caption for one.png'); assert.ok(!JSON.stringify(messages[0]).includes('SECRET_TAG_CONTEXT'));
    service.saveSettings({ ...service.publicSettings(), include_tags: true });
    await service.caption(path.join(directory, 'one.png'), 'blue_eyes', service.settings(), new AbortController().signal);
    assert.equal(messages[1][1].content[0].text, 'Grounded caption: blue_eyes');
    assert.equal(service.settings().prompts[0].user, 'Plain caption for {filename}');
    assert.throws(() => normalizeSettings({ ...settings, prompts: [{ ...settings.prompts[0], user_with_tags: 'missing token' }] }), /\{tags\}/);
});

test('all copied preset output formats are interpreted as the corresponding caption channels', async t => {
    let responseText = 'tag_one, tag_two';
    const { service, directory } = await fixture(t, { fetchImpl: async () => ({ ok: true, json: async () => ({ choices: [{ message: { content: responseText } }] }) }) });
    configure(service, { prompt_id: 'vlm_danbooru' });
    let snapshot = await service.start({ directory, nl: true }); let job = await finish(service, snapshot.id);
    assert.equal(job.options.caption_format, 'danbooru_tags'); assert.equal(await fs.readFile(path.join(directory, 'one.txt'), 'utf8'), 'tag_one, tag_two\n');
    configure(service, { prompt_id: 'vlm_hybrid' }); responseText = '{"description":"A subject smiles.","tags":"smile, solo"}';
    snapshot = await service.start({ directory, nl: true }); job = await finish(service, snapshot.id);
    assert.equal(await fs.readFile(path.join(directory, 'one.txt'), 'utf8'), 'smile, solo\nA subject smiles.');
    responseText = 'not valid JSON'; snapshot = await service.start({ directory, nl: true }); job = await finish(service, snapshot.id);
    assert.equal(job.status, 'failed'); assert.match(job.items[0].error, /Hybrid/);
    assert.equal(await fs.readFile(path.join(directory, 'one.txt'), 'utf8'), 'smile, solo\nA subject smiles.');
});

test('tag-only and VLM-only runs communicate through TXT, including after restarting the service', async t => {
    const { service, directory, root } = await fixture(t); configure(service);
    service.environmentStatus = () => ({ installed: true }); service.status = () => ({ downloaded: true });
    service.worker = async () => ({ runtime: { provider: 'CPUExecutionProvider' }, tag: async () => ({ tags: [{ tag: '1girl' }, { tag: 'blue_eyes' }] }), close() {} });
    const target = path.join(directory, 'one.txt');
    await fs.writeFile(target, 'old_tag\nPreserved description.');
    let snapshot = await service.start({ directory, booru: true }); await finish(service, snapshot.id);
    assert.equal(await fs.readFile(target, 'utf8'), '1girl, blue_eyes\nPreserved description.');
    const restarted = new AnnotationService({ root });
    restarted.caption = async (_file, tags) => { assert.equal(tags, '1girl, blue_eyes'); return 'New description.\nOne line only.'; };
    snapshot = await restarted.start({ directory, nl: true }); await finish(restarted, snapshot.id);
    assert.equal(await fs.readFile(target, 'utf8'), '1girl, blue_eyes\nNew description. One line only.');
    restarted.saveSettings({ ...restarted.publicSettings(), include_tags: false });
    restarted.caption = async (_file, tags) => { assert.equal(tags, ''); return 'No tag context.'; };
    snapshot = await restarted.start({ directory, nl: true }); await finish(restarted, snapshot.id);
    assert.equal(await fs.readFile(target, 'utf8'), '1girl, blue_eyes\nNo tag context.');
});

test('tag stage is saved before VLM starts and survives VLM failure or cancellation', async t => {
    const { service, directory } = await fixture(t); configure(service);
    service.environmentStatus = () => ({ installed: true }); service.status = () => ({ downloaded: true });
    service.worker = async () => ({ runtime: {}, tag: async () => ({ tags: [{ tag: 'new_tag' }] }), close() {} });
    const target = path.join(directory, 'one.txt'); await fs.writeFile(target, 'old_tag\nOld description.');
    service.caption = async (_file, tags) => {
        assert.equal(tags, 'new_tag'); assert.equal(await fs.readFile(target, 'utf8'), 'new_tag\nOld description.');
        throw Error('VLM fixture error');
    };
    let snapshot = await service.start({ directory, booru: true, nl: true }); let job = await finish(service, snapshot.id);
    assert.equal(job.failed, 1); assert.equal(job.written, 1); assert.equal(job.items[0].written, true);
    assert.equal(await fs.readFile(target, 'utf8'), 'new_tag\nOld description.');
    service.caption = async () => { service.active.controller.abort(); return 'Cancelled response'; };
    snapshot = await service.start({ directory, booru: true, nl: true }); job = await finish(service, snapshot.id);
    assert.equal(job.status, 'cancelled'); assert.equal(job.written, 1); assert.equal(job.items[0].cancelled, true);
    assert.equal(await fs.readFile(target, 'utf8'), 'new_tag\nOld description.');
});

test('VLM without tags writes only line two and an invalid existing TXT is never silently replaced', async t => {
    const { service, directory } = await fixture(t); configure(service);
    service.caption = async (_file, tags) => { assert.equal(tags, ''); return 'First description.'; };
    let snapshot = await service.start({ directory, nl: true }); await finish(service, snapshot.id);
    const target = path.join(directory, 'one.txt'); assert.equal(await fs.readFile(target, 'utf8'), '\nFirst description.');
    const invalid = Buffer.from([0xff, 0xfe, 0xff]); await fs.writeFile(target, invalid);
    snapshot = await service.start({ directory, nl: true }); const job = await finish(service, snapshot.id);
    assert.equal(job.failed, 1); assert.deepEqual(await fs.readFile(target), invalid);
});

test('authenticated start API writes TXT without an export request and the old export route is gone', async t => {
    const { service, directory } = await fixture(t); configure(service);
    service.caption = async () => 'Written by the start API.';
    const app = express(); app.use(express.json()); app.use((req, _res, next) => { req.uiAccess = { authenticated: true }; next(); }); service.mount(app);
    const server = app.listen(0, '127.0.0.1'); await new Promise(r => server.on('listening', r));
    t.after(() => new Promise(r => server.close(r)));
    const base = `http://127.0.0.1:${server.address().port}/api/annotations/jobs`;
    const response = await fetch(base, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ directory, nl: true }) });
    assert.equal(response.status, 202); const snapshot = await response.json(); await finish(service, snapshot.id);
    assert.equal(await fs.readFile(path.join(directory, 'one.txt'), 'utf8'), '\nWritten by the start API.');
    const progress = await (await fetch(`${base}/${snapshot.id}`)).json();
    assert.equal(progress.written, 1); assert.equal(progress.items[0].nl, undefined);
    assert.equal((await fetch(`${base}/${snapshot.id}/export`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })).status, 404);
});

test('directory inspection counts tags and descriptions independently and respects recursion', async t => {
    const { service, directory } = await fixture(t);
    for (const name of ['tags-only', 'description-only', 'invalid', 'empty']) {
        await fs.writeFile(path.join(directory, `${name}.png`), PNG);
    }
    await fs.writeFile(path.join(directory, 'one.txt'), 'solo, blue eyes\nA portrait in bright morning light.');
    await fs.writeFile(path.join(directory, 'tags-only.txt'), 'solo, blue_eyes');
    await fs.writeFile(path.join(directory, 'description-only.txt'), '\nA portrait in bright morning light.');
    await fs.writeFile(path.join(directory, 'invalid.txt'), Buffer.from([0xff]));
    await fs.writeFile(path.join(directory, 'empty.txt'), ' \n ');
    await fs.writeFile(path.join(directory, 'orphan.txt'), 'tag\nAn unrelated description.');
    const nested = path.join(directory, 'nested');
    await fs.mkdir(nested);
    await fs.writeFile(path.join(nested, 'legacy.png'), PNG);
    await fs.writeFile(path.join(nested, 'legacy.txt'), 'solo, A portrait in bright morning light.');

    const app = express(); app.use(express.json());
    app.use((req, _res, next) => { if (req.get('X-Test-Auth')) req.uiAccess = {}; next(); });
    service.mount(app);
    const server = app.listen(0, '127.0.0.1');
    await new Promise(resolve => server.on('listening', resolve));
    t.after(() => new Promise(resolve => server.close(resolve)));
    const url = `http://127.0.0.1:${server.address().port}/api/annotations/inspect`;
    async function inspect(recursive, authenticated = true) {
        return fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json', ...(authenticated ? { 'X-Test-Auth': 'yes' } : {}) }, body: JSON.stringify({ directory, recursive }) });
    }
    assert.equal((await inspect(false, false)).status, 401);
    assert.deepEqual(await (await inspect(false)).json(), { images: 5, tagged: 2, described: 2, unreadable: 1 });
    assert.deepEqual(await (await inspect(true)).json(), { images: 6, tagged: 3, described: 3, unreadable: 1 });
});

test('cancelling a later image preserves the TXT already written for the earlier image', async t => {
    const { service, directory } = await fixture(t); configure(service);
    await fs.writeFile(path.join(directory, 'two.png'), PNG); let calls = 0;
    service.caption = async () => { if (++calls === 2) service.active.controller.abort(); return 'Completed description.'; };
    const snapshot = await service.start({ directory, nl: true }); const job = await finish(service, snapshot.id);
    assert.equal(job.status, 'cancelled'); assert.equal(job.written, 1); assert.equal(job.processed, 1);
    assert.equal(await fs.readFile(path.join(directory, 'one.txt'), 'utf8'), '\nCompleted description.');
    await assert.rejects(fs.access(path.join(directory, 'two.txt')));
});

test('every modal option survives a service restart per project, including zero values and model-list cache', async t => {
    const { service, directory, root } = await fixture(t);
    const tagging = { booru: false, nl: true, recursive: true, replace_underscores: true, general_threshold: 0, character_threshold: .73, max_tags: 0, runtime_profile: 'cuda', use_gpu: false, gpu_id: 3, vlm_concurrency: 3 };
    const initial = service.publicSettings(directory, 'Project A');
    service.saveSettings({ ...initial, tagging, directory: ` ${directory} `, endpoint: 'http://project-a/v1', model: 'vision-a', api_key: 'key-a', include_tags: false, prompt_id: 'short_caption', max_tokens: 2048, timeout: 210, available_models: ['vision-a', 'vision-b'] }, directory, 'Project A');
    const restarted = new AnnotationService({ root });
    const restored = restarted.publicSettings(directory, 'Project A');
    assert.deepEqual(restored.tagging, tagging);
    assert.equal(restarted.publicSettings(undefined, 'Project A').directory, directory);
    assert.equal(restored.model, 'vision-a'); assert.equal(restored.api_key, undefined); assert.equal(restored.has_key, true);
    assert.deepEqual(restored.available_models, ['vision-a', 'vision-b']);
    assert.equal(restored.prompt_id, 'short_caption'); assert.equal(restored.max_tokens, 2048); assert.equal(restored.timeout, 210); assert.equal(restored.include_tags, false);
    assert.equal(restarted.settings(path.join(root, 'another-subset'), 'Project A').model, 'vision-a', 'subsets of the same project share its modal configuration');
    assert.equal(restarted.settings(directory, 'Project B').model, '', 'projects using the same image directory must remain isolated');
    assert.equal(restarted.settings(directory, 'Project B').api_key, '');
    assert.equal(restarted.publicSettings(undefined, 'Project B').directory, '');
    assert.notEqual(restarted.settingsFile(directory, 'Project A'), restarted.settingsFile(directory, 'Project B'));
    assert.equal(restarted.settingsFile(directory, 'Project A'), restarted.settingsFile(path.join(root, 'another-subset'), 'Project A'));
});

test('project clone copies the complete annotation settings into an independent project file', async t => {
    const { service, directory, root } = await fixture(t);
    const sourceProject = 'Project A', targetProject = `${sourceProject}_copy`;
    const jobs = path.join(root, 'jobs');
    await fs.mkdir(path.join(jobs, sourceProject), { recursive: true });
    service.saveSettings({ directory, endpoint: 'http://project-a/v1', model: 'vision-a', api_key: 'test-key',
        prompt_id: 'short_caption', available_models: ['vision-a'], tagging: { max_tags: 0, recursive: true } }, directory, sourceProject);

    const app = express();
    app.use(express.json());
    const serverSource = await fs.readFile(path.join(__dirname, '../server.js'), 'utf8');
    const route = serverSource.slice(serverSource.indexOf("app.post('/api/jobs/:name/clone'"), serverSource.indexOf('// --- Prompts API ---'));
    require('node:vm').runInNewContext(route, {
        app, path, fs: require('node:fs'), annotationService: service, JOBS_DIR: jobs,
        sanitizeName: name => name, getJobPath: name => path.join(jobs, name),
    });
    const server = app.listen(0, '127.0.0.1');
    await new Promise(resolve => server.on('listening', resolve));
    t.after(() => new Promise(resolve => server.close(resolve)));
    const clone = (project, body = {}) => fetch(`http://127.0.0.1:${server.address().port}/api/jobs/${encodeURIComponent(project)}/clone`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });

    const response = await clone(sourceProject);
    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), { success: true, name: targetProject });
    const restarted = new AnnotationService({ root });
    const anotherSubset = path.join(root, 'another-subset');
    assert.deepEqual(restarted.settings(anotherSubset, targetProject), service.settings(directory, sourceProject));
    assert.equal(restarted.publicSettings(undefined, targetProject).directory, directory);
    restarted.saveSettings({ model: 'vision-copy', clear_key: true }, anotherSubset, targetProject);
    assert.equal(restarted.settings(directory, targetProject).model, 'vision-copy');
    assert.equal(restarted.settings(directory, sourceProject).model, 'vision-a');
    assert.equal(restarted.settings(directory, sourceProject).api_key, 'test-key');
    assert.equal((await clone(sourceProject, { newName: targetProject })).status, 409);
    assert.equal(restarted.settings(directory, targetProject).model, 'vision-copy');

    await fs.mkdir(path.join(jobs, 'Unconfigured'));
    service.saveSettings({ model: 'stale-model' }, directory, 'Unconfigured_copy');
    assert.equal((await clone('Unconfigured')).status, 200);
    await assert.rejects(fs.access(service.settingsFile(undefined, 'Unconfigured_copy')), { code: 'ENOENT' });

    const sourceFile = service.settingsFile(undefined, sourceProject);
    const savedSettings = await fs.readFile(sourceFile);
    await fs.writeFile(sourceFile, '{broken');
    assert.equal((await clone(sourceProject, { newName: 'Retry' })).status, 500);
    await assert.rejects(fs.access(path.join(jobs, 'Retry')), { code: 'ENOENT' });
    await fs.writeFile(sourceFile, savedSettings);
    assert.equal((await clone(sourceProject, { newName: 'Retry' })).status, 200);
});

test('independent autosaves merge tagger and captioner fields instead of overwriting each other', async t => {
    const { service, directory } = await fixture(t);
    const initial = service.publicSettings(directory, 'Project A');
    const captionerEdit = { ...initial, endpoint: 'http://local/v1', model: 'vision', api_key: 'project-key' };
    delete captionerEdit.tagging;
    service.saveSettings({ tagging: { ...initial.tagging, general_threshold: .62, max_tags: 125 } }, directory, 'Project A');
    service.saveSettings(captionerEdit, directory, 'Project A');
    assert.equal(service.settings(directory, 'Project A').tagging.general_threshold, .62);
    assert.equal(service.settings(directory, 'Project A').tagging.max_tags, 125);
    service.saveSettings({ tagging: { ...initial.tagging, recursive: true } }, directory, 'Project A');
    assert.equal(service.settings(directory, 'Project A').api_key, 'project-key');
    assert.equal(service.settings(directory, 'Project A').model, 'vision');
    assert.throws(() => service.saveSettings({ tagging: { general_threshold: 2 } }, directory, 'Project A'), /阈值/);
    assert.equal(service.settings(directory, 'Project A').tagging.recursive, true);
});

test('project captioner settings are used by the job while later config saves leave its snapshot unchanged', async t => {
    const { service, directory } = await fixture(t);
    service.saveSettings({ endpoint: 'http://project/v1', model: 'original-model', api_key: 'project-key' }, directory, 'Project A');
    let release, observed;
    service.caption = async (_file, _tags, settings) => { observed = settings.model; await new Promise(resolve => { release = resolve; }); return 'Saved description.'; };
    const snapshot = await service.start({ directory, project: 'Project A', nl: true });
    const deadline = Date.now() + 5000;
    while (!release) { assert.ok(Date.now() < deadline); await new Promise(resolve => setTimeout(resolve, 5)); }
    service.saveSettings({ model: 'new-model' }, directory, 'Project A');
    release(); await finish(service, snapshot.id);
    assert.equal(observed, 'original-model'); assert.equal(service.settings(directory, 'Project A').model, 'new-model');
});

test('custom prompt placeholders block start when missing, ignore JSON literals, and inject into system and user prompts', async t => {
    const { extractPlaceholders, renderPrompt } = require('../shared/annotation-placeholders');
    assert.deepEqual(
        extractPlaceholders(
            'Always name {角色名}. Return {"description": "a", "tags": "b"} for {角色名}.',
            'Caption {角色名} in {style} with {tags} from {filename}.',
        ),
        [
            { name: '角色名', systemCount: 2, userCount: 1, totalCount: 3 },
            { name: 'style', systemCount: 0, userCount: 1, totalCount: 1 },
        ],
    );
    assert.equal(
        renderPrompt('Use {角色名} and {tags} ({filename})', { '角色名': 'rem' }, { tags: '1girl', filename: 'a.png' }),
        'Use rem and 1girl (a.png)',
    );

    let sentBody;
    const { service, directory } = await fixture(t, {
        fetchImpl: async (_url, options) => {
            sentBody = JSON.parse(options.body);
            return Response.json({ choices: [{ message: { content: 'rem stands in snow.' } }] });
        },
    });
    const settings = service.publicSettings();
    const customPreset = {
        id: 'krea2_char',
        name: 'Krea2 角色 Lora VLM 自然语言',
        system: 'Subject is {角色名}. Refer to {角色名} consistently.',
        user: 'Describe {角色名} clearly.',
        user_with_tags: 'Describe {角色名} clearly with {tags} ({filename}).',
        output_format: 'nl_caption',
    };
    configure(service, {
        prompts: [...settings.prompts, customPreset],
        prompt_id: 'krea2_char',
        include_tags: true,
        prompt_variables: {},
    });

    await assert.rejects(service.start({ directory, booru: false, nl: true }), /请先填写提示词占位符：\{角色名\}/);

    service.saveSettings({ prompt_variables: { '角色名': 'rem_character' } });
    const snapshot = await service.start({ directory, booru: false, nl: true });
    const job = await finish(service, snapshot.id);
    assert.equal(job.status, 'completed');
    assert.equal(sentBody.messages[0].content, 'Subject is rem_character. Refer to rem_character consistently.');
    assert.equal(sentBody.messages[1].content[0].text, 'Describe rem_character clearly with  (one.png).');
    assert.equal(service.settings().prompts.find(p => p.id === 'krea2_char').user, 'Describe {角色名} clearly.');
});
