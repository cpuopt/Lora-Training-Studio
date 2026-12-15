const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { pythonAt } = require('./environment-manager');
const { killProcess } = require('./process-killer');

function bridge(service, kind, request, timeout, signal) {
    const python = [service.env, ...['cpu', 'cuda', 'directml'].map(p => service.environment(p)),
        service.nativePath(service.getConfig().main_venv_path || path.join(service.root, 'venv'))]
        .map(pythonAt).find(file => fs.existsSync(file)) || (process.platform === 'win32' ? 'python' : 'python3');
    return new Promise((resolve, reject) => {
        signal?.throwIfAborted();
        const child = service.spawnProcess(python, ['-B', path.join(service.root, 'scripts', 'caption_bridge.py')],
            { windowsHide: true, detached: process.platform !== 'win32', stdio: ['pipe', 'pipe', 'ignore'] });
        let stdout = '', failure;
        function stop(message) {
            if (failure) return;
            failure = Error(message);
            void killProcess(child.pid, 0);
        }
        const abort = () => stop('打标已取消');
        const timer = setTimeout(() => stop(kind + ' 响应超时'), timeout * 1000 + 3000);
        signal?.addEventListener('abort', abort, { once: true });
        child.on('error', () => stop('无法启动 Python，请安装 Python 3.11+ 或打标环境'));
        child.stdin.on('error', () => stop('CLI 进程提前退出'));
        child.stdout.setEncoding('utf8').on('data', chunk => {
            if (!failure) stdout += chunk;
            if (stdout.length > 4 * 1024 * 1024) stop('CLI 响应过大');
        });
        child.on('close', code => {
            clearTimeout(timer);
            signal?.removeEventListener('abort', abort);
            if (failure) return reject(failure);
            try {
                const data = JSON.parse(stdout);
                if (data.error) return reject(Error(data.error));
                if (!code) return resolve(data);
            } catch { /* Do not expose raw CLI diagnostics or image data. */ }
            reject(Error(kind + ' 启动失败，请检查 Python 3.11+、CLI 版本和登录状态'));
        });
        child.stdin.end(JSON.stringify({ kind, action: request ? 'generate' : 'models', request, timeout }));
    });
}

class CaptionProviders {
    constructor(service, write) {
        this.service = service;
        this.file = path.join(service.base, 'providers.json');
        this.write = rows => write(this.file, rows);
    }
    read() {
        if (fs.existsSync(this.file)) return JSON.parse(fs.readFileSync(this.file, 'utf8'));
        return ['agy', 'codex'].map(kind => ({ id: kind, kind, name: kind === 'agy' ? 'Antigravity (agy)' : 'Codex',
            enabled: true, models: [], efforts: {} }));
    }
    list() {
        return this.read().map(({ api_key, ...row }) => ({ ...row, has_key: !!api_key }));
    }
    save(input) {
        const rows = this.read();
        const old = rows.find(p => p.id === input.id);
        if (input.id && !old) throw Error('提供商已删除，请刷新');
        const name = String(input.name || '').trim();
        if (!name || name.length > 80 || rows.some(p => p !== old && p.name === name)) throw Error('请输入唯一的提供商名称（最多 80 字）');
        const row = old || { id: randomUUID(), kind: 'openai', models: [], efforts: {} };
        if (!old) rows.push(row);
        if (rows.length > 50) throw Error('提供商数量超过上限');
        row.name = name;
        row.enabled = input.enabled !== false;
        if (row.kind === 'openai') {
            const endpoint = String(input.endpoint || '').trim().replace(/\/+$/, '').replace(/\/chat\/completions$/, '');
            const url = new URL(endpoint);
            if (!/^https?:$/.test(url.protocol) || url.username || url.password || url.search || url.hash) throw Error('请输入有效的 HTTP(S) API 基址');
            const key = input.api_key ?? '';
            if (typeof key !== 'string' || key.length > 4096 || /[\r\n]/.test(key)) throw Error('API Key 无效');
            if (endpoint !== row.endpoint || key || input.clear_key) row.models = [];
            row.api_key = input.clear_key ? '' : key || (endpoint === row.endpoint ? row.api_key : '');
            row.endpoint = endpoint;
        }
        this.write(rows);
        return { id: row.id, providers: this.list() };
    }
    remove(id) {
        const rows = this.read();
        if (!rows.some(p => p.id === id && p.kind === 'openai')) throw Error('内置 CLI 只能停用');
        this.write(rows.filter(p => p.id !== id));
        return this.list();
    }
    get(id) {
        const row = this.read().find(p => p.id === id);
        if (!row?.enabled) throw Error('所选全局提供商已停用或删除，请重新选择');
        return row;
    }
    async refresh(id) {
        const row = this.get(id);
        const result = row.kind === 'openai'
            ? await this.service.httpModels(row)
            : await bridge(this.service, row.kind, null, 100);
        const rows = this.read(), current = rows.find(p => p.id === id);
        if (!current?.enabled || row.endpoint !== current.endpoint || row.api_key !== current.api_key) throw Error('连接已变更，请重新获取模型');
        current.models = result.models;
        current.efforts = result.efforts || {};
        this.write(rows);
        return this.list();
    }
    resolve(settings) {
        if (!settings.provider_id) return settings;
        const row = this.get(settings.provider_id);
        if (!row.models.includes(settings.provider_model)) throw Error('请获取并选择有效的全局提供商模型');
        if (settings.effort && !row.efforts[settings.provider_model]?.includes(settings.effort)) throw Error('当前模型不支持所选推理强度');
        return { ...settings, model: settings.provider_model, kind: row.kind, endpoint: row.endpoint || '', api_key: row.api_key || '' };
    }
}

module.exports = { CaptionProviders, bridge };
