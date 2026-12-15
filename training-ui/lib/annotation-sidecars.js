const fs = require('node:fs');
const fsp = fs.promises;
const path = require('node:path');
const crypto = require('node:crypto');

const line = value => String(value || '').replace(/\s+/g, ' ').trim();
const tagLine = value => line(value).replace(/[,\s]+$/, '');
function renderCaption(tags, nl) { return `${tagLine(tags)}\n${line(nl)}`; }

function parseCaption(raw) {
    const text = String(raw).replace(/^\uFEFF/, '').replace(/\r\n|\r/g, '\n');
    const newline = text.indexOf('\n');
    if (newline >= 0) return { tags: tagLine(text.slice(0, newline)), nl: line(text.slice(newline + 1)) };
    // Legacy single-line files: mirror the training caption splitter's conservative
    // prose detection, including mixed "tags, A detailed sentence..." captions.
    const terminal = /[!?。！？]|(?<![A-Za-z0-9])\.|\.(?![A-Za-z0-9])/g;
    const words = value => value.match(/[A-Za-z]+(?:['’-][A-Za-z]+)*/g)?.length || 0;
    if (!terminal.test(text)) {
        const candidates = !text.includes(',') ? [text] : Array.from(text.matchAll(/(?:^|, +)([A-Z][A-Za-z]*)\b/g), match => text.slice(match.index + match[0].length - match[1].length).split(',', 1)[0]);
        return candidates.some(clause => words(clause) >= 6) ? { tags: '', nl: line(text) } : { tags: tagLine(text), nl: '' };
    }
    for (const candidate of text.matchAll(/(?:^|, +)([A-Z][A-Za-z]*)\b/g)) {
        const start = candidate.index + candidate[0].length - candidate[1].length;
        terminal.lastIndex = start;
        const ending = terminal.exec(text);
        if (!ending || words(text.slice(start, ending.index).split(',', 1)[0]) < 6) continue;
        return { tags: tagLine(text.slice(0, candidate.index)), nl: line(text.slice(start)) };
    }
    return { tags: '', nl: line(text) };
}

async function captionPath(root, image) {
    const resolved = path.resolve(image), relative = path.relative(root, resolved);
    if (relative === '..' || relative.startsWith('..' + path.sep) || path.isAbsolute(relative) || await fsp.realpath(resolved) !== resolved || !(await fsp.lstat(resolved)).isFile()) throw Error('原图路径已改变，请重新打标');
    const target = resolved.slice(0, -path.extname(resolved).length) + '.txt';
    try {
        const stat = await fsp.lstat(target);
        if (!stat.isFile() || stat.isSymbolicLink()) throw Error('TXT 目标不是普通文件');
    } catch (error) { if (error.code !== 'ENOENT') throw error; }
    return target;
}

async function readCaption(root, image) {
    const target = await captionPath(root, image);
    let handle;
    try {
        handle = await fsp.open(target, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0));
        const stat = await handle.stat();
        if (!stat.isFile() || stat.size > 1024 * 1024) throw Error('TXT 不是普通文件或超过 1 MiB');
        const bytes = await handle.readFile();
        return parseCaption(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
    } catch (error) {
        if (error.code === 'ENOENT') return { tags: '', nl: '' };
        throw error;
    } finally { await handle?.close(); }
}

async function writeCaption(root, image, tags, nl, signal) {
    if (signal?.aborted) throw Error('打标已取消');
    const target = await captionPath(root, image);
    const temporary = `${target}.${crypto.randomUUID()}.tmp`;
    try {
        await fsp.writeFile(temporary, renderCaption(tags, nl), { encoding: 'utf8', flag: 'wx' });
        if (signal?.aborted) throw Error('打标已取消');
        // Recheck immediately before publication; never write through a symlink.
        await captionPath(root, image);
        if (signal?.aborted) throw Error('打标已取消');
        await fsp.rename(temporary, target);
        return target;
    } finally { await fsp.unlink(temporary).catch(() => {}); }
}

module.exports = { renderCaption, parseCaption, readCaption, writeCaption };
