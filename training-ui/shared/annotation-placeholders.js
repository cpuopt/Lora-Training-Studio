(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.AnnotationPlaceholders = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  const BUILTIN_PLACEHOLDERS = ['tags', 'filename'];
  const BUILTIN_SET = new Set(BUILTIN_PLACEHOLDERS);
  // Match single-line {placeholder} tokens while ignoring JSON/object literals containing quotes, colons, commas, or semicolons.
  const TOKEN_RE = /\{([^{}\r\n"':,;]+)\}/g;
  const MAX_NAME_LENGTH = 64;

  function parseName(raw) {
    const name = String(raw || '').trim();
    if (!name || name.length > MAX_NAME_LENGTH) return null;
    if (BUILTIN_SET.has(name)) return null;
    return name;
  }

  function extractPlaceholders(systemPrompt = '', userPrompt = '') {
    const map = new Map();
    const scan = (text, field) => {
      if (typeof text !== 'string' || !text) return;
      TOKEN_RE.lastIndex = 0;
      let match;
      while ((match = TOKEN_RE.exec(text)) !== null) {
        const name = parseName(match[1]);
        if (!name) continue;
        let entry = map.get(name);
        if (!entry) {
          entry = { name, systemCount: 0, userCount: 0, totalCount: 0 };
          map.set(name, entry);
        }
        if (field === 'system') entry.systemCount++;
        else entry.userCount++;
        entry.totalCount++;
      }
    };
    scan(systemPrompt, 'system');
    scan(userPrompt, 'user');
    return [...map.values()];
  }

  function missingPlaceholders(systemPrompt = '', userPrompt = '', values = {}) {
    const entries = extractPlaceholders(systemPrompt, userPrompt);
    const map = values && typeof values === 'object' ? values : {};
    return entries.filter(item => !String(map[item.name] ?? '').trim()).map(item => item.name);
  }

  function renderPrompt(template = '', values = {}, builtins = {}) {
    if (typeof template !== 'string' || !template) return '';
    const map = values && typeof values === 'object' ? values : {};
    const builtinMap = builtins && typeof builtins === 'object' ? builtins : {};
    return template.replace(TOKEN_RE, (full, raw) => {
      const trimmed = String(raw || '').trim();
      if (!trimmed || trimmed.length > MAX_NAME_LENGTH) return full;
      if (BUILTIN_SET.has(trimmed)) {
        if (raw === trimmed && Object.prototype.hasOwnProperty.call(builtinMap, trimmed)) {
          return String(builtinMap[trimmed] ?? '');
        }
        return full;
      }
      if (Object.prototype.hasOwnProperty.call(map, trimmed)) {
        const replacement = String(map[trimmed] ?? '').trim();
        if (replacement) return replacement;
      }
      return full;
    });
  }

  return { BUILTIN_PLACEHOLDERS, extractPlaceholders, missingPlaceholders, renderPrompt };
});
