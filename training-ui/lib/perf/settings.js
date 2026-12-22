'use strict';

// Keep the original Krea TOML layout. Other trainers never see these UI options.
function monitoring(config, architecture) {
  const krea = architecture === 'krea2';
  const options = (krea ? config.krea2_arguments : config.performance_arguments) ?? {};
  if (typeof options !== 'object' || Array.isArray(options) ||
      (!krea && Object.keys(options).some(key => !['perf_mode','perf_start_step'].includes(key)))) {
    throw Error('Invalid performance_arguments');
  }
  const mode = options.perf_mode ?? 'off';
  const start = options.perf_start_step ?? 0;
  if (!['off','light','detail'].includes(mode)) throw Error('Invalid performance monitoring mode');
  if (!Number.isSafeInteger(start) || start < 0 || start > 1e9) throw Error('Invalid perf_start_step');
  const t = config.training_arguments || {};
  return { architecture, mode, start, swap: t.blocks_to_swap, pinned: !!t.use_pinned_memory_for_block_swap,
    ...(krea && { backward: t.convrot_int8_bwd, preview: options.preview_base }) };
}
module.exports = { monitoring };
