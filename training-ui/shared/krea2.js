(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.Krea2 = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  const MODULE = 'musubi_tuner.networks.lora_krea2';
  const LOKR_MODULE = 'musubi_tuner.networks.lokr';
  const TRAIN_KEYS = ['output_name', 'max_train_epochs', 'max_train_steps', 'save_every_n_epochs', 'save_every_n_steps',
    'sample_every_n_epochs', 'sample_every_n_steps', 'sample_offload_dit', 'learning_rate', 'optimizer_type', 'optimizer_args',
    'lr_scheduler', 'lr_scheduler_num_cycles', 'lr_scheduler_min_lr_ratio', 'lr_warmup_steps', 'mixed_precision',
    'save_precision', 'max_data_loader_n_workers', 'persistent_data_loader_workers', 'gradient_accumulation_steps',
    'max_grad_norm', 'gradient_checkpointing', 'gradient_checkpointing_cpu_offload', 'blocks_to_swap',
    'block_swap_h2d_only', 'block_swap_ring_size', 'use_pinned_memory_for_block_swap',
    'seed', 'log_with', 'compile', 'compile_backend', 'compile_mode', 'compile_dynamic', 'compile_fullgraph',
    'compile_cache_size_limit', 'cuda_allow_tf32', 'cuda_cudnn_benchmark',
    'sdpa', 'flash_attn', 'xformers', 'split_attn', 'fp8_base', 'fp8_scaled', 'convrot_int8', 'convrot_int8_bwd', 'convrot_lora_fusion'];
  const NETWORK_KEYS = ['network_module', 'network_dim', 'network_alpha', 'network_dropout', 'network_args',
    'layer_preset', 'layer_selection', 'layer_overrides',
    'network_weights', 'resume', 'auto_resume_last_state', 'resume_mode', 'resume_branch'];
  const MODEL_KEYS = ['timestep_sampling', 'discrete_flow_shift', 'weighting_scheme', 'vae_batch_size', 'text_encoder_batch_size',
    'preview_base', 'turbo_preview_steps', 'perf_mode', 'perf_start_step',
    'vram_guard_mode', 'vram_guard_max_percent', 'vram_guard_reserve_mb', 'vram_guard_auto_block_swap', 'cuda_alloc_max_split_size_mb'];
  const ARG_KEYS = ['rank_dropout', 'module_dropout', 'loraplus_lr_ratio', 'include_patterns', 'exclude_patterns', 'verbose'];
  const LOKR_ARG_KEYS = ['rank_dropout', 'module_dropout', 'factor', 'full_matrix', 'include_patterns', 'exclude_patterns', 'verbose'];
  const OPTIMIZERS = ['AdamW', 'AdamW8bit', 'Adafactor'];
  const SCHEDULERS = ['constant', 'linear', 'cosine', 'cosine_with_restarts', 'cosine_with_min_lr', 'polynomial'];
  const TIMESTEPS = ['krea2_shift', 'shift', 'sigmoid', 'uniform', 'sigma'];
  const COMPILE_BACKENDS = ['inductor', 'eager', 'aot_eager'];
  const COMPILE_MODES = ['default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'];
  const COMPILE_DYNAMIC = ['auto', 'true', 'false'];
  const CONVROT_BWD_MODES = ['bf16', 'int8'];
  const VRAM_GUARD_MODES = ['auto', 'custom', 'off'];
  const pick = (object, keys) => Object.fromEntries(keys.filter(k => object[k] !== undefined).map(k => [k, object[k]]));
  function architecture(config) {
    return config.architecture || (config.network_arguments?.network_module === MODULE || config.krea2_arguments ? 'krea2' :
      config.network_arguments?.network_module === 'networks.lora_lumina' || config.lumina_arguments ? 'lumina' : 'anima');
  }
  function defaults() {
    return { architecture: 'krea2', gpu_ids: '', training_arguments: {
      output_name: 'my_krea2_lora', max_train_epochs: 15, save_every_n_epochs: 1,
      learning_rate: 1e-4, optimizer_type: 'AdamW8bit', optimizer_args: ['weight_decay=0.01'],
      lr_scheduler: 'constant', lr_warmup_steps: 0, mixed_precision: 'bf16', save_precision: 'bf16',
      gradient_checkpointing: true, gradient_accumulation_steps: 1, max_grad_norm: 1,
      max_data_loader_n_workers: 2, persistent_data_loader_workers: true, seed: 42,
      log_with: 'tensorboard', sdpa: true, fp8_base: true, fp8_scaled: true, convrot_int8: false, convrot_int8_bwd: 'bf16', convrot_lora_fusion: false,
      blocks_to_swap: 26, block_swap_h2d_only: true, block_swap_ring_size: 2, use_pinned_memory_for_block_swap: false,
      compile: false, compile_backend: 'inductor', compile_mode: 'default', compile_dynamic: 'auto',
      compile_fullgraph: false, compile_cache_size_limit: 32, cuda_allow_tf32: false, cuda_cudnn_benchmark: false,
    }, network_arguments: { network_module: MODULE, network_dim: 32, network_alpha: 32 },
    krea2_arguments: { timestep_sampling: 'krea2_shift', weighting_scheme: 'none', discrete_flow_shift: 2.5,
      vae_batch_size: 1, text_encoder_batch_size: 1 } };
  }
  function datasetDefaults() {
    return { general: { enable_bucket: true, bucket_no_upscale: true }, datasets: [{
      resolution: [1024, 1024], batch_size: 1, caption_extension: '.txt',
      subsets: [{ image_dir: '', num_repeats: 1 }],
    }] };
  }
  function assertKeys(object, keys, name) {
    if (!object || typeof object !== 'object' || Array.isArray(object)) throw Error(`${name}: expected an object`);
    for (const k of Object.keys(object)) if (!keys.includes(k)) throw Error(`Krea 2 does not support ${name}.${k}`);
  }
  function number(value, label, min, max = Infinity, integer = false) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
      throw Error(`${label}: expected ${integer ? 'integer' : 'number'} in ${min}..${max}`);
    }
  }
  function layerInventory() {
    const rows = [];
    for (const [prefix, count] of [['blocks', 28], ['txtfusion.layerwise_blocks', 2], ['txtfusion.refiner_blocks', 2]]) {
      for (let i = 0; i < count; i++) {
        const block = prefix + '.' + i;
        for (const type of ['attn.wq', 'attn.wk', 'attn.wv', 'attn.gate', 'attn.wo', 'mlp.gate', 'mlp.up', 'mlp.down'])
          rows.push({ name: block + '.' + type, type, block });
      }
    }
    for (const name of ['first', 'last.linear', 'tmlp.0', 'tmlp.2', 'tproj.1', 'txtfusion.projector', 'txtmlp.1', 'txtmlp.3'])
      rows.push({ name, type: name, block: 'projections' });
    return rows;
  }
  function layerPreset(key) {
    if (!['full', 'blocks', 'attn-only', 'attn-mlp'].includes(key)) throw Error('Unknown Krea 2 layer preset');
    return layerInventory().filter(({ block, type }) => key === 'full' ||
      (key === 'blocks' && block.startsWith('blocks.')) ||
      (key === 'attn-only' && type.startsWith('attn.')) ||
      (key === 'attn-mlp' && block !== 'projections')).map(row => row.name);
  }
  function layerPlan(n) {
    const { layer_preset: preset = 'full', layer_selection: selection, layer_overrides: overrides = {} } = n;
    if (preset !== 'custom' && selection !== undefined) throw Error('layer_selection requires custom preset');
    const names = preset === 'custom' ? selection : layerPreset(preset);
    if (!Array.isArray(names) || !names.length) throw Error('请至少选择一个 Krea 2 LoRA 层');
    const selected = new Set(names);
    const all = layerPreset('full');
    if (selected.size !== names.length || names.some(name => !all.includes(name))) throw Error('Unknown or duplicate Krea 2 layer');
    assertKeys(overrides, names, 'layer_overrides');
    if (preset === 'full' && !Object.keys(overrides).length) return null;
    if (n.network_module !== MODULE) throw Error('逐层设置仅适用于 Krea 2 LoRA');
    if ((n.network_args || []).some(arg => /^\s*(include|exclude)_patterns\s*=/.test(arg)))
      throw Error('选层不能与 include_patterns / exclude_patterns 同时使用');
    const plan = {};
    for (const name of all) {
      if (!selected.has(name)) continue;
      const opts = overrides[name] === undefined ? {} : overrides[name];
      assertKeys(opts, ['rank', 'alpha'], name);
      if (opts.rank !== undefined) number(opts.rank, name + ' rank', 1, 4096, true);
      if (opts.alpha !== undefined) number(opts.alpha, name + ' alpha', Number.EPSILON);
      plan[name] = [opts.rank ?? n.network_dim, opts.alpha ?? opts.rank ?? n.network_alpha];
    }
    return plan;
  }
  function validate(config) {
    assertKeys(config, ['architecture', 'gpu_ids', 'training_arguments', 'network_arguments', 'krea2_arguments'], 'config');
    if (architecture(config) !== 'krea2') throw Error('Expected Krea 2 architecture');
    const t = config.training_arguments || {}, n = config.network_arguments || {}, k = config.krea2_arguments || {};
    if (!['off','light','detail'].includes(k.perf_mode ?? 'off')) throw Error('Invalid performance monitoring mode');
    number(k.perf_start_step ?? 0, 'perf_start_step', 0, 1e9, true);
    if (!VRAM_GUARD_MODES.includes(k.vram_guard_mode ?? 'auto')) throw Error('Invalid VRAM guard mode');
    if (k.vram_guard_max_percent !== undefined) number(k.vram_guard_max_percent, 'vram_guard_max_percent', 25, 98, true);
    if (k.vram_guard_reserve_mb !== undefined) number(k.vram_guard_reserve_mb, 'vram_guard_reserve_mb', 0, 8192, true);
    if (k.vram_guard_auto_block_swap !== undefined && typeof k.vram_guard_auto_block_swap !== 'boolean') {
      throw Error('vram_guard_auto_block_swap: expected boolean');
    }
    if (k.cuda_alloc_max_split_size_mb !== undefined && k.cuda_alloc_max_split_size_mb !== 0) {
      number(k.cuda_alloc_max_split_size_mb, 'cuda_alloc_max_split_size_mb', 32, 4096, true);
    }
    assertKeys(t, TRAIN_KEYS, 'training_arguments'); assertKeys(n, NETWORK_KEYS, 'network_arguments'); assertKeys(k, MODEL_KEYS, 'krea2_arguments');
    if (!['full', 'weights'].includes(n.resume_mode ?? 'full')) throw Error('Invalid Krea 2 resume mode');
    if (n.resume_branch !== undefined && (typeof n.resume_branch !== 'string' || !/^[A-Za-z0-9_]{0,32}$/.test(n.resume_branch)))
      throw Error('续训分支名最多 32 位，只能使用英文字母、数字和下划线。');
    if (!['raw', 'turbo'].includes(k.preview_base ?? 'raw')) throw Error('Invalid Krea 2 preview base');
    if (k.turbo_preview_steps !== undefined) number(k.turbo_preview_steps, 'Turbo preview steps', 1, 1000, true);
    for (const key of ['sample_offload_dit', 'gradient_checkpointing', 'gradient_checkpointing_cpu_offload', 'persistent_data_loader_workers',
      'block_swap_h2d_only', 'use_pinned_memory_for_block_swap', 'compile', 'compile_fullgraph', 'cuda_allow_tf32',
      'cuda_cudnn_benchmark', 'sdpa', 'flash_attn', 'xformers', 'split_attn', 'fp8_base', 'fp8_scaled', 'convrot_int8', 'convrot_lora_fusion']) {
      if (t[key] !== undefined && typeof t[key] !== 'boolean') throw Error(`${key}: expected boolean`);
    }
    if (typeof t.output_name !== 'string' || !t.output_name.trim() || /[\\/]/.test(t.output_name) || /^\.{1,2}$/.test(t.output_name)) throw Error('Invalid output name');
    if (![MODULE, LOKR_MODULE].includes(n.network_module)) throw Error('Krea 2 supports native LoRA or LoKR');
    const lokr = n.network_module === LOKR_MODULE;
    number(n.network_dim, 'rank', 1, 4096, true); number(n.network_alpha, 'alpha', Number.EPSILON);
    if (n.network_dropout !== undefined) number(n.network_dropout, 'network_dropout', 0, 1 - Number.EPSILON);
    if (t.mixed_precision !== 'bf16') throw Error('Krea 2 v1 requires bf16 mixed precision');
    if (!OPTIMIZERS.includes(t.optimizer_type)) throw Error('Unsupported Krea 2 optimizer');
    if (!SCHEDULERS.includes(t.lr_scheduler)) throw Error('Unsupported Krea 2 LR scheduler');
    if (!TIMESTEPS.includes(k.timestep_sampling)) throw Error('Unsupported Krea 2 timestep sampling');
    if (k.weighting_scheme !== 'none') throw Error('Krea 2 v1 uses weighting_scheme=none');
    number(t.learning_rate, 'learning_rate', Number.EPSILON);
    number(t.blocks_to_swap ?? 0, 'blocks_to_swap', 0, 26, true);
    if (t.block_swap_ring_size !== undefined) number(t.block_swap_ring_size, 'block_swap_ring_size', 1, Infinity, true);
    if (t.block_swap_h2d_only && !t.gradient_checkpointing) throw Error('H2D-only block swap requires gradient checkpointing');
    for (const key of ['max_train_epochs','max_train_steps','save_every_n_epochs','save_every_n_steps', 'sample_every_n_epochs','sample_every_n_steps','gradient_accumulation_steps']) {
      if (t[key] !== undefined) number(t[key], key, 1, Infinity, true);
    }
    if (!t.max_train_epochs && !t.max_train_steps) throw Error('Training duration is required');
    number(t.max_data_loader_n_workers ?? 0, 'workers', 0, Infinity, true);
    if (t.persistent_data_loader_workers && !t.max_data_loader_n_workers) throw Error('Persistent workers require workers > 0');
    if (Boolean(t.fp8_base) !== Boolean(t.fp8_scaled)) throw Error('Krea 2 FP8 requires fp8_base and fp8_scaled together');
    if (t.convrot_int8 && (t.fp8_base || t.fp8_scaled)) throw Error('ConvRot INT8 cannot be combined with FP8');
    if (t.convrot_int8_bwd !== undefined && !CONVROT_BWD_MODES.includes(t.convrot_int8_bwd)) throw Error('Unsupported ConvRot INT8 backward mode');
    if (t.convrot_int8_bwd === 'int8' && !t.convrot_int8) throw Error('ConvRot INT8 backward mode int8 requires convrot_int8');
    if (t.convrot_lora_fusion && (!t.convrot_int8 || n.network_module !== MODULE))
      throw Error('ConvRot LoRA 融合仅支持开启 ConvRot INT8 的 Krea 2 普通 LoRA 训练。');
    if (t.gradient_checkpointing_cpu_offload && !t.gradient_checkpointing) throw Error('CPU activation offload requires gradient checkpointing');
    if ([t.sdpa, t.flash_attn, t.xformers].filter(Boolean).length !== 1) throw Error('Choose exactly one attention backend');
    for (const [key, values] of [['compile_backend', COMPILE_BACKENDS], ['compile_mode', COMPILE_MODES], ['compile_dynamic', COMPILE_DYNAMIC]]) {
      if (t[key] !== undefined && !values.includes(t[key])) throw Error(`Unsupported Krea 2 ${key}`);
    }
    if (t.compile_cache_size_limit !== undefined) number(t.compile_cache_size_limit, 'compile_cache_size_limit', 1, Infinity, true);
    if (t.compile && (t.compile_backend ?? 'inductor') !== 'inductor' && (t.compile_mode ?? 'default') !== 'default') {
      throw Error('Non-Inductor compile backend requires default compile_mode');
    }
    const ids = String(config.gpu_ids || '').trim();
    if (ids && !/^\d+$/.test(ids)) throw Error('Krea 2 v1 supports exactly one GPU');
    if (n.network_args !== undefined && !Array.isArray(n.network_args)) throw Error('network_args must be an array');
    const seenArgs = new Set();
    for (const token of n.network_args || []) {
      if (typeof token !== 'string') throw Error('network_args must contain strings');
      const eq = token.indexOf('='), key = token.slice(0, eq).trim(), value = token.slice(eq + 1).trim();
      if (eq < 1 || !(lokr ? LOKR_ARG_KEYS : ARG_KEYS).includes(key)) throw Error(`Unsupported Krea 2 network argument: ${token}`);
      if (seenArgs.has(key)) throw Error(`Duplicate network argument: ${key}`); seenArgs.add(key);
      if (key.endsWith('patterns') && (!value.startsWith('[') || !value.endsWith(']'))) throw Error(`${key} must be a Python/JSON list`);
      if (key.endsWith('dropout')) number(Number(value), key, 0, 1 - Number.EPSILON);
      if (key === 'loraplus_lr_ratio') number(Number(value), key, Number.EPSILON);
      if (key === 'factor' && (!/^-?\d+$/.test(value) || (Number(value) !== -1 && Number(value) < 1) || !Number.isSafeInteger(Number(value)))) throw Error('factor: expected -1 or a positive integer');
      if (['full_matrix', 'verbose'].includes(key) && !['true','false'].includes(value.toLowerCase())) throw Error(`${key}: expected true or false`);
    }
    layerPlan(n);
    for (const key of ['vae_batch_size', 'text_encoder_batch_size']) number(k[key] ?? 1, key, 1, Infinity, true);
    if (k.discrete_flow_shift !== undefined) number(k.discrete_flow_shift, 'discrete_flow_shift', Number.EPSILON);
    if (t.save_precision && !['float','fp32','fp16','bf16'].includes(t.save_precision)) throw Error('Unsupported save precision');
    if (t.log_with && t.log_with !== 'tensorboard') throw Error('Krea 2 UI uses TensorBoard logging');
    if (t.optimizer_args !== undefined && (!Array.isArray(t.optimizer_args) || t.optimizer_args.some(x => typeof x !== 'string' || !x.includes('=')))) throw Error('Invalid optimizer arguments');
    if (t.optimizer_type !== 'Adafactor' && (t.optimizer_args || []).some(x =>
      ['relative_step', 'scale_parameter', 'warmup_init', 'clip_threshold', 'decay_rate', 'beta1'].includes(x.split('=')[0].trim()))) {
      throw Error('Adafactor arguments cannot be used with AdamW/AdamW8bit; remove incompatible optimizer arguments');
    }
    if (t.lr_warmup_steps !== undefined) number(t.lr_warmup_steps, 'warmup', 0, Infinity, true);
    if (t.lr_scheduler_num_cycles !== undefined) number(t.lr_scheduler_num_cycles, 'cycles', 1, Infinity, true);
    if (t.lr_scheduler_min_lr_ratio !== undefined) number(t.lr_scheduler_min_lr_ratio, 'min_lr_ratio', 0, 1);
    return config;
  }
  function validateDataset(dataset, requirePaths = false) {
    assertKeys(dataset, ['general', 'datasets'], 'dataset');
    assertKeys(dataset.general || {}, ['enable_bucket', 'bucket_no_upscale'], 'general');
    for (const v of Object.values(dataset.general || {})) if (typeof v !== 'boolean') throw Error('Bucket settings must be booleans');
    if (!Array.isArray(dataset.datasets) || !dataset.datasets.length) throw Error('At least one dataset is required');
    for (const d of dataset.datasets) {
      assertKeys(d, ['resolution', 'batch_size', 'caption_extension', 'subsets'], 'dataset');
      const res = Array.isArray(d.resolution) ? d.resolution : [d.resolution, d.resolution];
      if (res.length !== 2) throw Error('Resolution must have two dimensions');
      res.forEach(v => { number(v, 'resolution', 256, Infinity, true); if (v % 16) throw Error('Krea 2 resolution must be a multiple of 16'); });
      number(d.batch_size, 'batch_size', 1, Infinity, true);
      if (typeof d.caption_extension !== 'string' || !/^\.[a-zA-Z0-9]+$/.test(d.caption_extension)) throw Error('Invalid caption extension');
      if (!Array.isArray(d.subsets) || !d.subsets.length) throw Error('At least one image folder is required');
      for (const s of d.subsets) {
        assertKeys(s, ['image_dir', 'num_repeats'], 'subset');
        if (typeof s.image_dir !== 'string' || (requirePaths && !s.image_dir.trim())) throw Error('Image directory is required');
        number(s.num_repeats, 'num_repeats', 1, Infinity, true);
      }
    }
    return dataset;
  }
  return { MODULE, LOKR_MODULE, TRAIN_KEYS, NETWORK_KEYS, MODEL_KEYS, ARG_KEYS, LOKR_ARG_KEYS, OPTIMIZERS, SCHEDULERS, TIMESTEPS,
    COMPILE_BACKENDS, COMPILE_MODES, COMPILE_DYNAMIC, CONVROT_BWD_MODES, VRAM_GUARD_MODES,
    layerInventory, layerPreset, layerPlan, pick, architecture, defaults, datasetDefaults, validate, validateDataset };
});
