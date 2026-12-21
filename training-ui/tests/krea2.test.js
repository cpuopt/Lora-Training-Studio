const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { EventEmitter } = require('events');
const TOML = require('@iarna/toml');
const K = require('../shared/krea2');
const B = require('../lib/krea2-backend');

function fixture(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'anima-krea2-test-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const images = path.join(root, '图片 with spaces'); fs.mkdirSync(images);
  fs.writeFileSync(path.join(images, 'one.png'), 'image'); fs.writeFileSync(path.join(images, 'one.txt'), 'a fox');
  const models = {};
  for (const k of ['dit','turbo','vae','text_encoder']) { models[k] = path.join(root, `${k}.safetensors`); fs.writeFileSync(models[k], 'model'); }
  const dataset = K.datasetDefaults(); dataset.datasets[0].subsets[0].image_dir = images;
  const rt = { python: process.execPath, cwd: B.VENDOR, models };
  const global = { krea2_venv_path: root, model_paths: {
    krea2_raw_path: models.dit, krea2_turbo_path: models.turbo, krea2_vae_path: models.vae, krea2_text_encoder_path: models.text_encoder } };
  const python = path.join(root, process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  fs.mkdirSync(path.dirname(python)); fs.writeFileSync(python, 'fake runtime');
  fs.writeFileSync(path.join(root, 'sample_prompts.txt'), 'A fox --w 1024 --h 1024 --s 52 --l 3.5 --d 0\n');
  return { root, images, models, dataset, rt, global };
}
test('Krea 2 layer presets select exact main, text fusion and projection layers', () => {
  assert.equal(new Set(K.layerPreset('full')).size, 264);
  assert.equal(K.layerPreset('attn-mlp').length, 256);
  assert.equal(K.layerPreset('attn-only').length, 160);
  assert.equal(K.layerPreset('blocks').length, 224);
  assert.ok(K.layerPreset('blocks').every(name => name.startsWith('blocks.')));
  assert.ok(K.layerPreset('attn-only').includes('txtfusion.refiner_blocks.1.attn.wq'));
  assert.ok(!K.layerPreset('attn-mlp').includes('txtfusion.projector'));
  assert.equal(K.layerPlan(K.defaults().network_arguments), null);
});
test('layer selection survives TOML and emits one exact adapter map for training', t => {
  const f = fixture(t), config = K.defaults(), n = config.network_arguments;
  Object.assign(n, { layer_preset: 'custom', layer_selection: ['first', 'blocks.0.attn.wq', 'last.linear'],
    network_alpha: 12, network_args: ['rank_dropout=0.1'],
    layer_overrides: { first: { rank: 4 }, 'blocks.0.attn.wq': { alpha: 2.5 } } });
  B.prepareTraining(TOML.parse(TOML.stringify(config)), f.dataset, f.root, f.global, x => x, { skipPreflight: true });
  const cfg = TOML.parse(fs.readFileSync(path.join(f.root, '_krea2_config.toml'), 'utf8'));
  assert.equal(cfg.network_args[0], 'rank_dropout=0.1');
  const parts = cfg.network_args[1].split('=');
  assert.equal(parts.length, 2);
  assert.equal(parts[0], 'krea2_layers');
  assert.deepEqual(JSON.parse(parts[1]), { first: [4,4], 'blocks.0.attn.wq': [32,2.5], 'last.linear': [32,12] });
  assert.ok(!Object.keys(cfg).some(k => k.startsWith('layer_')));
  for (const bad of [[], ['unknown'], ['first','first']])
    assert.throws(() => K.layerPlan({ ...n, layer_selection: bad, layer_overrides: {} }));
  for (const bad of [{ first: { rank: 0 } }, { first: { alpha: -1 } }, { 'tmlp.0': { rank: 4 } }])
    assert.throws(() => K.layerPlan({ ...n, layer_overrides: bad }));
  assert.throws(() => K.layerPlan({ ...n, network_args: ['exclude_patterns=[]'] }));
  assert.throws(() => K.layerPlan({ ...n, network_module: K.LOKR_MODULE }));
});
test('new Krea 2 config and dataset round-trip, legacy architecture detection is preserved', () => {
  const config = K.defaults(); K.validate(TOML.parse(TOML.stringify(config)));
  K.validateDataset(TOML.parse(TOML.stringify(K.datasetDefaults())));
  assert.equal(K.architecture({}), 'anima'); assert.equal(K.architecture({ lumina_arguments: {} }), 'lumina');
  assert.equal(K.architecture(config), 'krea2');
});
for (const [label, mutate] of [
  ['DoRA', c => c.network_arguments.network_args = ['use_dora=true']],
  ['Anima LoKr module path', c => c.network_arguments.network_module = 'networks.lokr'],
  ['Anima block ranks', c => c.network_arguments.network_args = ['layer_configs={}']],
  ['dropout 1', c => c.network_arguments.network_args = ['rank_dropout=1']],
  ['duplicate argument', c => c.network_arguments.network_args = ['rank_dropout=0.1','rank_dropout=0.2']],
  ['bad patterns', c => c.network_arguments.network_args = ['include_patterns=all']],
  ['multi GPU', c => c.gpu_ids = '0,1'],
  ['unscaled FP8', c => c.training_arguments.fp8_scaled = false],
  ['unknown field', c => c.training_arguments.resolution_schedule = '512:0.5'],
  ['boolean string', c => c.training_arguments.fp8_base = 'false'],
  ['too many swaps', c => c.training_arguments.blocks_to_swap = 27],
  ['offload without checkpointing', c => { c.training_arguments.gradient_checkpointing = false; c.training_arguments.gradient_checkpointing_cpu_offload = true; }],
  ['unsafe output name', c => c.training_arguments.output_name = '../outside'],
  ['Adafactor arguments on AdamW', c => { c.training_arguments.optimizer_type = 'AdamW'; c.training_arguments.optimizer_args = ['relative_step=False']; }],
  ['Adafactor arguments on AdamW8bit', c => c.training_arguments.optimizer_args = ['scale_parameter=False']],
  ['ConvRot INT8 combined with FP8', c => { c.training_arguments.convrot_int8 = true; }],
  ['LoRA fusion without ConvRot', c => { c.training_arguments.convrot_lora_fusion = true; }],
  ['non-boolean LoRA fusion', c => { c.training_arguments.convrot_lora_fusion = 'false'; }],
  ['ConvRot LoRA fusion with LoKr', c => {
    Object.assign(c.training_arguments, { fp8_base:false, fp8_scaled:false, convrot_int8:true, convrot_lora_fusion:true });
    c.network_arguments.network_module = K.LOKR_MODULE;
  }],
  ['ConvRot INT8 bwd int8 without convrot_int8', c => { c.training_arguments.convrot_int8 = false; c.training_arguments.convrot_int8_bwd = 'int8'; }],
  ['invalid ConvRot INT8 bwd mode', c => { c.training_arguments.fp8_base = false; c.training_arguments.fp8_scaled = false; c.training_arguments.convrot_int8 = true; c.training_arguments.convrot_int8_bwd = 'fp8'; }],
  ['H2D-only without checkpointing', c => { c.training_arguments.gradient_checkpointing = false; c.training_arguments.block_swap_h2d_only = true; }],
  ['zero block swap ring size', c => { c.training_arguments.block_swap_ring_size = 0; }],
  ['non-inductor compile with non-default mode', c => { c.training_arguments.compile = true; c.training_arguments.compile_backend = 'eager'; c.training_arguments.compile_mode = 'max-autotune'; }],
  ['zero compile cache size limit', c => { c.training_arguments.compile_cache_size_limit = 0; }],
  ['invalid VRAM guard mode', c => { c.krea2_arguments.vram_guard_mode = 'strict'; }],
  ['VRAM guard max percent out of range', c => { c.krea2_arguments.vram_guard_max_percent = 99; }],
  ['negative VRAM guard reserve', c => { c.krea2_arguments.vram_guard_reserve_mb = -1; }],
  ['tiny experimental max_split_size_mb', c => { c.krea2_arguments.cuda_alloc_max_split_size_mb = 16; }],
]) test(`Krea 2 rejects ${label}`, () => { const c = K.defaults(); mutate(c); assert.throws(() => K.validate(c)); });

test('Krea 2 optimization options default safely and propagate to training & generation', t => {
  const f = fixture(t);
  const config = K.defaults();
  assert.equal(config.training_arguments.use_pinned_memory_for_block_swap, false);
  assert.equal(config.training_arguments.block_swap_h2d_only, true);
  assert.equal(config.training_arguments.block_swap_ring_size, 2);
  assert.equal(config.training_arguments.convrot_int8, false);
  assert.equal(config.training_arguments.convrot_int8_bwd, 'bf16');
  assert.equal(config.training_arguments.convrot_lora_fusion, false);

  config.training_arguments.fp8_base = false;
  config.training_arguments.fp8_scaled = false;
  config.training_arguments.convrot_int8 = true;
  config.training_arguments.convrot_lora_fusion = true;
  K.validate(config); // BF16 backward allows forward-only fusion
  config.training_arguments.convrot_int8_bwd = 'int8';
  config.training_arguments.block_swap_ring_size = 1;
  config.training_arguments.use_pinned_memory_for_block_swap = true;
  config.training_arguments.compile = true;
  config.training_arguments.compile_backend = 'inductor';
  config.training_arguments.compile_mode = 'max-autotune-no-cudagraphs';
  config.training_arguments.compile_dynamic = 'false';
  config.training_arguments.compile_fullgraph = true;
  config.training_arguments.compile_cache_size_limit = 64;
  config.training_arguments.cuda_allow_tf32 = true;
  config.training_arguments.cuda_cudnn_benchmark = true;

  B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
  const merged = TOML.parse(fs.readFileSync(path.join(f.root, '_krea2_config.toml'), 'utf8'));
  assert.equal(merged.convrot_int8, true);
  assert.equal(merged.convrot_int8_bwd, 'int8');
  assert.equal(merged.convrot_lora_fusion, true);
  assert.equal(merged.block_swap_h2d_only, true);
  assert.equal(merged.block_swap_ring_size, 1);
  assert.equal(merged.use_pinned_memory_for_block_swap, true);
  assert.equal(merged.compile, true);
  assert.equal(merged.compile_backend, 'inductor');
  assert.equal(merged.compile_mode, 'max-autotune-no-cudagraphs');
  assert.equal(merged.compile_dynamic, 'false');
  assert.equal(merged.compile_fullgraph, true);
  assert.equal(merged.compile_cache_size_limit, 64);
  assert.equal(merged.cuda_allow_tf32, true);
  assert.equal(merged.cuda_cudnn_benchmark, true);

  const gen = B.prepareGeneration(config, f.root, f.global, {}, x => x, { skipPreflight: true });
  const args = gen.stages[0].args;
  assert.ok(!args.includes('--convrot_lora_fusion'));
  assert.ok(args.includes('--block_swap_h2d_only'));
  assert.equal(args[args.indexOf('--block_swap_ring_size') + 1], '1');
  assert.ok(args.includes('--use_pinned_memory_for_block_swap'));
  assert.equal(gen.trainingEnv, undefined);
});

test('Krea 2 injects CUDA allocator & VRAM guard env vars only for training stage', async t => {
  const f = fixture(t);
  const config = K.defaults();
  const prepared = B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
  const seen = [];
  const fakeSpawn = (bin, args, opts) => {
    seen.push({ args, env: opts.env });
    const handlers = {};
    queueMicrotask(() => handlers.close?.(0));
    return { pid: 123, stdout: { on() {} }, stderr: { on() {} }, on(ev, fn) { handlers[ev] = fn; }, kill() {} };
  };
  await B.pipeline(prepared, { spawnProcess: fakeSpawn }).start();
  assert.equal(seen.length, 3);
  // cache_latents and cache_text must NOT receive training allocator / VRAM guard vars
  for (const stage of seen.slice(0, 2)) {
    assert.equal(stage.env.PYTORCH_CUDA_ALLOC_CONF, undefined);
    assert.equal(stage.env.K2_VRAM_GUARD_MODE, undefined);
  }
  // training stage gets garbage_collection_threshold:0.8 ONLY (no max_split_size_mb by default)
  assert.equal(seen[2].env.PYTORCH_CUDA_ALLOC_CONF, 'garbage_collection_threshold:0.8');
  assert.equal(seen[2].env.K2_VRAM_GUARD_MODE, 'auto');
  assert.equal(seen[2].env.K2_VRAM_GUARD_MAX_PERCENT, '92');
  assert.equal(seen[2].env.K2_VRAM_GUARD_RESERVE_MB, '512');

  // Experimental max_split_size_mb & custom VRAM guard settings propagate when configured
  config.krea2_arguments.vram_guard_mode = 'custom';
  config.krea2_arguments.vram_guard_max_percent = 90;
  config.krea2_arguments.vram_guard_reserve_mb = 256;
  config.krea2_arguments.cuda_alloc_max_split_size_mb = 128;
  const prepared2 = B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
  assert.equal(prepared2.trainingEnv.PYTORCH_CUDA_ALLOC_CONF, 'garbage_collection_threshold:0.8,max_split_size_mb:128');
  assert.equal(prepared2.trainingEnv.K2_VRAM_GUARD_MODE, 'custom');
  assert.equal(prepared2.trainingEnv.K2_VRAM_GUARD_MAX_PERCENT, '90');
  assert.equal(prepared2.trainingEnv.K2_VRAM_GUARD_RESERVE_MB, '256');
});

test('native dropout and LoRA+ arguments survive config round-trip', () => {
  const c = K.defaults(); c.network_arguments.network_args = ['rank_dropout=0.1','module_dropout=0.1','loraplus_lr_ratio=16', "include_patterns=['.*attn.*']"];
  assert.deepEqual(K.validate(TOML.parse(TOML.stringify(c))).network_arguments.network_args, c.network_arguments.network_args);
});
test('LoKR TOML round-trip accepts factor/full matrix and rejects unsupported or invalid options', () => {
  const config = K.defaults(); config.network_arguments.network_module = K.LOKR_MODULE;
  config.network_arguments.network_args = ['factor=8','full_matrix=true','rank_dropout=0.1','module_dropout=0.2'];
  assert.deepEqual(K.validate(TOML.parse(TOML.stringify(config))), config);
  for (const arg of ['factor=0','factor=-2','factor=2.5','factor=1e2','factor=9007199254740992','full_matrix=yes','loraplus_lr_ratio=16','use_dora=true','mod_dim=4','rank_dropout=1']) {
    const invalid = structuredClone(config); invalid.network_arguments.network_args = [arg];
    assert.throws(() => K.validate(invalid), undefined, arg);
  }
});
function savedState(root, name) {
  const dir = path.join(root, 'output', name);
  fs.mkdirSync(dir, { recursive: true });
  for (const file of ['model.safetensors', 'optimizer.bin', 'scheduler.bin', 'random_states_0.pkl'])
    fs.writeFileSync(path.join(dir, file), 'fixture');
  return dir;
}
test('resume options read cumulative progress and reject incomplete states and invalid headers', async t => {
  const f = fixture(t), config = K.defaults();
  const state = savedState(f.root, 'job-000018-state');
  const partial = savedState(f.root, 'job-resume-test-000012-state');
  fs.truncateSync(path.join(partial, 'scheduler.bin'));
  for (const [dir, epoch] of [[state,18],[partial,12]]) {
    const header = Buffer.from(JSON.stringify({__metadata__:{ss_epoch:String(epoch),ss_steps:String(epoch*50)}}));
    const size = Buffer.alloc(8);
    size.writeBigUInt64LE(BigInt(header.length));
    fs.writeFileSync(dir.slice(0,-6)+'.safetensors',Buffer.concat([size,header]));
  }
  fs.writeFileSync(path.join(f.root,'output','unfinished.safetensors'), 'bad');
  const rows = await B.resumeOptions(f.root);
  assert.deepEqual(rows.map(x=>[x.epoch,x.steps,x.state]), [[18,900,state],[12,600,null]]);
  config.network_arguments.resume = state;
  fs.unlinkSync(path.join(state,'optimizer.bin'));
  assert.throws(()=>B.prepareTraining(config,f.dataset,f.root,f.global), /不完整/);
});
test('named resume isolates outputs and automatic selection for weights and full state', t => {
  const f = fixture(t), config = K.defaults(), n = config.network_arguments;
  const out = path.join(f.root, 'output');
  const launch = () => {
    B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
    return TOML.parse(fs.readFileSync(path.join(f.root, '_krea2_config.toml'), 'utf8'));
  };
  config.training_arguments.output_name = 'kana_k2';
  config.training_arguments.max_train_epochs = 25;
  fs.mkdirSync(out, {recursive:true});
  n.resume_mode = 'weights';
  n.resume = path.join(out, 'kana_k2-000012.safetensors');
  fs.writeFileSync(n.resume, 'original');
  n.resume_branch = '../bad';
  assert.throws(launch, /分支名/);
  n.resume_branch = 'lr5e5';
  const cfg = launch();
  assert.equal(cfg.output_name, 'kana_k2-resume-lr5e5');
  assert.equal(cfg.resume, n.resume);
  assert.equal(cfg.max_train_epochs, 25);
  assert.ok(!('resume_branch' in cfg));
  n.auto_resume_last_state = true;
  assert.throws(launch, /分支/);
  const next = path.join(out, cfg.output_name + '-000013.safetensors');
  fs.writeFileSync(next, 'new');
  fs.writeFileSync(path.join(out,'kana_k2-000018.safetensors'), 'other');
  assert.equal(launch().resume, next);
  n.resume_mode = 'full';
  savedState(f.root, 'kana_k2-000018-state');
  assert.throws(launch, /分支/);
  const state = savedState(f.root, cfg.output_name + '-000013-state');
  assert.equal(launch().resume, state);
  assert.equal(fs.readFileSync(n.resume, 'utf8'), 'original');
});
test('auto resume ignores incomplete and older copied state folders', t => {
  const f = fixture(t), config = K.defaults();
  config.network_arguments.auto_resume_last_state = true;
  fs.mkdirSync(path.join(f.root, 'output', 'broken-state'), { recursive: true });
  const launch = () => B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
  assert.throws(launch, /完整/);
  const latest = savedState(f.root, 'job-000031-state');
  const old = savedState(f.root, 'job-000015-state');
  fs.utimesSync(path.join(old, 'optimizer.bin'), 1000, 1000);
  launch();
  assert.equal(TOML.parse(fs.readFileSync(path.join(f.root, '_krea2_config.toml'), 'utf8')).resume, latest);
});

test('Krea 2 weights resume uses a matching training copy or standalone checkpoint without optimizer files', t => {
  const f = fixture(t), config = K.defaults(), n = config.network_arguments;
  const launch = () => {
    B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
    return TOML.parse(fs.readFileSync(path.join(f.root, '_krea2_config.toml'), 'utf8'));
  };
  n.resume_mode = 'invalid';
  assert.throws(launch, /resume mode/);
  n.resume_mode = 'weights';
  n.auto_resume_last_state = true;
  assert.throws(launch, /仅权重/);
  const prefix = path.join(f.root, 'output', config.training_arguments.output_name + '-000015');
  fs.mkdirSync(prefix + '-state', { recursive: true });
  fs.writeFileSync(prefix + '.safetensors', 'adapter');
  fs.writeFileSync(path.join(f.root, 'output', 'other-000031.safetensors'), 'other');
  assert.equal(launch().resume, prefix + '.safetensors');
  fs.writeFileSync(path.join(prefix + '-state', 'model.safetensors'), 'fp32');
  assert.equal(launch().resume, prefix + '-state');
  n.auto_resume_last_state = false;
  n.resume = prefix + '.safetensors';
  const snapshot = launch();
  assert.equal(snapshot.resume_mode, 'weights');
  assert.equal(snapshot.resume, n.resume);
  assert.equal(snapshot.max_train_epochs, config.training_arguments.max_train_epochs);
  n.network_weights = n.resume;
  assert.throws(launch, /权重初始化/);
  delete n.network_weights;
  n.resume_mode = 'full';
  assert.throws(launch, /完整续训/);
  n.resume = savedState(f.root, 'manual-state');
  assert.equal(launch().resume_mode, 'full');
});

test('LoKR training snapshots select LoKR, infer saved shapes and preserve state/sample paths', t => {
  const f = fixture(t), config = K.defaults(); config.network_arguments.network_module = K.LOKR_MODULE;
  config.network_arguments.network_args = ['factor=4','full_matrix=true'];
  config.training_arguments.sample_every_n_steps = 2;
  const weights = path.join(f.root, 'lokr.safetensors'); fs.writeFileSync(weights, 'weights');
  config.network_arguments.network_weights = weights;
  config.network_arguments.auto_resume_last_state = true;
  savedState(f.root, 'last-state');
  B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
  const merged = TOML.parse(fs.readFileSync(path.join(f.root, '_krea2_config.toml'), 'utf8'));
  assert.equal(merged.network_module, K.LOKR_MODULE); assert.equal(merged.dim_from_weights, true);
  assert.deepEqual(merged.network_args, config.network_arguments.network_args);
  assert.equal(merged.save_state, true); assert.equal(merged.save_state_on_train_end, true);
  assert.ok(merged.resume.endsWith('last-state')); assert.ok(fs.existsSync(merged.sample_prompts));
});
test('Turbo previews retain RAW training, prefer matching presets and keep RAW prompts intact', t => {
  const f = fixture(t), config = K.defaults();
  config.training_arguments.sample_every_n_epochs = 1;
  config.krea2_arguments.preview_base = 'turbo';
  const read = () => {
    B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
    return [TOML.parse(fs.readFileSync(path.join(f.root, '_krea2_config.toml'), 'utf8')),
      JSON.parse(fs.readFileSync(path.join(f.root, '_krea2_sample_prompts.json'), 'utf8'))[0]];
  };
  let [args, prompt] = read();
  assert.equal(args.dit, f.models.dit);
  assert.equal(args.preview_turbo_dit, f.models.turbo);
  assert.equal(args.preview_prequantized, undefined);
  assert.equal(prompt.sample_steps, 8);
  assert.equal(prompt.cfg_scale, 1);
  assert.equal(prompt.negative_prompt, undefined);
  Object.assign(config.training_arguments, { fp8_scaled:false, fp8_base:false, convrot_int8:true, blocks_to_swap:16 });
  const file = path.join(f.root, 'turbo_int8.safetensors');
  fs.writeFileSync(file, 'model');
  f.global.model_paths.krea2_turbo_int8_path = file;
  config.krea2_arguments.turbo_preview_steps = 6;
  ;[args, prompt] = read();
  assert.equal(args.preview_prequantized, 'int8');
  assert.equal(args.preview_turbo_dit, file);
  assert.equal(prompt.sample_steps, 6);
  fs.unlinkSync(file);
  assert.throws(read, /Turbo/);
  config.krea2_arguments.preview_base = 'raw';
  ;[args, prompt] = read();
  assert.equal(args.preview_turbo_dit, undefined);
  assert.equal(prompt.sample_steps, 52);
  assert.equal(prompt.cfg_scale, 3.5);
});

test('training previews park DiT by default and respect the explicit switch', t => {
  const f = fixture(t), config = K.defaults();
  config.training_arguments.sample_every_n_epochs = 1;
  for (const value of [undefined, false, true]) {
    if (value !== undefined) config.training_arguments.sample_offload_dit = value;
    B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
    const merged = TOML.parse(fs.readFileSync(path.join(f.root, '_krea2_config.toml'), 'utf8'));
    assert.equal(merged.sample_offload_dit, value ?? true);
  }
  config.training_arguments.sample_offload_dit = 'false';
  assert.throws(() => K.validate(config), /sample_offload_dit/);
});

test('independent VAE decoding defaults to auto and validates overrides', t => {
  const f = fixture(t);
  const argsFor = krea2_vae_decode => B.prepareGeneration(K.defaults(), f.root, f.global,
    { krea2_vae_decode }, x => x, { skipPreflight: true }).stages[0].args;
  for (const mode of [undefined, 'full', 'tiled']) {
    const args = argsFor(mode);
    assert.equal(args[args.indexOf('--vae_decode') + 1], mode ?? 'auto');
  }
  assert.throws(() => argsFor('bad'), /decode mode/);
});

for (const base of ['raw', 'turbo']) test(`independent ${base} precision chooses matching file or quantizes BF16`, t => {
  const f = fixture(t), config = K.defaults();
  const argsFor = krea2_precision => B.prepareGeneration(config, f.root, f.global,
    { krea2_base: base, krea2_precision }, x => x, { skipPreflight: true }).stages[0].args;
  for (const precision of ['int8', 'fp8']) {
    assert.ok(argsFor(precision).includes(precision === 'int8' ? '--convrot_int8' : '--fp8_scaled'));
    const file = path.join(f.root, base + '_' + precision + '.safetensors');
    fs.writeFileSync(file, 'model');
    f.global.model_paths[`krea2_${base}_${precision}_path`] = file;
    const args = argsFor(precision);
    assert.equal(args[args.indexOf('--dit') + 1], file);
    assert.equal(args[args.indexOf('--prequantized') + 1], precision);
    assert.ok(!args.includes('--convrot_int8') && !args.includes('--fp8_scaled'));
  }
  assert.ok(!argsFor('bf16').some(x => ['--convrot_int8','--fp8_scaled','--prequantized'].includes(x)));
  assert.throws(() => argsFor('int4'), /precision/);
});

for (const base of ['raw', 'turbo']) test(`independent ${base} sampling follows training quantization`, t => {
  const f = fixture(t);
  const config = K.defaults();
  for (const mode of ['int8', 'fp8', 'bf16']) {
    Object.assign(config.training_arguments, {
      fp8_base: mode === 'fp8', fp8_scaled: mode === 'fp8', convrot_int8: mode === 'int8',
    });
    const { stages } = B.prepareGeneration(config, f.root, f.global, { krea2_base: base }, x => x, { skipPreflight: true });
    const args = stages[0].args;
    assert.equal(args.includes('--convrot_int8'), mode === 'int8');
    assert.equal(args.includes('--fp8_scaled'), mode === 'fp8');
    assert.ok(!args.includes('--convrot_int8_bwd'));
  }
});

for (const base of ['raw', 'turbo']) test(`saved LoKR independent ${base} sampling uses the common adapter loader`, t => {
  const f = fixture(t), config = K.defaults(); config.network_arguments.network_module = K.LOKR_MODULE;
  const weights = path.join(f.root, 'lokr.safetensors'); fs.writeFileSync(weights, 'weights');
  fs.writeFileSync(path.join(f.root, 'sample_prompts.txt'), 'fox --s 8 --l 1 --d 0');
  const { stages } = B.prepareGeneration(config, f.root, f.global, { krea2_base: base, network_weights: weights, network_mul: 0.5 }, x => x, { skipPreflight: true });
  const args = stages[0].args, value = flag => args[args.indexOf(flag) + 1];
  assert.equal(value('--lora_weight'), weights); assert.equal(value('--lora_multiplier'), '0.5');
  assert.equal(value('--dit'), base === 'raw' ? f.models.dit : f.models.turbo);
  assert.equal(value('--guidance_scale'), base === 'raw' ? '3.5' : '1');
  assert.equal(args.includes('--mu'), base === 'turbo');
});
test('datasets reject Anima-only features and invalid dimensions', () => {
  for (const change of [d => d.datasets[0].subsets[0].epoch_sample_rate = 0.5,
    d => d.general.min_bucket_reso = 512, d => d.datasets[0].resolution = [1000,1024]]) {
    const d = K.datasetDefaults(); change(d); assert.throws(() => K.validateDataset(d));
  }
});
test('cache directories separate folders/resolutions, reuse identical input and invalidate captions/models', t => {
  const f = fixture(t), load = () => TOML.parse(fs.readFileSync(B.prepareDataset(f.dataset,f.root,f.rt),'utf8'));
  const first = load().datasets[0].cache_directory; assert.equal(load().datasets[0].cache_directory,first);
  fs.writeFileSync(path.join(f.images,'one.txt'),'changed caption');
  const second = load().datasets[0].cache_directory; assert.notEqual(second,first);
  fs.appendFileSync(f.models.text_encoder,'changed'); assert.notEqual(load().datasets[0].cache_directory,second);
  f.dataset.datasets.push({ ...f.dataset.datasets[0], resolution: [512,512] });
  const converted = load(); assert.equal(converted.datasets.length,2); assert.notEqual(converted.datasets[0].cache_directory,converted.datasets[1].cache_directory);
  assert.equal(converted.datasets[0].image_directory,f.images); assert.ok(!('subsets' in converted.datasets[0]));
  assert.ok(!fs.readdirSync(f.images).some(x => x.endsWith('.safetensors')));
});
test('same filename stems are rejected before creating ambiguous Musubi caches', t => {
  const f = fixture(t); fs.writeFileSync(path.join(f.images,'one.jpg'),'image');
  assert.throws(() => B.prepareDataset(f.dataset,f.root,f.rt), /Duplicate image stems/);
});
test('missing captions are listed before producing a usable training dataset; empty captions are allowed', t => {
  const f = fixture(t);
  fs.writeFileSync(path.join(f.images, 'two.png'), 'image');
  fs.writeFileSync(path.join(f.images, 'three.jpg'), 'image');
  assert.throws(() => B.prepareDataset(f.dataset, f.root, f.rt), err => {
    assert.match(err.message, /Missing caption files/);
    assert.ok(err.message.includes(path.join(f.images, 'two.txt')));
    assert.ok(err.message.includes(path.join(f.images, 'three.txt')));
    return true;
  });
  assert.ok(!fs.existsSync(path.join(f.root, '_krea2_dataset.toml')));
  fs.writeFileSync(path.join(f.images, 'two.txt'), '');
  fs.writeFileSync(path.join(f.images, 'three.txt'), '');
  assert.doesNotThrow(() => B.prepareDataset(f.dataset, f.root, f.rt));
});
for (const ext of ['avif', 'AVIF', 'jxl', 'JXL']) test(`mixed directory rejects ${ext} instead of silently caching untracked images`, t => {
  const f = fixture(t), extra = path.join(f.images, `one.${ext}`);
  fs.writeFileSync(extra, 'image');
  assert.throws(() => B.prepareDataset(f.dataset, f.root, f.rt), err => {
    assert.match(err.message, /Unsupported Krea 2 images/); assert.ok(err.message.includes(extra)); return true;
  });
});
test('three-stage launch uses isolated module names, snapshots and correct CLI flags', t => {
  const f = fixture(t), config = K.defaults(); config.training_arguments.sample_every_n_steps = 5;
  config.network_arguments.auto_resume_last_state = true;
  savedState(f.root, 'saved-state');
  const prepared = B.prepareTraining(config,f.dataset,f.root,f.global, x=>x, {skipPreflight:true});
  assert.deepEqual(prepared.stages.map(x=>x.phase), ['cache_latents','cache_text','training']);
  const merged = TOML.parse(fs.readFileSync(path.join(f.root,'_krea2_config.toml'),'utf8'));
  assert.equal(merged.network_module,K.MODULE); assert.ok(merged.resume.endsWith('saved-state'));
  assert.equal(merged.log_config, true);
  assert.equal(merged.logging_dir, path.join(f.root, 'output', 'tensorboard'));
  assert.equal(merged.logging_dir, B.tensorboardLogDir(f.root));
  assert.ok(fs.statSync(merged.logging_dir).isDirectory());
  assert.ok(!('text_encoder_lr' in merged)); assert.ok(!('auto_resume_last_state' in merged));
  fs.writeFileSync(path.join(f.root,'sample_prompts.txt'),'changed');
  const prompts = JSON.parse(fs.readFileSync(merged.sample_prompts,'utf8'));
  assert.deepEqual(prompts, [{ prompt: 'A fox', negative_prompt: '', width: 1024, height: 1024, sample_steps: 52, cfg_scale: 3.5, seed: 0 }]);
  assert.ok(prepared.stages[2].args.includes('--module'));
});
test('Turbo generation uses separate defaults, original Turbo, seed zero and strength zero', t => {
  const f = fixture(t); const lora = path.join(f.root,'lora.safetensors'); fs.writeFileSync(lora,'weights');
  const config = K.defaults();
  const p = B.prepareGeneration(config,f.root,f.global,{network_weights:lora,network_mul:0},x=>x,{skipPreflight:true});
  const args = p.stages[0].args, value = flag => args[args.indexOf(flag)+1];
  assert.equal(value('--dit'),f.models.turbo); assert.equal(value('--steps'),'8'); assert.equal(value('--guidance_scale'),'1');
  assert.equal(value('--mu'),'1.15'); assert.equal(value('--lora_multiplier'),'0');
  assert.match(fs.readFileSync(value('--from_file'), 'utf8'), /--d 0/);
  assert.ok(args.includes('--text_encoder_cpu'));
  assert.match(fs.readFileSync(path.join(f.root,'sample_prompts.txt'),'utf8'), /--s 52/);
  assert.throws(()=>B.prepareGeneration(config,f.root,f.global,{gen_gpu_ids:'0,1'},x=>x,{skipPreflight:true}),/one GPU/);
});
test('training snapshots preserve explicit and empty negatives for CFG', t => {
  const f = fixture(t), config = K.defaults(); config.training_arguments.sample_every_n_steps = 5;
  fs.writeFileSync(path.join(f.root, 'sample_prompts.txt'), 'fox --l 4 --n blurry\ncat --n \n');
  B.prepareTraining(config, f.dataset, f.root, f.global, x => x, { skipPreflight: true });
  const prompts = JSON.parse(fs.readFileSync(path.join(f.root, '_krea2_sample_prompts.json'), 'utf8'));
  assert.equal(prompts[0].negative_prompt, 'blurry'); assert.equal(prompts[0].cfg_scale, 4);
  assert.equal(prompts[1].negative_prompt, ''); assert.equal(prompts[1].cfg_scale, 3.5);
});
test('manual generation loads models once, snapshots per-prompt values and overrides training steps/CFG', t => {
  const f = fixture(t);
  fs.writeFileSync(path.join(f.root, 'sample_prompts.txt'), '# comment\nfox --w 512 --h 768 --s 52 --l 3.5 --d 0 --n blurry\ncat --s 80 --l 5 --d 42\n');
  const prepared = B.prepareGeneration(K.defaults(), f.root, f.global, { krea2_steps: 12, krea2_cfg: 2 }, x => x, { skipPreflight: true });
  assert.equal(prepared.stages.length, 1);
  const args = prepared.stages[0].args, value = flag => args[args.indexOf(flag) + 1];
  assert.equal(value('--steps'), '12'); assert.equal(value('--guidance_scale'), '2');
  const snapshot = fs.readFileSync(value('--from_file'), 'utf8');
  assert.equal(snapshot, 'fox --w 512 --h 768 --d 0 --n blurry\ncat --w 1024 --h 1024 --d 42\n');
  fs.writeFileSync(path.join(f.root, 'sample_prompts.txt'), 'changed');
  assert.equal(fs.readFileSync(value('--from_file'), 'utf8'), snapshot);
});
test('preflight is deferred until the owned pipeline runs', t => {
  const f = fixture(t), config = K.defaults();
  const train = B.prepareTraining(config, f.dataset, f.root, f.global);
  const gen = B.prepareGeneration(config, f.root, f.global, {});
  for (const prepared of [train, gen]) {
    assert.equal(prepared.stages[0].phase, 'preflight');
    assert.equal(prepared.stages[0].timeout, 60000);
    assert.match(prepared.stages[0].args[1], /torch.cuda.is_available/);
  }
});
test('unsupported or invalid prompt controls fail explicitly', () => {
  for (const line of ['fox --ss heun','fox --ls 1','fox --w nope','fox --w 1000','fox --s 0','fox --d -1','fox --l 1','fox --w',' --w 512']) assert.throws(()=>B.validatePrompts(line));
});
function fakeSpawn(codes, children) {
  return () => {
    const p = new EventEmitter(); p.stdout = new EventEmitter(); p.stderr = new EventEmitter(); p.pid = children.length + 1;
    children.push(p); const code = codes.shift(); if (code !== undefined) setImmediate(()=>p.emit('close',code));
    return p;
  };
}
const fakePrepared = { rt: { python:'isolated-python', cwd:'vendor' }, stages: ['cache_latents','cache_text','training'].map(phase=>({phase,args:[]})), gpuIds:'0' };
test('all stages run in order and publish a completed outcome', async () => {
  const children=[], phases=[];
  const p=B.pipeline(fakePrepared,{spawnProcess:fakeSpawn([0,0,0],children),onPhase:x=>phases.push(x)});
  assert.equal(await p.start(),'completed'); assert.equal(children.length,3);
  assert.deepEqual(phases,['cache_latents','cache_text','training','completed']);
});
test('failed cache halts the pipeline and reports failed rather than stopped', async () => {
  const children=[]; const p=B.pipeline(fakePrepared,{spawnProcess:fakeSpawn([0,2,0],children)});
  assert.equal(await p.start(),'failed'); assert.equal(children.length,2);
});
for (const phase of ['cache_latents','cache_text','training']) test(`stop during ${phase} prevents all later launches`, async () => {
  const children=[], codes=phase==='cache_latents'?[]:phase==='cache_text'?[0]:[0,0];
  let entered; const ready=new Promise(r=>entered=r);
  const p=B.pipeline(fakePrepared,{spawnProcess:fakeSpawn(codes,children),onPhase:x=>{if(x===phase) setImmediate(entered);},kill:proc=>proc.emit('close',null)});
  const done=p.start(); await ready; await p.stop(); assert.equal(await done,'stopped');
  assert.equal(children.length, ['cache_latents','cache_text','training'].indexOf(phase)+1);
});
test('spawn failure becomes a failed outcome without a later launch', async () => {
  let count=0;
  const p=B.pipeline(fakePrepared,{spawnProcess:()=>{count++;throw Error('runtime missing');}});
  assert.equal(await p.start(),'failed'); assert.equal(count,1);
});
test('preflight failure halts launch and preserves environment diagnostics', async () => {
  const children = [], logs = [];
  const prepared = { ...fakePrepared, stages: [{ phase: 'preflight', args: [], errorPrefix: 'Run setup_krea2 first.' }, ...fakePrepared.stages] };
  const p = B.pipeline(prepared, { spawnProcess: fakeSpawn([1], children), onLog: text => logs.push(text) });
  assert.equal(await p.start(), 'failed'); assert.equal(children.length, 1);
  assert.match(logs.join(''), /Run setup_krea2 first/);
});
test('preflight remains responsive to stop and prevents training', async () => {
  const children = [];
  const prepared = { ...fakePrepared, stages: [{ phase: 'preflight', args: [] }, ...fakePrepared.stages] };
  const p = B.pipeline(prepared, { spawnProcess: fakeSpawn([], children), kill: proc => proc.emit('close', null) });
  const done = p.start(); await new Promise(resolve => setImmediate(resolve));
  assert.equal(p.phase, 'preflight'); await p.stop();
  assert.equal(await done, 'stopped'); assert.equal(children.length, 1);
});
test('preflight timeout kills its process and blocks all subsequent stages', async () => {
  const children = [], killed = [];
  const prepared = { ...fakePrepared, stages: [{ phase: 'preflight', args: [], timeout: 5 }, ...fakePrepared.stages] };
  const p = B.pipeline(prepared, { spawnProcess: fakeSpawn([], children), kill: proc => { killed.push(proc.pid); proc.emit('close', null); } });
  assert.equal(await p.start(), 'failed'); assert.equal(children.length, 1); assert.deepEqual(killed, [1]);
});
