const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { spawn } = require('child_process');
const TOML = require('@iarna/toml');
const K = require('../shared/krea2');

const REVISION = 'f8a1b03794a49239a3539015075f5123d6c07d66';
const ROOT = path.resolve(__dirname, '../..');
const VENDOR = path.join(ROOT, 'vendor/musubi-tuner');
const MODEL_PATHS = { dit: 'krea2_raw_path', turbo: 'krea2_turbo_path', text_encoder: 'krea2_text_encoder_path', vae: 'krea2_vae_path' };
const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp']);

function tensorboardLogDir(jobPath) {
  return path.join(jobPath, 'output', 'tensorboard');
}
const UNSUPPORTED_IMAGE_EXTENSIONS = new Set(['.avif', '.jxl']);

function runtime(global, nativePath = x => x) {
  const envPath = require('./environment-manager').environmentPath(ROOT, 'krea2', global, nativePath);
  return { python: path.join(envPath, process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'),
    cwd: VENDOR, models: Object.fromEntries(Object.entries(MODEL_PATHS).map(([k, v]) => [k, nativePath(global.model_paths?.[v] || '')])) };
}
function fileIdentity(file) {
  if (!file || !fs.existsSync(file) || !fs.statSync(file).isFile()) throw Error(`File not found: ${file || '(empty path)'}`);
  const stat = fs.statSync(file);
  return { path: path.resolve(file), size: stat.size, modified: stat.mtimeMs };
}
function checkModels(rt, generation = false, base = 'turbo', prequantized = false) {
  fileIdentity(rt.python);
  for (const key of ['vae', 'text_encoder', generation ? base === 'turbo' ? 'turbo' : 'dit' : 'dit']) {
    fileIdentity(rt.models[key]);
    if (!rt.models[key].toLowerCase().endsWith('.safetensors')) throw Error(`${key}: expected a single .safetensors file`);
    // ComfyUI pre-quantized FP8 files cannot be loaded as the original base checkpoint.
    if (!prequantized && (key === 'dit' || key === 'turbo') && /fp8|int8/i.test(path.basename(rt.models[key]))) {
      throw Error(`Krea 2 ${key === 'turbo' ? 'Turbo' : 'RAW'} 需要原始 BF16 权重。当前文件 ${path.basename(rt.models[key])} 疑似已量化，请在模型设置中选择原始权重，再在任务中开启 ConvRot INT8 或 scaled FP8。`);
    }
  }
}
function preflightStage(config) {
  const attention = config.training_arguments.flash_attn ? 'import flash_attn' : config.training_arguments.xformers ? 'import xformers' : '';
  const compiler = config.training_arguments.compile && (config.training_arguments.compile_backend ?? 'inductor') === 'inductor' ? 'import triton' : '';
  const script = `import torch, accelerate, diffusers, safetensors, tensorboard\nfrom pathlib import Path\nfrom transformers import Qwen3VLModel\nimport musubi_tuner.krea2_train_network as trainer\nassert Path(trainer.__file__).resolve().is_relative_to(Path(${JSON.stringify(VENDOR)}).resolve()), 'Reinstall the pinned local Musubi backend'\n${attention}\n${compiler}\nassert torch.cuda.is_available(), 'CUDA is unavailable'\nassert torch.cuda.is_bf16_supported(), 'GPU does not support bf16'\nprint('Krea 2 environment ready')`;
  return { phase: 'preflight', args: ['-c', script], timeout: 60000,
    errorPrefix: 'Krea 2 environment check failed. Run setup_krea2 first.' };
}
function processEnv(gpuIds) {
  const env = { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1', TOKENIZERS_PARALLELISM: 'false' };
  // The module must be installed in the isolated environment, not imported via project PYTHONPATH.
  delete env.PYTHONPATH;
  env.CUDA_VISIBLE_DEVICES = String(gpuIds || '0');
  return env;
}
function trainingEnv(config) {
  const k = config.krea2_arguments || {};
  const env = {
    K2_VRAM_GUARD_MODE: String(k.vram_guard_mode ?? 'auto'),
    K2_VRAM_GUARD_MAX_PERCENT: String(k.vram_guard_max_percent ?? 92),
    K2_VRAM_GUARD_RESERVE_MB: String(k.vram_guard_reserve_mb ?? 512),
    K2_VRAM_GUARD_AUTO_BLOCK_SWAP: k.vram_guard_auto_block_swap ? '1' : '0',
  };
  if (!process.env.PYTORCH_CUDA_ALLOC_CONF && !process.env.PYTORCH_ALLOC_CONF) {
    const parts = ['garbage_collection_threshold:0.8'];
    const maxSplit = Number(k.cuda_alloc_max_split_size_mb || 0);
    if (Number.isInteger(maxSplit) && maxSplit >= 32) parts.push(`max_split_size_mb:${maxSplit}`);
    env.PYTORCH_CUDA_ALLOC_CONF = parts.join(',');
  }
  return env;
}
function status(global, nativePath) {
  const rt = runtime(global, nativePath);
  return { revision: REVISION, python: rt.python, installed: fs.existsSync(rt.python),
    models: Object.fromEntries(Object.entries(rt.models).map(([k, p]) => [k, !!p && fs.existsSync(p)])) };
}
function prepareDataset(dataset, jobPath, rt, nativePath = x => x) {
  K.validateDataset(dataset, true);
  const models = ['vae', 'text_encoder'].map(k => fileIdentity(rt.models[k]));
  const result = { general: dataset.general || {}, datasets: [] };
  dataset.datasets.forEach((d, di) => d.subsets.forEach((s, si) => {
    const directory = nativePath(s.image_dir);
    if (!fs.statSync(directory).isDirectory()) throw Error(`Not an image directory: ${directory}`);
    const entries = fs.readdirSync(directory, { withFileTypes: true }).filter(e => e.isFile());
    // Musubi scans the original directory, so reject formats outside our fingerprint.
    const unsupported = entries.filter(e => UNSUPPORTED_IMAGE_EXTENSIONS.has(path.extname(e.name).toLowerCase()));
    if (unsupported.length) throw Error(`Unsupported Krea 2 images; convert to PNG, JPG, WEBP or BMP:\n${unsupported.map(e => path.join(directory, e.name)).join('\n')}`);
    const images = entries.filter(e => IMAGE_EXTENSIONS.has(path.extname(e.name).toLowerCase()));
    const missingCaptions = images.map(e => path.join(directory, path.parse(e.name).name + d.caption_extension)).filter(p => !fs.existsSync(p) || !fs.statSync(p).isFile());
    if (missingCaptions.length) throw Error(`Missing caption files; every training image requires a caption file (empty files are allowed):\n${missingCaptions.join('\n')}`);
    const files = images.map(e => {
      const image = path.join(directory, e.name), caption = path.join(directory, path.parse(e.name).name + d.caption_extension);
      return { image: fileIdentity(image), caption: fs.readFileSync(caption, 'utf8') };
    }).sort((a, b) => a.image.path.localeCompare(b.image.path));
    if (!files.length) throw Error(`No supported images in ${directory} (PNG, JPG, WEBP, BMP)`);
    const stems = files.map(f => path.parse(f.image.path).name.toLowerCase());
    if (new Set(stems).size !== stems.length) throw Error(`Duplicate image stems in ${directory}. Musubi caches use the filename without extension; rename the duplicates.`);
    const digest = crypto.createHash('sha256').update(JSON.stringify({ revision: REVISION, models, files,
      resolution: d.resolution, extension: d.caption_extension, bucket: dataset.general })).digest('hex').slice(0, 24);
    const cache = path.join(jobPath, 'cache', 'krea2', `${di}-${si}`, digest);
    fs.mkdirSync(cache, { recursive: true });
    result.datasets.push({ resolution: d.resolution, batch_size: d.batch_size, caption_extension: d.caption_extension,
      image_directory: path.resolve(directory), num_repeats: s.num_repeats, cache_directory: cache });
  }));
  const output = path.join(jobPath, '_krea2_dataset.toml');
  fs.writeFileSync(output, TOML.stringify(result), 'utf8');
  return output;
}
function lastWeights(jobPath, outputName, scoped = false) {
  const output = path.join(jobPath, 'output');
  if (!fs.existsSync(output)) return null;
  const candidates = fs.readdirSync(output, { withFileTypes: true })
    .filter(entry => entry.isFile() && entry.name.startsWith(outputName) &&
      (scoped ? /^-(?:step)?\d+\.safetensors$/ : /^(?:-resume-[A-Za-z0-9_]{1,32})?(?:-(?:step)?\d+)?\.safetensors$/).test(entry.name.slice(outputName.length)))
    .map(entry => path.join(output, entry.name))
    .map(file => ({ file, stat: fs.statSync(file) }))
    .filter(item => item.stat.size > 0)
    .sort((a, b) => b.stat.mtimeMs - a.stat.mtimeMs);
  const file = candidates[0]?.file;
  if (!file) return null;
  const state = file.slice(0, -'.safetensors'.length) + '-state';
  return fs.statSync(path.join(state, 'model.safetensors'), { throwIfNoEntry: false })?.size ? state : file;
}
function completeState(dir) {
  return ['model.safetensors', 'optimizer.bin', 'scheduler.bin', 'random_states_0.pkl'].every(name => {
    const stat = fs.statSync(path.join(dir, name), { throwIfNoEntry: false });
    return stat?.isFile() && stat.size > 0;
  });
}

async function resumeOptions(jobPath) {
  const output = path.join(jobPath, 'output');
  if (!fs.existsSync(output)) return [];
  const options = [];
  for (const entry of await fs.promises.readdir(output, { withFileTypes: true })) {
    if (!entry.isFile() || !entry.name.endsWith('.safetensors')) continue;
    const file = path.join(output, entry.name);
    const state = file.slice(0, -'.safetensors'.length) + '-state';
    let handle;
    try {
      // Read only the safetensors header. Renamed and final exports may lack a numeric suffix.
      handle = await fs.promises.open(file, 'r');
      const size = Buffer.alloc(8);
      if ((await handle.read(size, 0, 8, 0)).bytesRead !== 8) continue;
      const length = Number(size.readBigUInt64LE());
      if (!length || length > 8 * 1024 * 1024) continue;
      const header = Buffer.alloc(length);
      if ((await handle.read(header, 0, length, 8)).bytesRead !== length) continue;
      const meta = JSON.parse(header.toString('utf8'))?.__metadata__;
      if (!/^\d+$/.test(meta?.ss_epoch) || !/^\d+$/.test(meta?.ss_steps)) continue;
      const finishedAt = Number(meta.ss_training_finished_at);
      options.push({
        name: entry.name,
        file,
        epoch: Number(meta.ss_epoch),
        steps: Number(meta.ss_steps),
        state: completeState(state) ? state : null,
        outputName: typeof meta.ss_output_name === 'string' && meta.ss_output_name ? meta.ss_output_name : null,
        learningRate: meta.ss_learning_rate != null && meta.ss_learning_rate !== '' ? String(meta.ss_learning_rate) : null,
        lrScheduler: typeof meta.ss_lr_scheduler === 'string' && meta.ss_lr_scheduler ? meta.ss_lr_scheduler : null,
        finishedAt: Number.isFinite(finishedAt) && finishedAt > 0 ? finishedAt : null,
        modelHash: typeof meta.sshs_model_hash === 'string' && meta.sshs_model_hash ? meta.sshs_model_hash : null,
        parentCheckpoint: typeof meta.krea2_parent_checkpoint === 'string' && meta.krea2_parent_checkpoint ? meta.krea2_parent_checkpoint : null,
        parentHash: typeof meta.krea2_parent_hash === 'string' && meta.krea2_parent_hash ? meta.krea2_parent_hash : null,
        parentOutputName: typeof meta.krea2_parent_output_name === 'string' && meta.krea2_parent_output_name ? meta.krea2_parent_output_name : null,
        resumeMode: meta.krea2_resume_mode === 'weights' || meta.krea2_resume_mode === 'full' ? meta.krea2_resume_mode : null,
      });
    } catch (error) {
      if (!(error instanceof SyntaxError) && error.code !== 'ENOENT') throw error;
    } finally {
      await handle?.close();
    }
  }
  return options.sort((a,b) => b.epoch - a.epoch || b.steps - a.steps || a.name.localeCompare(b.name));
}

function lastState(jobPath, prefix) {
  const output = path.join(jobPath, 'output');
  if (!fs.existsSync(output)) return null;
  const states = fs.readdirSync(output).filter(n => n.endsWith('-state') &&
    (!prefix || (n.startsWith(prefix) && /^-(?:step)?\d+-state$/.test(n.slice(prefix.length)))) &&
    fs.statSync(path.join(output, n)).isDirectory());
  const valid = states.map(n => path.join(output, n)).filter(completeState);
  // Copying a directory changes its timestamp. Rank by the actual training state instead.
  const latest = valid.map(file => ({ file, time: fs.statSync(path.join(file, 'optimizer.bin')).mtimeMs }))
    .sort((a, b) => b.time - a.time)[0]?.file;
  if (!latest && states.length) throw Error('未找到完整的 Krea 2 续训状态，请检查模型、优化器、调度器和随机状态文件。');
  return latest;
}
function prepareTraining(config, dataset, jobPath, global, nativePath = x => x, options = {}) {
  K.validate(config); K.validateDataset(dataset, true);
  const rt = runtime(global, nativePath);
  checkModels(rt);
  const datasetPath = prepareDataset(dataset, jobPath, rt, nativePath);
  const t = config.training_arguments, n = config.network_arguments, k = config.krea2_arguments;
  const merged = { ...K.pick(t, K.TRAIN_KEYS), ...K.pick(n, K.NETWORK_KEYS),
    timestep_sampling: k.timestep_sampling, weighting_scheme: k.weighting_scheme,
    discrete_flow_shift: k.discrete_flow_shift ?? 2.5,
    dit: rt.models.dit, vae: rt.models.vae, dataset_config: datasetPath,
    output_dir: path.join(jobPath, 'output'), logging_dir: tensorboardLogDir(jobPath), log_config: true,
    save_state: true, save_state_on_train_end: true, save_last_n_epochs_state: 1, save_last_n_steps_state: 1 };
  delete merged.auto_resume_last_state;
  delete merged.resume_branch;
  const layers = K.layerPlan(n);
  delete merged.layer_preset;
  delete merged.layer_selection;
  delete merged.layer_overrides;
  if (layers) merged.network_args = [...(n.network_args || []), 'krea2_layers=' + JSON.stringify(layers)];
  if (n.network_weights) {
    merged.network_weights = nativePath(n.network_weights);
    // LoKR splits and full/low-rank mode are encoded in tensor shapes.
    if (n.network_module === K.LOKR_MODULE) merged.dim_from_weights = true;
  }
  const weightsOnly = n.resume_mode === 'weights';
  const branch = n.resume_branch ? t.output_name + '-resume-' + n.resume_branch : null;
  if (n.auto_resume_last_state) merged.resume = weightsOnly
    ? lastWeights(jobPath, branch || t.output_name, !!branch) : lastState(jobPath, branch);
  else if (n.resume) merged.resume = nativePath(n.resume);
  if (branch) {
    if (!merged.resume) throw Error('未找到该分支的续训来源。首次创建分支请关闭自动恢复，手动指定已有权重或状态。');
    merged.output_name = branch;
  }
  if (weightsOnly && !merged.resume) throw Error('仅权重续训需要指定已有检查点或启用自动恢复并找到匹配的权重。');
  if (weightsOnly && merged.network_weights) throw Error('仅权重续训请使用续训来源，并清空上方的权重初始化路径。');
  if (merged.resume && !weightsOnly && fs.statSync(merged.resume, { throwIfNoEntry: false })?.isFile())
    throw Error('完整续训需要选择 -state 状态目录。');
  if (!merged.resume) delete merged.resume;
  if (merged.resume && !fs.existsSync(merged.resume)) throw Error(`Resume state not found: ${merged.resume}`);
  if (merged.resume && !weightsOnly && !completeState(merged.resume))
    throw Error('完整续训状态缺失或不完整，请刷新续训列表并重新选择模型。');
  if (merged.network_weights) fileIdentity(merged.network_weights);
  const promptFile = path.join(jobPath, 'sample_prompts.txt');
  if (t.sample_every_n_epochs || t.sample_every_n_steps) {
    merged.sample_offload_dit = t.sample_offload_dit ?? true;
    const turbo = k.preview_base === 'turbo';
    if (turbo) {
      const precision = t.convrot_int8 ? 'int8' : t.fp8_scaled ? 'fp8' : null;
      const preset = precision && global.model_paths?.[`krea2_turbo_${precision}_path`]?.trim();
      const file = preset ? nativePath(preset) : rt.models.turbo;
      if (!file || !fs.existsSync(file)) throw Error('请在 Krea 2 模型路径中配置 Turbo 权重');
      checkModels({ ...rt, models: { ...rt.models, turbo: file } }, true, 'turbo', !!preset);
      if (path.resolve(file) === path.resolve(rt.models.dit)) throw Error('Turbo 采样底模不能与 RAW 训练底模相同');
      merged.preview_turbo_dit = file;
      if (preset) merged.preview_prequantized = precision;
    }
    if (!fs.existsSync(promptFile) || !fs.readFileSync(promptFile, 'utf8').trim()) throw Error('Training sampling requires prompts');
    const prompts = validatePrompts(fs.readFileSync(promptFile, 'utf8'), !turbo).map(line => {
      const { prompt, values } = parsePrompt(line);
      // Musubi only enables CFG when negative_prompt is present, including "".
      return { prompt, ...(!turbo && { negative_prompt: values.n ?? '' }), width: Number(values.w ?? 1024),
        height: Number(values.h ?? 1024), sample_steps: turbo ? k.turbo_preview_steps ?? 8 : Number(values.s ?? 52),
        cfg_scale: turbo ? 1 : Number(values.l ?? 3.5), seed: Number(values.d ?? 0) };
    });
    const snapshot = path.join(jobPath, '_krea2_sample_prompts.json');
    fs.writeFileSync(snapshot, JSON.stringify(prompts, null, 2), 'utf8');
    merged.sample_prompts = snapshot; merged.text_encoder = rt.models.text_encoder;
  }
  const configFile = path.join(jobPath, '_krea2_config.toml');
  fs.mkdirSync(merged.logging_dir, { recursive: true });
  fs.writeFileSync(configFile, TOML.stringify(merged), 'utf8');
  const stages = [
    ...(options.skipPreflight ? [] : [preflightStage(config)]),
    { phase: 'cache_latents', args: ['-m', 'musubi_tuner.krea2_cache_latents', '--dataset_config', datasetPath,
      '--vae', rt.models.vae, '--batch_size', String(k.vae_batch_size || 1), '--num_workers', String(t.max_data_loader_n_workers || 0), '--skip_existing'] },
    { phase: 'cache_text', args: ['-m', 'musubi_tuner.krea2_cache_text_encoder_outputs', '--dataset_config', datasetPath,
      '--text_encoder', rt.models.text_encoder, '--batch_size', String(k.text_encoder_batch_size || 1), '--num_workers', String(t.max_data_loader_n_workers || 0), '--skip_existing'] },
    { phase: 'training', args: ['-m', 'accelerate.commands.launch', '--num_processes', '1', '--num_machines', '1',
      '--mixed_precision', 'bf16', '--num_cpu_threads_per_process', '1', '--module', 'musubi_tuner.krea2_train_network', '--config_file', configFile] },
  ];
  fs.writeFileSync(path.join(jobPath, '_krea2_launch.json'), JSON.stringify({ revision: REVISION, python: rt.python,
    cwd: rt.cwd, gpu_ids: config.gpu_ids || '0', stages }, null, 2));
  return { rt, stages, gpuIds: config.gpu_ids, perf: monitoring(config), trainingEnv: trainingEnv(config) };
}
function parsePrompt(line) {
  const parts = line.split(' --'), prompt = parts.shift().trim(), values = {};
  for (const part of parts) {
    const match = part.match(/^(\w+)(?:\s+([\s\S]*))?$/);
    if (!match) throw Error(`Invalid Krea 2 prompt option: --${part}`);
    values[match[1]] = match[2] ?? '';
  }
  return { prompt, values };
}
function validatePrompts(text, training = true) {
  const options = new Set(['w', 'h', 's', 'l', 'd', 'n']);
  const lines = text.split(/\r?\n/).filter(l => l.trim() && !l.trimStart().startsWith('#'));
  if (!lines.length) throw Error('At least one prompt is required');
  for (const line of lines) {
    const { prompt, values } = parsePrompt(line);
    if (!prompt) throw Error('Prompt text is required');
    for (const [key, value] of Object.entries(values)) {
      const arg = `${key} ${value}`, v = Number(value);
      if (!options.has(key)) throw Error(`Unsupported Krea 2 prompt option: --${arg}`);
      if (key !== 'n' && !value.trim()) throw Error(`Invalid prompt value: --${arg}`);
      if (key !== 'n' && !Number.isFinite(v)) throw Error(`Invalid prompt value: --${arg}`);
      if (['w','h'].includes(key) && (!Number.isInteger(v) || v < 256 || v % 16)) throw Error('Prompt resolution must be >=256 and a multiple of 16');
      if (key === 's' && (!Number.isInteger(v) || v < 1 || v > 1000)) throw Error('Prompt steps must be in 1..1000');
      if (key === 'd' && (!Number.isInteger(v) || v < 0)) throw Error('Prompt seed must be a nonnegative integer');
      if (key === 'l' && (training ? v <= 1 : v < 1)) throw Error(training ? 'RAW training previews require CFG > 1' : 'CFG must be >= 1');
    }
  }
  return lines;
}
function prepareGeneration(config, jobPath, global, request, nativePath = x => x, options = {}) {
  K.validate(config);
  const rt = runtime(global, nativePath), base = request.krea2_base || 'turbo';
  if (!['raw', 'turbo'].includes(base)) throw Error('Generation base must be raw or turbo');
  const choice = request.krea2_precision ?? 'auto';
  if (!['auto', 'int8', 'fp8', 'bf16'].includes(choice)) throw Error('Invalid Krea 2 precision');
  const t = config.training_arguments;
  const precision = choice === 'auto' ? (t.convrot_int8 ? 'int8' : t.fp8_scaled ? 'fp8' : 'bf16') : choice;
  const preset = ['int8', 'fp8'].includes(choice) && global.model_paths?.[`krea2_${base}_${choice}_path`]?.trim();
  if (preset) rt.models[base === 'raw' ? 'dit' : 'turbo'] = nativePath(preset);
  checkModels(rt, true, base, !!preset);
  const ids = String(request.gen_gpu_ids || config.gpu_ids || '0');
  if (!/^\d+$/.test(ids)) throw Error('Krea 2 generation supports one GPU');
  const prompts = validatePrompts(fs.readFileSync(path.join(jobPath, 'sample_prompts.txt'), 'utf8'), false);
  const steps = request.krea2_steps ?? (base === 'turbo' ? 8 : 52), cfg = request.krea2_cfg ?? (base === 'turbo' ? 1 : 3.5);
  if (!Number.isInteger(steps) || steps < 1 || steps > 1000 || !Number.isFinite(cfg) || cfg < 1) throw Error('Invalid generation steps/CFG');
  if (base === 'raw' && cfg <= 1) throw Error('RAW generation requires CFG > 1');
  // Snapshot only the per-prompt controls; manual steps/CFG override training values.
  const snapshot = path.join(jobPath, '_krea2_generate_prompts.txt');
  fs.writeFileSync(snapshot, prompts.map(line => {
    const { prompt, values } = parsePrompt(line);
    return `${prompt} --w ${values.w || 1024} --h ${values.h || 1024} --d ${values.d || 0}${values.n ? ` --n ${values.n}` : ''}`;
  }).join('\n') + '\n', 'utf8');
  const args = ['-m', 'musubi_tuner.krea2_generate_image', '--from_file', snapshot, '--dit', base === 'turbo' ? rt.models.turbo : rt.models.dit,
    '--vae', rt.models.vae, '--text_encoder', rt.models.text_encoder, '--text_encoder_cpu',
    '--steps', String(steps), '--guidance_scale', String(cfg),
    '--save_path', path.join(jobPath, 'samples'), '--attn_mode', config.training_arguments.flash_attn ? 'flash' :
      config.training_arguments.xformers ? 'xformers' : 'torch', '--blocks_to_swap', String(config.training_arguments.blocks_to_swap || 0)];
  if (base === 'turbo') args.push('--mu', '1.15');
  const decode = request.krea2_vae_decode ?? 'auto';
  if (!['auto', 'full', 'tiled'].includes(decode)) throw Error('Invalid Krea 2 VAE decode mode');
  args.push('--vae_decode', decode);
  if (preset) args.push('--prequantized', precision);
  else if (precision === 'fp8') args.push('--fp8_scaled');
  else if (precision === 'int8') args.push('--convrot_int8');
  if (config.training_arguments.split_attn) args.push('--split_attn');
  if (config.training_arguments.blocks_to_swap) {
    if (config.training_arguments.use_pinned_memory_for_block_swap) args.push('--use_pinned_memory_for_block_swap');
    if (config.training_arguments.block_swap_h2d_only) {
      args.push('--block_swap_h2d_only');
      if (config.training_arguments.block_swap_ring_size) args.push('--block_swap_ring_size', String(config.training_arguments.block_swap_ring_size));
    }
  }
  if (request.network_weights) {
    const file = nativePath(request.network_weights); fileIdentity(file);
    const multiplier = request.network_mul ?? 1;
    if (typeof multiplier !== 'number' || !Number.isFinite(multiplier)) throw Error('Invalid LoRA strength');
    args.push('--lora_weight', file, '--lora_multiplier', String(multiplier));
  }
  const stages = [...(options.skipPreflight ? [] : [preflightStage(config)]), { phase: 'generating', args }];
  return { rt, stages, gpuIds: ids, perf: monitoring(config) };
}

function monitoring(config) {
  return require('./perf/settings').monitoring(config, 'krea2');
}

// A single owner spans all stages, including the gaps between child processes.
function pipeline(prepared, { onLog = () => {}, onPhase = () => {}, onDone = () => {}, spawnProcess = spawn, kill = p => p.kill() } = {}) {
  const job = { krea2: true, type: 'training', phase: 'preparing', cancelled: false, process: null, pid: null,
    startTime: Date.now(), logBuffer: [], gpuIds: prepared.gpuIds, outcome: null };
  let started = false;
  job.stop = async () => { job.cancelled = true; job.phase = 'stopping'; onPhase(job.phase); if (job.process) await kill(job.process); };
  job.start = async () => {
    if (started) throw Error('Pipeline already started'); started = true;
    let error;
    try {
      for (const stage of prepared.stages) {
        if (job.cancelled) break;
        job.phase = stage.phase; onPhase(stage.phase); onLog(`\n[${prepared.label || 'Krea 2'}] ${stage.phase}\n`);
        await new Promise((resolve, reject) => {
          const proc = spawnProcess(prepared.rt.python, stage.args, { cwd: prepared.rt.cwd,
            env: {
              ...processEnv(prepared.gpuIds),
              ...(stage.phase === 'training' && prepared.trainingEnv),
              ...(['training','generating'].includes(stage.phase) && prepared.perfEnv),
            },
            windowsHide: true, shell: false,
            detached: process.platform !== 'win32' });
          job.process = proc; job.pid = proc.pid;
          let timer, timedOut = false;
          const failure = message => Error(`${stage.errorPrefix ? stage.errorPrefix + '\n' : ''}${message}`);
          if (stage.timeout) timer = setTimeout(() => {
            timedOut = true;
            onLog(`\n${stage.phase} timed out; stopping process\n`);
            Promise.resolve().then(() => kill(proc)).catch(err => onLog(`ERROR: ${err.message}\n`));
          }, stage.timeout);
          proc.stdout?.on('data', data => onLog(data.toString())); proc.stderr?.on('data', data => onLog(data.toString()));
          proc.on('error', err => { clearTimeout(timer); reject(failure(err.message)); });
          proc.on('close', code => {
            clearTimeout(timer); job.process = null; job.pid = null;
            if (job.cancelled) resolve();
            else if (timedOut) reject(failure(`${stage.phase} timed out`));
            else if (code === 0) resolve();
            else reject(failure(`${stage.phase} failed (exit ${code})`));
          });
        });
      }
    } catch (err) { error = err; onLog(`\nERROR: ${err.message}\n`); }
    job.outcome = job.cancelled ? 'stopped' : error ? 'failed' : 'completed';
    job.phase = job.outcome; onLog(`\n[${prepared.label || 'Krea 2'}] ${job.outcome}\n`); onPhase(job.phase); onDone(job.outcome, error);
    return job.outcome;
  };
  return job;
}
module.exports = { REVISION, VENDOR, runtime, status, tensorboardLogDir, prepareDataset, prepareTraining, prepareGeneration, validatePrompts, pipeline, resumeOptions };
