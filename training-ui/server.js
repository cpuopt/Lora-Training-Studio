const express = require('express');
const { spawn, execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');
const { environmentPath: animaLuminaEnvironmentPath } = require('./lib/anima-lumina-env');
const { snapshotSamplePrompts } = require('./lib/prompt-snapshot');
const { countDatasetImages } = require('./lib/dataset-images');
const LBAI = require('./shared/lbai');
const { memoryTraceUpdateError } = require('./lib/memory-trace-settings');
const {readAnimaLayers, validateLayerArgs} = require('./lib/anima-layers');
const TOML = require('@iarna/toml');
const Krea2 = require('./shared/krea2');
const kreaBackend = require('./lib/krea2-backend');
const Moss = require('./shared/moss');
const mossBackend = require('./lib/moss-backend');
const { monitoring: performanceSettings } = require('./lib/perf/settings');
const { tensorboardPath, tensorboardProxy, waitForTensorboard } = require('./lib/tensorboard-proxy');
const { findAvailablePort } = require('./lib/ports');
const http = require('http');
const WebSocket = require('ws');

// Model dependencies are installed explicitly from Global Settings, never on UI startup.

const app = express();
const server = http.createServer(app);
const { UiAccess } = require('./lib/ui-access');
const uiAccess = new UiAccess();
uiAccess.mount(app);
const wss = new WebSocket.Server({ server, verifyClient: ({ req }) => uiAccess.websocketAllowed(req) });
wss.on('connection', (socket, request) => uiAccess.track(socket, request));

// Parse CLI argument for port
const args = process.argv.slice(2);
const portArg = args.find(a => a.startsWith('--port='));
const DEFAULT_PORT = portArg
    ? parseInt(portArg.split('=')[1])
    : (parseInt(args[0]) || 3000);

// Paths
const ROOT_DIR = path.join(__dirname, '..');
const JOBS_DIR = path.join(__dirname, 'jobs');
const TEMPLATES_DIR = path.join(__dirname, 'templates');
const GLOBAL_CONFIG_PATH = path.join(__dirname, 'global_config.toml');
const UPLOAD_DIR = path.join(__dirname, 'public', 'uploads');
const ARCHITECTURES_PATH = path.join(__dirname, 'architectures.json');

// Load architecture registry
const ARCH_REGISTRY = JSON.parse(fs.readFileSync(ARCHITECTURES_PATH, 'utf8'));

// Resolve architecture from a job config's network_module
function getArchForJob(jobConfig) {
    if (jobConfig?.architecture) {
        const arch = ARCH_REGISTRY.architectures[jobConfig.architecture];
        if (!arch) throw new Error('Unknown architecture: ' + jobConfig.architecture);
        return { id: jobConfig.architecture, ...arch };
    }
    if (jobConfig?.moss_arguments) return { id: 'moss_image', ...ARCH_REGISTRY.architectures.moss_image };
    const netModule = jobConfig?.network_arguments?.network_module || '';
    for (const [archId, arch] of Object.entries(ARCH_REGISTRY.architectures)) {
        if (arch.network_modules.includes(netModule)) {
            return { id: archId, ...arch };
        }
    }
    // Check for architecture-specific training sections as fallback
    for (const [archId, arch] of Object.entries(ARCH_REGISTRY.architectures)) {
        if (arch.training_section && jobConfig[arch.training_section]) {
            return { id: archId, ...arch };
        }
    }
    // Default
    const defaultId = ARCH_REGISTRY.default_architecture;
    return { id: defaultId, ...ARCH_REGISTRY.architectures[defaultId] };
}

// Build model_arguments from registry + global config for a given architecture
function buildModelArgs(arch, globalConfig) {
    const modelArgs = {};
    for (const [configKey, pathDef] of Object.entries(arch.global_paths)) {
        modelArgs[pathDef.cli_flag] = globalConfig.model_paths?.[configKey] || '';
    }
    return modelArgs;
}

// Middleware
app.use('/tensorboard/:jobKey', tensorboardProxy(name => tbProcesses.get(name)));
app.use(express.json({ limit: '50mb' }));
require('./lib/frontend').mountFrontend(app);
app.use('/uploads', express.static(UPLOAD_DIR));
app.get('/api/anima-layers', (req, res) => {
    try {
        res.json(readAnimaLayers(getGlobalConfig().model_paths?.dit_path));
    } catch (error) { res.status(400).json({error: error.message}); }
});

// Ensure directories exist
if (!fs.existsSync(JOBS_DIR)) {
    fs.mkdirSync(JOBS_DIR, { recursive: true });
}
if (!fs.existsSync(UPLOAD_DIR)) {
    fs.mkdirSync(UPLOAD_DIR, { recursive: true });
}

// Ensure global config exists from template
const TEMPLATE_CONFIG_PATH = path.join(__dirname, 'global_config.template.toml');
if (!fs.existsSync(GLOBAL_CONFIG_PATH) && fs.existsSync(TEMPLATE_CONFIG_PATH)) {
    try {
        fs.copyFileSync(TEMPLATE_CONFIG_PATH, GLOBAL_CONFIG_PATH);
        console.log("Created global_config.toml from template.");
    } catch (e) {
        console.error("Failed to create global_config.toml from template:", e);
    }
}

// Track running processes
const runningJobs = new Map();
const trainingQueue = [];
let lastTrainingFailure = null;
const { DatasetLibrary } = require('./lib/dataset-library');
const datasetLibrary = new DatasetLibrary({
    root: path.join(__dirname, 'datasets'),
    isBusy: () => runningJobs.size > 0,
    toNativePath,
});
datasetLibrary.mount(app);
datasetLibrary.initialize().catch(error => console.warn('Dataset storage initialization failed:', error.message));
const { JobArtifacts } = require('./lib/job-artifacts');
new JobArtifacts({ jobsDir: JOBS_DIR, isRunning: name => runningJobs.has(name),
    thumbnail: target => datasetLibrary.thumbnail(target) }).mount(app);

const { ClientPortalStore, mountClientPortalAdmin } = require('./lib/client-portal-store');
const { ClientPortalService } = require('./lib/client-portal-service');
const clientPortalDataDir = path.join(__dirname, 'client-portal-data');
const clientPortalStore = new ClientPortalStore({
    jobsDir: JOBS_DIR,
    dataDir: clientPortalDataDir,
    toNativePath,
});
const clientPortalService = new ClientPortalService({
    jobsDir: JOBS_DIR,
    dataDir: clientPortalDataDir,
    toNativePath,
});
mountClientPortalAdmin(app, clientPortalStore, { service: clientPortalService });

// WebSocket clients per job
const wsClients = new Map(); // jobName -> Set<ws>

// --- Helper Functions ---

function sanitizeName(name) {
    let safe = name.replace(/[<>:"/\\|?*]/g, '').trim();
    if (!safe) safe = 'job_' + Date.now();
    return safe;
}

function stripQuotes(p) {
    if (typeof p !== 'string') return p;
    return p.replace(/^['"]+|['"]+$/g, '');
}

function normalizeLogLanguage(value) {
    return ['zh_CN', 'en', 'ja'].includes(value) ? value : 'zh_CN';
}

function applyGlobalConfigDefaults(config) {
    const normalized = config && typeof config === 'object' ? config : {};
    normalized.ui = normalized.ui && typeof normalized.ui === 'object' ? normalized.ui : {};
    normalized.ui.log_language = normalizeLogLanguage(normalized.ui.log_language);
    normalized.ui.lbai_targets = LBAI.normalizeTargets(normalized.ui.lbai_targets);
    return normalized;
}

function getJobPath(name) {
    return path.join(JOBS_DIR, sanitizeName(name));
}

function getGlobalConfig() {
    if (fs.existsSync(GLOBAL_CONFIG_PATH)) {
        try {
            const config = TOML.parse(fs.readFileSync(GLOBAL_CONFIG_PATH, 'utf8'));
            return applyGlobalConfigDefaults(config);
        } catch (err) {
            console.error('Failed to parse global config:', err.message);
        }
    }
    return applyGlobalConfigDefaults({
        model_paths: {
            // Anima
            dit_path: '',
            qwen3_path: '',
            vae_path: '',
            // Lumina
            lumina_dit_path: '',
            gemma2_path: '',
            lumina_vae_path: ''
        },
        anima_lumina_venv_path: '',
        venv_path: '', // Legacy explicit path only; new installs use venv-anima-lumina.
        ui: {
            log_language: 'zh_CN'
        }
    });
}

// Environment management has its own logs and process ownership; UI session authentication applies.
const { EnvironmentManager } = require('./lib/environment-manager');
const { TensorBenchmark } = require('./lib/tensor-benchmark');
const tensorBenchmark = new TensorBenchmark({ root: ROOT_DIR, getConfig: getGlobalConfig, nativePath: toNativePath,
    isBusy: () => runningJobs.size > 0 || !!persistentGenProcess || environmentManager.installing() || annotationService.localBusy() });
const environmentManager = new EnvironmentManager({ root: ROOT_DIR, getConfig: getGlobalConfig,
    isBusy: () => runningJobs.size > 0 || !!persistentGenProcess || tbProcesses.size > 0 || tensorBenchmark.busy() || annotationService.localBusy() });
environmentManager.mount(app);
tensorBenchmark.mount(app);
const { AnnotationService } = require('./lib/annotations');
const annotationService = new AnnotationService({ root: ROOT_DIR, getConfig: getGlobalConfig, nativePath: toNativePath,
    isBusy: () => runningJobs.size > 0 || !!persistentGenProcess || environmentManager.installing() || tensorBenchmark.busy() });
annotationService.mount(app);
const trainingLeaseFile = path.join(ROOT_DIR, '.runtime', 'ui-training-active.json');
function updateTrainingLease(active) {
    const temporary = trainingLeaseFile + '.tmp';
    fs.writeFileSync(temporary, JSON.stringify({pid:process.pid,active}));
    fs.renameSync(temporary, trainingLeaseFile);
}
setInterval(() => updateTrainingLease(runningJobs.size > 0 || !!persistentGenProcess || tbProcesses.size > 0 || tensorBenchmark.busy() || annotationService.busy()), 1000).unref();
app.use((req, res, next) => {
    const launch = req.method === 'POST' && /^\/api\/jobs\/[^/]+\/(train\/start|generate|tensorboard)$/.test(req.path);
    if (launch && environmentManager.installing()) return res.status(409).json({error:'Environment operation running; wait for it to finish'});
    if (launch && tensorBenchmark.busy()) return res.status(409).json({error:'请先停止性能测试，再启动训练或采样'});
    if (launch && annotationService.localBusy()) return res.status(409).json({error:'请先停止标注或等待模型管理完成'});
    if (launch) updateTrainingLease(true);
    next();
});
process.on('exit', () => {
    for (const child of [annotationService.child, annotationService.workerChild]) {
        if (!child?.pid) continue;
        try {
            if (isWindows) execFileSync('taskkill', ['/PID', String(child.pid), '/F', '/T'], {windowsHide:true,stdio:'ignore'});
            else if (child === annotationService.child) process.kill(-child.pid, 'SIGKILL');
            else child.kill();
        } catch (_) {}
    }
    if (tensorBenchmark.child?.pid) {
        try {
            if (process.platform === 'win32') execFileSync('taskkill', ['/PID', String(tensorBenchmark.child.pid), '/F', '/T'], {windowsHide:true,stdio:'ignore'});
            else process.kill(-tensorBenchmark.child.pid, 'SIGKILL');
        } catch (_) {}
    }
    for (const child of environmentManager.children.values()) {
        if (!child.pid) continue;
        try {
            if (isWindows) execFileSync('taskkill', ['/PID', String(child.pid), '/F', '/T'], {windowsHide:true,stdio:'ignore'});
            else process.kill(-child.pid, 'SIGKILL');
        } catch (_) {}
    }
});

// Serve architecture registry to frontend
app.get('/api/architectures', (req, res) => {
    res.json(ARCH_REGISTRY);
});

app.get('/api/backends/moss_image/status', async (req, res) => {
    try { res.json(await mossBackend.status(getGlobalConfig(), toNativePath)); }
    catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/api/backends/krea2/status', (req, res) => {
    res.json(kreaBackend.status(getGlobalConfig(), toNativePath));
});

app.get('/api/gpu/activity', (req, res) => {
    const activity = {};

    // Check running jobs (training/generation)
    for (const [name, job] of runningJobs.entries()) {
        if (job.gpuIds) {
            job.gpuIds.split(',').forEach(id => {
                const trimmed = id.trim();
                if (trimmed) {
                    activity[trimmed] = job.type === 'generation' ? 'sampling' : 'training';
                }
            });
        }
    }

    // Check persistent generation
    if (persistentGenProcess && persistentGenProcess.gpuIds) {
        persistentGenProcess.gpuIds.split(',').forEach(id => {
            const trimmed = id.trim();
            if (trimmed) activity[trimmed] = 'sampling';
        });
    }

    res.json(activity);
});

// Get GPU Information using nvidia-smi with Python fallback
async function getDetectedGPUs() {
    return new Promise((resolve) => {
        // 1. Try nvidia-smi
        const smi = spawn('nvidia-smi', ['--query-gpu=index,name,memory.total', '--format=csv,noheader']);
        let stdout = '';
        let stderr = '';

        smi.stdout.on('data', (data) => stdout += data);
        smi.stderr.on('data', (data) => stderr += data);

        smi.on('close', (code) => {
            if (code === 0 && stdout) {
                const gpus = stdout.trim().split('\n').map(line => {
                    const parts = line.split(',').map(s => s.trim());
                    if (parts.length < 3) return null;
                    return {
                        index: parseInt(parts[0]),
                        name: parts[1],
                        memory: parts[2]
                    };
                }).filter(g => g !== null);
                return resolve(gpus);
            }

            // UI discovery must not depend on any training environment.
            console.warn('nvidia-smi unavailable; install/check a model environment for CUDA diagnostics.');
            resolve([]);
        });

        smi.on('error', (err) => {
            resolve([]);
        });
    });
}

function getDefaultConfig() {
    const templatePath = path.join(TEMPLATES_DIR, 'config_template.toml');
    if (fs.existsSync(templatePath)) {
        try {
            return { config: TOML.parse(fs.readFileSync(templatePath, 'utf8')), useFallback: false };
        } catch (err) {
            console.error('Config template parse error:', err.message);
        }
    }
    return {
        config: {
            training_arguments: {
                output_name: 'my_anima_lora',
                memory_trace: false,
                learning_rate: 5e-5,
                max_train_epochs: 20,
                mixed_precision: 'bf16',
                save_precision: 'bf16'
            },
            network_arguments: {
                network_module: 'networks.lora_anima',
                network_dim: 16,
                network_alpha: 16
            }
        },
        useFallback: true
    };
}

function getDefaultDataset() {
    const templatePath = path.join(TEMPLATES_DIR, 'dataset_template.toml');
    if (fs.existsSync(templatePath)) {
        try {
            return TOML.parse(fs.readFileSync(templatePath, 'utf8'));
        } catch (err) {
            console.error('Dataset template parse error:', err.message);
        }
    }
    return {
        general: { enable_bucket: true },
        datasets: [{ resolution: [1536, 1536], batch_size: 4, caption_extension: '.txt', subsets: [{ image_dir: '', num_repeats: 1, epoch_sample_rate: 1.0 }] }]
    };
}

// Startup validation
(function validateTemplates() {
    const configTemplate = path.join(TEMPLATES_DIR, 'config_template.toml');
    const datasetTemplate = path.join(TEMPLATES_DIR, 'dataset_template.toml');
    [configTemplate, datasetTemplate].forEach(f => {
        if (fs.existsSync(f)) {
            try {
                TOML.parse(fs.readFileSync(f, 'utf8'));
                console.log(`Template validated: ${path.basename(f)}`);
            } catch (err) {
                console.error(`Template error in ${path.basename(f)}: ${err.message}`);
            }
        } else {
            console.warn(`Template not found: ${path.basename(f)}`);
        }
    });
})();

function broadcastLog(jobName, message) {
    const clients = wsClients.get(jobName);
    if (clients) {
        const data = JSON.stringify({ job: jobName, type: 'log', data: message });
        clients.forEach(ws => {
            if (ws.readyState === WebSocket.OPEN) {
                ws.send(data);
            }
        });
    }
}

function broadcastStatus(jobName, status) {
    const clients = wsClients.get(jobName);
    if (clients) {
        const data = JSON.stringify({ job: jobName, type: 'status', data: status });
        clients.forEach(ws => {
            if (ws.readyState === WebSocket.OPEN) {
                ws.send(data);
            }
        });
    }
}

function activeTraining() {
    for (const [name, job] of runningJobs) {
        if (job.type === 'training') return name;
    }
    return null;
}

function trainingQueueStatus() {
    return { active: activeTraining(), pending: [...trainingQueue], lastFailure: lastTrainingFailure };
}

function broadcastTrainingQueue() {
    const message = JSON.stringify({ type: 'training_queue', data: trainingQueueStatus() });
    for (const ws of wss.clients) {
        if (ws.readyState === WebSocket.OPEN) ws.send(message);
    }
}

function advanceTrainingQueue() {
    while (trainingQueue.length && !activeTraining()) {
        const name = trainingQueue.shift();
        try {
            const result = startTrainingJob(name);
            if (result.error) throw new Error(result.error);
        } catch (err) {
            lastTrainingFailure = { name, message: err.message };
            console.error(`[Training queue] ${name}: ${err.message}`);
            broadcastLog(name, `\nERROR: ${err.message}\n`);
        }
    }
    broadcastTrainingQueue();
}

async function finishTrainingJob(name, job, failure) {
    if (job.stopPending) await job.stopPending.catch(() => {});
    if (runningJobs.get(name) !== job) return;
    if (failure) lastTrainingFailure = { name, message: failure };
    runningJobs.delete(name);
    broadcastStatus(name, 'idle');
    advanceTrainingQueue();
}

// Find the most recently modified state folder in a job's output directory
function findLastStateDir(jobPath) {
    const outputDir = path.join(jobPath, 'output');
    if (!fs.existsSync(outputDir)) return null;
    try {
        const entries = fs.readdirSync(outputDir)
            .filter(f => f.endsWith('-state'))
            .map(f => {
                const full = path.join(outputDir, f);
                try {
                    const st = fs.statSync(full);
                    return st.isDirectory() ? { path: full, mtime: st.mtimeMs } : null;
                } catch { return null; }
            })
            .filter(Boolean)
            .sort((a, b) => b.mtime - a.mtime);
        return entries.length > 0 ? entries[0].path : null;
    } catch (err) {
        return null;
    }
}

// Build the full TOML config file for training, merging global model paths + job paths
function buildTrainingConfig(jobName, jobPath) {
    const globalConfig = getGlobalConfig();
    const configPath = path.join(jobPath, 'config.toml');
    const jobConfig = TOML.parse(fs.readFileSync(configPath, 'utf8'));
    delete jobConfig.performance_arguments;
    validateLayerArgs(jobConfig, globalConfig.model_paths?.dit_path);

    const outputDir = path.join(jobPath, 'output');
    const loggingDir = path.join(jobPath, 'logs');
    const datasetConfigPath = path.join(jobPath, 'dataset.toml');
    const samplePromptsPath = path.join(jobPath, 'sample_prompts.txt');

    // Build the merged config
    const merged = {};

    // Resolve architecture from job config
    const arch = getArchForJob(jobConfig);

    // Model arguments from global config, mapped through registry
    merged.model_arguments = buildModelArgs(arch, globalConfig);

    // Dataset arguments
    merged.dataset_arguments = {
        dataset_config: datasetConfigPath,
        cache_latents_to_disk: jobConfig.training_arguments?.cache_latents_to_disk ?? true,
        cache_text_encoder_outputs_to_disk: jobConfig.training_arguments?.cache_text_encoder_outputs_to_disk ?? true
    };

    // Training arguments (remove cache args since they're in dataset_arguments)
    const trainingArgs = { ...jobConfig.training_arguments };
    delete trainingArgs.cache_latents_to_disk;
    delete trainingArgs.cache_text_encoder_outputs_to_disk;
    merged.training_arguments = {
        ...trainingArgs,
        // Match the UI default even for older jobs that omit this field.
        save_precision: trainingArgs.save_precision ?? 'bf16',
        console_log_language: normalizeLogLanguage(globalConfig.ui?.log_language),
        output_dir: outputDir,
        logging_dir: loggingDir,
        save_state: true,
        save_last_n_steps_state: 1,
        save_last_n_epochs_state: 1
    };

    // Move resume from network_args to training_args
    if (jobConfig.network_arguments?.resume) {
        merged.training_arguments.resume = jobConfig.network_arguments.resume;
    }

    // Auto-resume: detect last state if checkbox enabled and no explicit resume set
    if (jobConfig.network_arguments?.auto_resume_last_state && !merged.training_arguments.resume) {
        const lastState = findLastStateDir(jobPath);
        if (lastState) {
            merged.training_arguments.resume = lastState;
            console.log(`[auto-resume] Detected last state: ${lastState}`);
        } else {
            console.log(`[auto-resume] No saved state found in ${outputDir}, starting fresh.`);
        }
    }

    // Add sample prompts if file exists and has content
    if (fs.existsSync(samplePromptsPath)) {
        const prompts = fs.readFileSync(samplePromptsPath, 'utf8').trim();
        if (prompts.length > 0) {
            const ta = jobConfig.training_arguments || {};
            if (ta.sample_every_n_steps || ta.sample_every_n_epochs) {
                merged.sample_arguments = {
                    sample_prompts: samplePromptsPath
                };

                //prefer steps if set, otherwise epochs
                if (ta.sample_every_n_steps) {
                    merged.sample_arguments.sample_every_n_steps = ta.sample_every_n_steps;
                } else {
                    merged.sample_arguments.sample_every_n_epochs = ta.sample_every_n_epochs || 1;
                }
            }
        }
    }

    delete merged.training_arguments.sample_every_n_epochs;
    delete merged.training_arguments.sample_every_n_steps;

    // Convert freeze_llm_adapter flag → llm_adapter_lr: 0 (works for both DDP and TP+SP FFT)
    if (merged.training_arguments.freeze_llm_adapter) {
        merged.training_arguments.llm_adapter_lr = 0;
    }
    delete merged.training_arguments.freeze_llm_adapter;

    // Network arguments
    merged.network_arguments = { ...jobConfig.network_arguments };
    delete merged.network_arguments.resume;
    delete merged.network_arguments.auto_resume_last_state;

    // Anima arguments
    if (jobConfig.anima_arguments) {
        merged.anima_arguments = { ...jobConfig.anima_arguments };
    }

    // Lumina arguments
    if (jobConfig.lumina_arguments) {
        merged.lumina_arguments = { ...jobConfig.lumina_arguments };
    }

    return merged;
}

// --- WebSocket ---

// Heartbeat: terminate dead connections so wss.clients never accumulates stale entries
setInterval(() => {
    wss.clients.forEach(ws => {
        if (ws.isAlive === false) { ws.terminate(); return; }
        ws.isAlive = false;
        ws.ping();
    });
}, 30000);

wss.on('connection', (ws) => {
    ws.isAlive = true;
    ws.on('pong', () => { ws.isAlive = true; });
    ws.subscribedJob = null;
    ws.send(JSON.stringify({ type: 'training_queue', data: trainingQueueStatus() }));

    ws.on('message', (message) => {
        try {
            const msg = JSON.parse(message);
            if (msg.type === 'subscribe' && msg.job) {
                // Unsubscribe from previous
                if (ws.subscribedJob) {
                    const oldClients = wsClients.get(ws.subscribedJob);
                    if (oldClients) oldClients.delete(ws);
                }
                // Subscribe to new
                ws.subscribedJob = msg.job;
                if (!wsClients.has(msg.job)) {
                    wsClients.set(msg.job, new Set());
                }
                wsClients.get(msg.job).add(ws);

                // Send current status
                const isRunning = runningJobs.has(msg.job);
                ws.send(JSON.stringify({
                    job: msg.job,
                    type: 'status',
                    data: isRunning ? 'running' : 'idle'
                }));

                // Send buffered logs
                const jobData = runningJobs.get(msg.job);
                if (jobData && jobData.logBuffer) {
                    ws.send(JSON.stringify({
                        job: msg.job,
                        type: 'log',
                        data: jobData.logBuffer.join('')
                    }));
                }
            }
        } catch (e) {
            // ignore
        }
    });

    ws.on('close', () => {
        if (ws.subscribedJob) {
            const clients = wsClients.get(ws.subscribedJob);
            if (clients) clients.delete(ws);
        }
    });
});

// --- Global Config API ---

app.get('/api/global-config', (req, res) => {
    try {
        res.json(getGlobalConfig());
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.put('/api/global-config', (req, res) => {
    try {
        const body = req.body;
        if (environmentManager.installing()) return res.status(409).json({error:'Wait for environment operation before saving settings'});
        if (body.model_paths) {
            for (const key in body.model_paths) {
                body.model_paths[key] = stripQuotes(body.model_paths[key]);
            }
        }
        body.ui = body.ui || {};
        body.ui.log_language = normalizeLogLanguage(body.ui.log_language);
        body.ui.lbai_targets = LBAI.normalizeTargets(body.ui.lbai_targets);
        const tomlStr = TOML.stringify(body);
        const tmp = GLOBAL_CONFIG_PATH + '.save.tmp';
        fs.writeFileSync(tmp, tomlStr, 'utf8');
        fs.renameSync(tmp, GLOBAL_CONFIG_PATH);
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Background Image API ---

app.post('/api/global/background', (req, res) => {
    try {
        const { image } = req.body;
        if (!image) return res.status(400).json({ error: 'No image data' });

        const base64Data = image.replace(/^data:image\/\w+;base64,/, '');
        const extension = image.split(';')[0].split('/')[1];
        const filename = `bg_${Date.now()}.${extension}`;
        const filePath = path.join(UPLOAD_DIR, filename);

        // Delete old backgrounds
        if (fs.existsSync(UPLOAD_DIR)) {
            fs.readdirSync(UPLOAD_DIR).forEach(file => fs.unlinkSync(path.join(UPLOAD_DIR, file)));
        }

        fs.writeFileSync(filePath, base64Data, 'base64');
        res.json({ success: true, url: `/uploads/${filename}` });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.delete('/api/global/background', (req, res) => {
    try {
        if (fs.existsSync(UPLOAD_DIR)) {
            fs.readdirSync(UPLOAD_DIR).forEach(file => fs.unlinkSync(path.join(UPLOAD_DIR, file)));
        }
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- System API Routes ---

app.get('/api/system/gpus', async (req, res) => {
    const gpus = await getDetectedGPUs();
    res.json(gpus);
});

// --- Job API Routes ---

// List all jobs
app.get('/api/jobs', (req, res) => {
    try {
        if (!fs.existsSync(JOBS_DIR)) return res.json([]);
        const jobs = fs.readdirSync(JOBS_DIR, { withFileTypes: true })
            .filter(d => d.isDirectory())
            .map(d => {
                const configPath = path.join(JOBS_DIR, d.name, 'config.toml');
                const hasConfig = fs.existsSync(configPath);
                let mtime = 0;
                if (hasConfig) {
                    try { mtime = fs.statSync(configPath).mtimeMs; } catch (e) { }
                }
                return {
                    name: d.name,
                    architecture: hasConfig ? getArchForJob(TOML.parse(fs.readFileSync(configPath, 'utf8'))).id : 'anima',
                    hasConfig,
                    running: runningJobs.has(d.name),
                    mtime
                };
            })
            .sort((a, b) => b.mtime - a.mtime);
        res.json(jobs);
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Create new job
app.post('/api/jobs', (req, res) => {
    try {
        const { name, architecture = 'anima' } = req.body;
        if (!['anima', 'krea2', 'moss_image'].includes(architecture)) return res.status(400).json({ error: 'Unsupported new-job architecture' });
        if (!name) return res.status(400).json({ error: 'Name required' });

        const safeName = sanitizeName(name);
        const jobPath = path.join(JOBS_DIR, safeName);

        if (fs.existsSync(jobPath)) {
            return res.status(409).json({ error: 'Job already exists' });
        }

        // Create directory structure
        fs.mkdirSync(jobPath, { recursive: true });
        fs.mkdirSync(path.join(jobPath, 'output'), { recursive: true });
        fs.mkdirSync(path.join(jobPath, 'logs'), { recursive: true });
        fs.mkdirSync(path.join(jobPath, 'samples'), { recursive: true });

        // Copy template configs
        const { config, useFallback } = architecture === 'moss_image' ? { config: Moss.defaults(), useFallback: false } : architecture === 'krea2' ? { config: Krea2.defaults(), useFallback: false } : getDefaultConfig();
        fs.writeFileSync(path.join(jobPath, 'config.toml'), TOML.stringify(config), 'utf8');

        const datasetConfig = architecture === 'moss_image' ? Moss.datasetDefaults() : architecture === 'krea2' ? Krea2.datasetDefaults() : getDefaultDataset();
        fs.writeFileSync(path.join(jobPath, 'dataset.toml'), TOML.stringify(datasetConfig), 'utf8');

        // Copy sample prompts template
        const promptsTemplate = path.join(TEMPLATES_DIR, 'sample_prompts.txt');
        if (architecture === 'moss_image') {
            fs.writeFileSync(path.join(jobPath, 'sample_prompts.txt'), 'A fox walking in the snow. --w 512 --h 512 --s 30 --l 3 --d 0\n', 'utf8');
        } else if (architecture === 'krea2') {
            fs.writeFileSync(path.join(jobPath, 'sample_prompts.txt'), 'A fox walking in the snow. --w 1024 --h 1024 --s 52 --l 3.5 --d 42\n', 'utf8');
        } else if (fs.existsSync(promptsTemplate)) {
            fs.copyFileSync(promptsTemplate, path.join(jobPath, 'sample_prompts.txt'));
        } else {
            fs.writeFileSync(path.join(jobPath, 'sample_prompts.txt'), '', 'utf8');
        }

        res.json({ name: safeName, path: jobPath, useFallback });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Get job config
app.get('/api/jobs/:name', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const configPath = path.join(jobPath, 'config.toml');
        const datasetPath = path.join(jobPath, 'dataset.toml');

        if (!fs.existsSync(configPath)) {
            return res.status(404).json({ error: 'Job not found' });
        }

        const config = TOML.parse(fs.readFileSync(configPath, 'utf8'));
        const dataset = fs.existsSync(datasetPath)
            ? TOML.parse(fs.readFileSync(datasetPath, 'utf8'))
            : getDefaultDataset();

        res.json({ name: req.params.name, config, dataset, architecture: getArchForJob(config).id });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Update job config
app.put('/api/jobs/:name', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        if (!fs.existsSync(jobPath)) {
            return res.status(404).json({ error: 'Job not found' });
        }

        const oldConfig = TOML.parse(fs.readFileSync(path.join(jobPath, 'config.toml'), 'utf8'));
        if (req.body.config) {
            const running = runningJobs.has(sanitizeName(req.params.name));
            const memoryError = memoryTraceUpdateError(oldConfig, req.body.config, running);
            if (memoryError) return res.status(running ? 409 : 400).json({ error: memoryError });
        }
        const arch = getArchForJob(oldConfig).id;
        if (['krea2','moss_image'].includes(arch) && runningJobs.has(sanitizeName(req.params.name))) return res.status(400).json({ error: 'Stop Krea 2 before editing configuration or dataset' });
        if (req.body.config && getArchForJob(req.body.config).id !== arch) return res.status(400).json({ error: 'Create a new job to change architecture' });
        if (arch === 'moss_image') {
            Moss.validate(req.body.config || oldConfig);
            Moss.validateDataset(req.body.dataset || TOML.parse(fs.readFileSync(path.join(jobPath, 'dataset.toml'), 'utf8')));
        }
        if (arch === 'krea2') {
            if (req.body.config) Krea2.validate(req.body.config);
            if (req.body.dataset) Krea2.validateDataset(req.body.dataset);
        }
        if (req.body.config) {
            const config = req.body.config;
            if (arch === 'anima') performanceSettings(config, arch);
            if (!['krea2','moss_image'].includes(arch)) validateLayerArgs(config, getGlobalConfig().model_paths?.dit_path);
            const na = config.network_arguments;
            if (na) {
                if (na.resume)          na.resume          = stripQuotes(na.resume);
                if (na.network_weights) na.network_weights = stripQuotes(na.network_weights);
            }
            fs.writeFileSync(path.join(jobPath, 'config.toml'), TOML.stringify(config), 'utf8');
        }
        if (req.body.dataset) {
            fs.writeFileSync(path.join(jobPath, 'dataset.toml'), TOML.stringify(req.body.dataset), 'utf8');
        }

        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Delete job
app.delete('/api/jobs/:name', (req, res) => {
    try {
        const name = sanitizeName(req.params.name);
        const jobPath = getJobPath(name);
        if (runningJobs.has(name)) {
            return res.status(400).json({ error: 'Stop job before deleting' });
        }
        if (trainingQueue.includes(name)) {
            return res.status(409).json({ error: '任务正在训练队列中' });
        }
        if (fs.existsSync(jobPath)) {
            fs.rmSync(jobPath, { recursive: true });
        }
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Clone job
app.post('/api/jobs/:name/clone', (req, res) => {
    let targetName, createdPath;
    try {
        const sourceName = sanitizeName(req.params.name);
        const sourcePath = getJobPath(sourceName);

        if (!fs.existsSync(sourcePath)) {
            return res.status(404).json({ error: 'Source job not found' });
        }

        targetName = req.body.newName ? sanitizeName(req.body.newName) : null;

        // Auto-generate name if not provided
        if (!targetName) {
            targetName = `${sourceName}_copy`;
            let counter = 1;
            while (fs.existsSync(getJobPath(targetName))) {
                counter++;
                targetName = `${sourceName}_copy_${counter}`;
            }
        }

        const targetPath = getJobPath(targetName);
        if (fs.existsSync(targetPath)) {
            return res.status(409).json({ error: `Job "${targetName}" already exists` });
        }

        fs.mkdirSync(targetPath);
        createdPath = targetPath;
        fs.mkdirSync(path.join(targetPath, 'output'), { recursive: true });
        fs.mkdirSync(path.join(targetPath, 'logs'), { recursive: true });
        fs.mkdirSync(path.join(targetPath, 'samples'), { recursive: true });

        // Copy config files
        ['dataset.toml', 'sample_prompts.txt'].forEach(file => {
            const src = path.join(sourcePath, file);
            if (fs.existsSync(src)) {
                fs.copyFileSync(src, path.join(targetPath, file));
            }
        });

        // Handle config.toml special case: update output_name
        const configSrc = path.join(sourcePath, 'config.toml');
        if (fs.existsSync(configSrc)) {
            let config = TOML.parse(fs.readFileSync(configSrc, 'utf8'));

            // Sync output_name with new job name
            if (!config.training_arguments) config.training_arguments = {};
            config.training_arguments.output_name = targetName;

            fs.writeFileSync(path.join(targetPath, 'config.toml'), TOML.stringify(config), 'utf8');
        }

        annotationService.cloneProjectSettings(sourceName, targetName);
    } catch (err) {
        if (createdPath) {
            try {
                const resolvedPath = fs.realpathSync(createdPath);
                if (path.dirname(resolvedPath) === fs.realpathSync(JOBS_DIR)) {
                    fs.rmSync(resolvedPath, { recursive: true, force: true });
                }
            } catch (cleanupError) {
                console.error('Failed to clean up incomplete job clone:', cleanupError);
            }
        }
        return res.status(err.code === 'EEXIST' && !createdPath ? 409 : 500).json({ error: err.message });
    }
    res.json({ success: true, name: targetName });
});

// --- Prompts API ---

app.get('/api/jobs/:name/prompts', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const promptsPath = path.join(jobPath, 'sample_prompts.txt');
        if (!fs.existsSync(promptsPath)) {
            return res.json({ prompts: [] });
        }
        const text = fs.readFileSync(promptsPath, 'utf8').trim();
        const prompts = text ? text.split('\n').map(l => l.trim()).filter(l => l.length > 0) : [];
        res.json({ prompts });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.put('/api/jobs/:name/prompts', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const promptsPath = path.join(jobPath, 'sample_prompts.txt');
        const prompts = req.body.prompts || [];
        fs.writeFileSync(promptsPath, prompts.join('\n') + (prompts.length ? '\n' : ''), 'utf8');
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

let persistentGenProcess = null; // { process, port, jobName }
const GEN_SERVER_PORT = 5000; // Fixed port for now

// Kill all running jobs when the Node server itself exits
function killAllJobs() {
    for (const [, job] of runningJobs) {
        if (job.pid) {
            try {
                if (process.platform === 'win32') {
                    execFileSync('taskkill', ['/PID', String(job.pid), '/F', '/T'], {
                        stdio: 'ignore',
                        windowsHide: true
                    });
                } else {
                    try { process.kill(-job.pid, 'SIGKILL'); } catch (_) {
                        try { process.kill(job.pid, 'SIGKILL'); } catch (__) {}
                    }
                }
            } catch (_) {}
        }
    }
    if (persistentGenProcess && persistentGenProcess.process) {
        const pid = persistentGenProcess.process.pid;
        try {
            if (process.platform === 'win32') {
                execFileSync('taskkill', ['/PID', String(pid), '/F', '/T'], {
                    stdio: 'ignore',
                    windowsHide: true
                });
            } else {
                try { process.kill(-pid, 'SIGKILL'); } catch (_) {
                    try { process.kill(pid, 'SIGKILL'); } catch (__) {}
                }
            }
        } catch (_) {}
    }
}

for (const sig of ['exit', 'SIGINT', 'SIGTERM']) {
    process.on(sig, () => {
        killAllJobs();
        if (sig === 'exit') clientPortalService.forceCloseSync();
        else clientPortalService.stop().finally(() => process.exit(0));
    });
}

// Cross-platform process killer.
const { killProcess } = require('./lib/process-killer');

// --- Cross-platform venv/spawn helpers ---

const isWindows = process.platform === 'win32';
// WSL2: platform is 'linux' but explorer.exe is available via Windows interop
const isWSL = process.platform === 'linux' && !!process.env.WSL_DISTRO_NAME;

// Open a file path or URL in the system file manager / browser
function openNative(target, isUrl = false) {
    if (isWindows) {
        spawn('explorer', [target]);
    } else if (isWSL) {
        let winTarget;
        if (isUrl) {
            winTarget = target;
        } else if (/^[A-Za-z]:[\\\/]/.test(target)) {
            // Already a Windows-style path (e.g. C:\foo), pass directly to explorer
            winTarget = target;
        } else {
            // Linux path -> convert to Windows UNC path via wslpath
            winTarget = require('child_process').execSync(`wslpath -w "${target}"`).toString().trim();
        }
        spawn('explorer.exe', [winTarget]);
    } else if (process.platform === 'darwin') {
        spawn('open', [target]);
    } else {
        spawn('xdg-open', [target]);
    }
}

// Convert a Windows-style path to a WSL /mnt/... path when running under WSL
function toNativePath(p) {
    if (!isWSL || typeof p !== 'string' || p.trim() === '') return p;
    return p.replace(/^([A-Za-z]):[\\\/]/, (_, d) => `/mnt/${d.toLowerCase()}/`)
             .replace(/\\/g, '/');
}

// Recursively convert all string values in an object/array
function convertPathsInObject(obj) {
    if (typeof obj === 'string') return toNativePath(obj);
    if (Array.isArray(obj)) return obj.map(convertPathsInObject);
    if (obj && typeof obj === 'object') {
        const out = {};
        for (const k of Object.keys(obj)) out[k] = convertPathsInObject(obj[k]);
        return out;
    }
    return obj;
}

function getVenvPaths(venvPath) {
    if (isWindows) {
        return {
            activate: path.join(venvPath, 'Scripts', 'Activate.ps1'),
            accelerate: path.join(venvPath, 'Scripts', 'accelerate.exe'),
            python: path.join(venvPath, 'Scripts', 'python.exe'),
        };
    } else {
        return {
            activate: path.join(venvPath, 'bin', 'activate'),
            accelerate: path.join(venvPath, 'bin', 'accelerate'),
            python: path.join(venvPath, 'bin', 'python'),
        };
    }
}

function buildEnvVar(name, value) {
    return isWindows ? `$env:${name}='${value}';` : `export ${name}='${value}';`;
}

function hasNetworkArg(config, key, truthyOnly = true) {
    const args = config?.network_arguments?.network_args;
    if (!Array.isArray(args)) return false;
    for (const raw of args) {
        const tok = String(raw).trim();
        if (!tok) continue;
        const eq = tok.indexOf('=');
        const argKey = (eq >= 0 ? tok.slice(0, eq) : tok).trim();
        if (argKey !== key) continue;
        if (!truthyOnly) return true;
        const val = eq >= 0 ? tok.slice(eq + 1).trim().toLowerCase() : 'true';
        return ['1', 'true', 'yes', 'y', 'on'].includes(val);
    }
    return false;
}

// Returns { gpuEnv, accelerateFlags, tpTrainCmd } or { error }
function buildLaunchConfig(gpuIds, mergedConfig, mergedConfigPath, jobArch) {
    const ta = mergedConfig.training_arguments || {};
    const mixedPrec = ta.mixed_precision || 'bf16';
    const mode = ta.multigpu_mode || (ta.deepspeed ? 'deepspeed' : (ta.use_fsdp ? 'fsdp' : 'ddp'));
    if (ta.use_muon) {
        if (jobArch.scripts.train !== 'anima_train.py' || mergedConfig.network_arguments?.network_module) {
            return { error: 'Muon 仅支持 Anima 全量微调。' };
        }
        if (mode !== 'ddp' || ta.deepspeed || ta.use_fsdp || gpuIds?.split(',').filter(id => id.trim()).length > 1) {
            return { error: 'Muon 仅支持单 GPU，请选择一张显卡并使用单进程模式。' };
        }
        if (ta.blockwise_fused_optimizers || ta.fused_backward_pass) {
            return { error: '启用 Muon 时请关闭分块融合优化器和融合反向传播。' };
        }
    }

    let gpuEnv = '';
    let accelerateFlags = '';
    let tpTrainCmd = null;
    const useDora = hasNetworkArg(mergedConfig, 'use_dora');
    if (useDora) {
        const netModule = mergedConfig.network_arguments?.network_module || '';
        if (netModule !== 'networks.lora_anima' && netModule !== 'networks.lokr') {
            return { error: 'DoRA/DoKr is only supported with networks.lora_anima or networks.lokr.' };
        }
        if (mode !== 'ddp') {
            return { error: 'DoRA/DoKr is single-GPU only. Use the DDP/single-process mode.' };
        }
    }

    if (gpuIds) {
        if (!/^[\d\s,]+$/.test(gpuIds))
            return { error: `Invalid GPU IDs format: "${gpuIds}". Use numbers separated by commas (e.g. "0,1").` };

        const validIds = gpuIds.split(',').map(s => s.trim()).filter(Boolean);
        if (validIds.some(id => isNaN(parseInt(id))))
            return { error: 'GPU IDs must be valid numbers.' };

        if (useDora) {
            if (validIds.length > 1) {
                return { error: 'DoRA/DoKr is single-GPU only. Select one GPU and use the DDP/single-process mode.' };
            }
        }

        gpuEnv = buildEnvVar('CUDA_VISIBLE_DEVICES', validIds.join(','));

        if (validIds.length > 1) {
            if (mode === 'tp_sp') {
                const hasNet = !!(mergedConfig.network_arguments?.network_module);
                // LoHa/LoKr explicitly NotImplementedError on TP/SP today (see networks/loha.py
                // and networks/lokr.py _is_tp_active guard) - fail fast at launch instead of
                // crashing deep in create_network.
                const netModule = mergedConfig.network_arguments?.network_module || '';
                if (netModule === 'networks.loha' || netModule === 'networks.lokr') {
                    return { error: `${netModule} does not support TP/SP yet (single-GPU only). Use networks.lora_anima for multi-GPU TP/SP, or switch parallelism mode to DDP/FSDP.` };
                }
                const tpScript = hasNet
                    ? jobArch.scripts?.train_network_tp_sp
                    : jobArch.scripts?.train_tp_sp;
                if (!tpScript) {
                    const modeLabel = hasNet ? 'LoRA TP/SP' : 'Full Finetune TP/SP';
                    return { error: `${modeLabel} is not supported for the "${jobArch.id || 'current'}" architecture.` };
                }
                const n = validIds.length;
                const target = path.join(ROOT_DIR, tpScript);
                // Validate tp_backend against whitelist
                const allowedBackends = ['nccl', 'cuda_direct', 'gloo', 'mpi'];
                const rawBackend = ta.tp_backend || (isWindows ? 'gloo' : 'nccl');
                const tpBackend = allowedBackends.includes(rawBackend) ? rawBackend : (isWindows ? 'gloo' : 'nccl');
                tpTrainCmd = `python -m torch.distributed.run --nproc_per_node=${n} --master_addr 127.0.0.1 --master_port 29500 "${target}" --tp_degree ${n} --tp_backend ${tpBackend} --sequence_parallel --config_file="${mergedConfigPath}"`;

            } else if (mode === 'fsdp2') {
                const reshard = ta.fsdp2_reshard_after_forward ?? true;
                accelerateFlags = `--use_fsdp --fsdp_version 2 --num_processes ${validIds.length} --mixed_precision ${mixedPrec}`;
                accelerateFlags += ` --fsdp_reshard_after_forward ${reshard ? 'true' : 'false'}`;
                if (ta.fsdp2_cpu_ram_efficient_loading)  accelerateFlags += ` --fsdp_sync_module_states true --fsdp_cpu_ram_efficient_loading true`;
                if (ta.fsdp2_offload_params)             accelerateFlags += ` --fsdp_offload_params true`;
                if (ta.fsdp2_activation_checkpointing)   accelerateFlags += ` --fsdp_activation_checkpointing true`;
                if (ta.fsdp2_auto_wrap_policy && ta.fsdp2_auto_wrap_policy !== 'NO_WRAP') {
                    accelerateFlags += ` --fsdp_auto_wrap_policy ${ta.fsdp2_auto_wrap_policy}`;
                    if (ta.fsdp2_auto_wrap_policy === 'SIZE_BASED_WRAP' && ta.fsdp2_min_num_params)
                        accelerateFlags += ` --fsdp_min_num_params ${ta.fsdp2_min_num_params}`;
                    if (ta.fsdp2_auto_wrap_policy === 'TRANSFORMER_BASED_WRAP') {
                        const cls = (ta.fsdp2_transformer_layer_cls_to_wrap || '').trim() || (jobArch.fsdp_transformer_cls || '');
                        if (cls) accelerateFlags += ` --fsdp_transformer_layer_cls_to_wrap "${cls}"`;
                    }
                }

            } else if (mode === 'fsdp') {
                accelerateFlags = `--use_fsdp --fsdp_version 1 --num_processes ${validIds.length} --mixed_precision ${mixedPrec}`;
                accelerateFlags += ` --fsdp_sharding_strategy ${ta.fsdp_sharding_strategy || 1}`;
                // sync_module_states must accompany cpu_ram_efficient_loading
                if (ta.fsdp_cpu_ram_efficient_loading)   accelerateFlags += ` --fsdp_sync_module_states true --fsdp_cpu_ram_efficient_loading true`;
                if (ta.fsdp_offload_params)              accelerateFlags += ` --fsdp_offload_params true`;
                if (ta.fsdp_reshard_after_forward)       accelerateFlags += ` --fsdp_reshard_after_forward true`;
                if (ta.fsdp_activation_checkpointing)    accelerateFlags += ` --fsdp_activation_checkpointing true`;
                if (ta.fsdp_backward_prefetch)           accelerateFlags += ` --fsdp_backward_prefetch ${ta.fsdp_backward_prefetch}`;
                if (ta.fsdp_forward_prefetch)            accelerateFlags += ` --fsdp_forward_prefetch true`;
                if (ta.fsdp_use_orig_params === false)   accelerateFlags += ` --fsdp_use_orig_params false`;
                if (ta.fsdp_min_num_params)              accelerateFlags += ` --fsdp_min_num_params ${ta.fsdp_min_num_params}`;
                if (ta.fsdp_auto_wrap_policy) {
                    accelerateFlags += ` --fsdp_auto_wrap_policy ${ta.fsdp_auto_wrap_policy}`;
                    if (ta.fsdp_auto_wrap_policy === 'TRANSFORMER_BASED_WRAP') {
                        const cls = (ta.fsdp_transformer_layer_cls_to_wrap || '').trim() || (jobArch.fsdp_transformer_cls || '');
                        if (cls) accelerateFlags += ` --fsdp_transformer_layer_cls_to_wrap "${cls}"`;
                    }
                }

            } else if (mode === 'deepspeed') {
                accelerateFlags = `--use_deepspeed --num_processes ${validIds.length} --mixed_precision ${mixedPrec}`;
                const zeroStage = Number.isFinite(Number(ta.zero_stage)) ? Number(ta.zero_stage) : 2;
                accelerateFlags += ` --zero_stage ${zeroStage}`;
                if (ta.offload_optimizer_device) {
                    accelerateFlags += ` --offload_optimizer_device ${ta.offload_optimizer_device}`;
                }
                if (ta.offload_optimizer_device === 'nvme' && ta.offload_optimizer_nvme_path) {
                    accelerateFlags += ` --offload_optimizer_nvme_path "${ta.offload_optimizer_nvme_path}"`;
                }
                if (ta.offload_param_device) {
                    accelerateFlags += ` --offload_param_device ${ta.offload_param_device}`;
                }
                if (ta.offload_param_device === 'nvme' && ta.offload_param_nvme_path) {
                    accelerateFlags += ` --offload_param_nvme_path "${ta.offload_param_nvme_path}"`;
                }
                if (ta.zero3_init_flag) {
                    accelerateFlags += ' --zero3_init_flag true';
                }
                if (ta.zero3_save_16bit_model) {
                    accelerateFlags += ' --zero3_save_16bit_model true';
                }

            } else {
                accelerateFlags = `--multi_gpu --num_processes ${validIds.length} --mixed_precision ${mixedPrec}`;
            }
        } else {
            accelerateFlags = `--mixed_precision ${mixedPrec}`;
        }
    }

    if (ta.torch_compile && mode !== 'tp_sp' && mode !== 'fsdp2')
        accelerateFlags += ' --dynamo_backend inductor';

    return { gpuEnv, accelerateFlags, tpTrainCmd };
}

function buildShellScript(activatePath, envVars, command) {
    if (isWindows) {
        return `& "${activatePath}";\n${envVars}\n${command}`;
    } else {
        return `source "${activatePath}"\n${envVars}\n${command}`;
    }
}

function spawnShell(script, cwd, extraEnv) {
    const env = extraEnv ? { ...process.env, ...extraEnv } : process.env;
    if (isWindows) {
        return spawn('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', script], {
            cwd, env,
            stdio: ['pipe', 'pipe', 'pipe']
        });
    } else {
        return spawn('bash', ['-c', script], {
            cwd, env,
            stdio: ['pipe', 'pipe', 'pipe'],
            detached: true
        });
    }
}

function killPersistentGen() {
    if (persistentGenProcess) {
        console.log(`Stop persistent gen server (PID: ${persistentGenProcess.process.pid})`);
        try {
            // Try graceful stop via API first
            fetch(`http://localhost:${persistentGenProcess.port}/stop`, { method: 'POST' }).catch(() => { });

            // Force kill after short delay
            setTimeout(() => {
                if (persistentGenProcess && persistentGenProcess.process) {
                    killProcess(persistentGenProcess.process.pid);
                    persistentGenProcess = null;
                }
            }, 1000);
        } catch (e) {
            persistentGenProcess = null;
        }
    }
}

app.post('/api/jobs/:name/unload', (req, res) => {
    try {
        if (persistentGenProcess) {
            killPersistentGen();
            res.json({ success: true, message: "Model unloaded" });
        } else {
            res.json({ success: true, message: "No model loaded" });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/train/stop', async (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const job = runningJobs.get(jobName);

        if (!job) {
            return res.status(400).json({ error: 'Job not running' });
        }

        if (job.type === 'training') {
            if (!job.stopPending) {
                job.phase = 'stopping';
                broadcastStatus(jobName, 'stopping');
                job.stopPending = job.krea2 || job.moss ? job.stop() : killProcess(job.pid, 8000);
            }
            await job.stopPending;
            return res.json({ success: true });
        }
        if (job.krea2 || job.moss) {
            await job.stop();
            return res.json({ success: true });
        }
        runningJobs.delete(jobName);
        broadcastStatus(jobName, 'stopping');

        if (job.pid) {
            killProcess(job.pid, 8000).catch(() => {});
        }

        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/tensorboard/stop', async (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const tb = tbProcesses.get(jobName);

        if (!tb) {
            return res.json({ success: true, message: 'Not running' });
        }

        if (tb.pid) {
            await killProcess(tb.pid);
        }

        tbProcesses.delete(jobName);
        res.json({ success: true });

    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});


app.get('/api/jobs/:name/resume-options', async (req, res) => {
    try {
        res.json(await kreaBackend.resumeOptions(getJobPath(req.params.name)));
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.get('/api/jobs/:name/checkpoints', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const outputDir = path.join(jobPath, 'output');
        if (!fs.existsSync(outputDir)) return res.json([]);

        const files = fs.readdirSync(outputDir)
            .filter(f => f.endsWith('.safetensors'))
            .map(f => {
                const stat = fs.statSync(path.join(outputDir, f));
                return { name: f, path: path.join(outputDir, f), mtime: stat.mtimeMs };
            })
            .sort((a, b) => b.mtime - a.mtime);

        res.json(files);
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/generate', async (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        if (trainingQueue.includes(jobName)) return res.status(409).json({ error: '任务正在训练队列中' });
        if (runningJobs.has(jobName)) {
            return res.status(400).json({ error: 'Job is running. Stop it first.' });
        }

        const jobPath = getJobPath(jobName);
        const configPath = path.join(jobPath, 'config.toml');

        if (!fs.existsSync(configPath)) {
            return res.status(404).json({ error: 'Job not found' });
        }

        const rawJob = TOML.parse(fs.readFileSync(configPath, 'utf8'));
        if (getArchForJob(rawJob).id === 'moss_image') {
            if (runningJobs.size || persistentGenProcess) return res.status(400).json({ error: 'GPU busy; stop other training/generation and unload the persistent model before starting MOSS' });
            const prepared = mossBackend.prepareGeneration(rawJob, jobPath, getGlobalConfig(), req.body, toNativePath);
            startMossPipeline(jobName, jobPath, prepared, 'generation');
            return res.json({ success: true, phase: 'preparing' });
        }
        if ([...runningJobs.values()].some(j => j.moss)) return res.status(400).json({ error: 'A MOSS operation owns the GPU; stop it first' });
        if (getArchForJob(rawJob).id === 'krea2') {
            if ([...runningJobs.values()].some(j => j.krea2)) return res.status(400).json({ error: 'Another Krea 2 operation is running' });
            if (persistentGenProcess) killPersistentGen();
            const prepared = kreaBackend.prepareGeneration(rawJob, jobPath, getGlobalConfig(), req.body, toNativePath);
            startKreaPipeline(jobName, jobPath, prepared, 'generation');
            return res.json({ success: true, phase: 'preparing' });
        }
        // Merged config for paths/args
        const mergedConfig = buildTrainingConfig(jobName, jobPath);

        const outputDir = path.join(jobPath, 'output');
        const promptsPath = path.join(jobPath, 'sample_prompts.txt');

        if (!fs.existsSync(promptsPath) || fs.readFileSync(promptsPath, 'utf8').trim().length === 0) {
            return res.status(400).json({ error: 'No sample prompts found. Add prompts in the Prompts tab.' });
        }

        const globalConfig = getGlobalConfig();
        const venvPath = animaLuminaEnvironmentPath(ROOT_DIR, globalConfig, toNativePath);
        const venv = getVenvPaths(venvPath);

        // Resolve architecture from job config
        const genArch = getArchForJob(mergedConfig);
        const genScript = path.join(ROOT_DIR, genArch.scripts.generate);

        // Extract args
        const mArgs = mergedConfig.model_arguments;
        const tArgs = mergedConfig.training_arguments;
        const archSection = mergedConfig[genArch.training_section] || {};

        // Read config to check for GPU IDs - prefer gen-specific GPU selection
        let gpuEnv = '';
        const genGpuIds = req.body.gen_gpu_ids || '';
        const rawConfig = TOML.parse(fs.readFileSync(configPath, 'utf8'));
        const configGpuIds = rawConfig.gpu_ids ? rawConfig.gpu_ids.toString().trim() : '';

        const currentGpuIdsRaw = genGpuIds || configGpuIds;
        const genGpuIdsNormalized = currentGpuIdsRaw.split(',').map(s => s.trim()).filter(s => s.length > 0).sort().join(',');

        if (genGpuIdsNormalized) {
            if (/^[\d\s,]+$/.test(genGpuIdsNormalized)) {
                gpuEnv = buildEnvVar('CUDA_VISIBLE_DEVICES', genGpuIdsNormalized);
                console.log(`[Gen] Using GPU isolation: ${gpuEnv}`);
            }
        }

        // Build model path args from registry
        const args = [];
        for (const [configKey, pathDef] of Object.entries(genArch.global_paths)) {
            const val = mArgs[pathDef.cli_flag] || '';
            args.push(`--${pathDef.cli_flag}="${val}"`);
        }

        // Add common args
        args.push(
            `--sample_prompts="${promptsPath}"`,
            `--output_dir="${outputDir}"`,
            `--output_name="${tArgs.output_name || 'baseline'}"`,
            `--mixed_precision="${tArgs.mixed_precision || 'bf16'}"`,
            `--seed=${tArgs.seed || 42}`
        );

        // Add architecture-specific gen params from registry defaults + job overrides
        for (const [paramKey, paramDef] of Object.entries(genArch.gen_params || {})) {
            const val = req.body[paramKey] ?? archSection[paramKey] ?? paramDef.default;
            if (paramDef.type === 'text') {
                if (val) args.push(`--${paramDef.cli_flag}="${val}"`);
            } else {
                args.push(`--${paramDef.cli_flag}=${val}`);
            }
        }

        // Attention support
        if (req.body.flash_attn) {
            args.push('--flash_attn');
        } else if (req.body.sage_attn) {
            args.push('--sage_attn');
        }

        // Multi-GPU model sharding support
        const genGpuCount = genGpuIdsNormalized ? genGpuIdsNormalized.split(',').length : 0;
        let genAccelerateFlags = '';
        if (genGpuCount > 1) {
            const multiGpuMode = req.body.gen_multi_gpu_mode || 'parallel_cfg';
            args.push(`--device_map=${multiGpuMode}`);
            // Force single process -> both modes run one process across all GPUs
            genAccelerateFlags = '--num_processes 1';
        }

        // LoRA support
        if (req.body.network_weights) {
            const nw = stripQuotes(req.body.network_weights);
            args.push(`--network_weights="${nw}"`);
            args.push(`--network_mul=${req.body.network_mul || 1.0}`);
        }

        const keepLoaded = req.body.keep_loaded === true;

        // Ensure logs dir exists
        const logsDir = path.join(jobPath, 'logs');
        if (!fs.existsSync(logsDir)) fs.mkdirSync(logsDir, { recursive: true });

        // Logic for Persistent vs One-Shot
        if (keepLoaded) {
            const multiGpuMode = req.body.gen_multi_gpu_mode || 'parallel_cfg';
            const flashAttn = req.body.flash_attn || false;

            if (persistentGenProcess && (
                persistentGenProcess.jobName !== jobName ||
                persistentGenProcess.gpuIds !== genGpuIdsNormalized ||
                persistentGenProcess.multiGpuMode !== multiGpuMode
            )) {
                console.log("Configuration changed, restarting persistent server...");
                killPersistentGen();
            }

            if (!persistentGenProcess) {
                const port = await findAvailablePort(GEN_SERVER_PORT);
                args.push(`--server_port=${port}`);

                const envVars = [
                    buildEnvVar('PYTHONIOENCODING', 'utf-8'),
                    buildEnvVar('LOG_LEVEL', 'DEBUG'),
                    gpuEnv
                ].filter(Boolean).join('\n');
                const launchCmd = `python -m accelerate.commands.launch --num_cpu_threads_per_process 1 ${genAccelerateFlags} "${genScript}" ${args.join(' ')}`;
                const script = buildShellScript(venv.activate, envVars, launchCmd);

                console.log("Starting persistent generation server...");
                const proc = spawnShell(script, ROOT_DIR);

                persistentGenProcess = {
                    process: proc, port, jobName,
                    gpuIds: genGpuIdsNormalized,
                    multiGpuMode: multiGpuMode,
                    flashAttn: req.body.flash_attn || false,
                    sageAttn: req.body.sage_attn || false
                };

                // Stream output
                const logFileName = `gen_server_${new Date().toISOString().replace(/[:.]/g, '-')}.log`;
                const logStream = fs.createWriteStream(path.join(logsDir, logFileName), { flags: 'a' });

                const appendLog = (data) => {
                    const text = data.toString();
                    logStream.write(text);
                    broadcastLog(jobName, text);
                };
                proc.stdout.on('data', appendLog);
                proc.stderr.on('data', appendLog);

                proc.on('close', (code) => {
                    console.log(`Persistent server exited with code ${code}`);
                    if (persistentGenProcess && persistentGenProcess.process === proc) {
                        persistentGenProcess = null;
                    }
                });

                // Wait for server to be ready (ping loop)
                let attempts = 0;
                while (attempts < 60) { // 60s timeout
                    await new Promise(r => setTimeout(r, 1000));
                    try {
                        const ping = await fetch(`http://localhost:${port}/ping`);
                        if (ping.ok) break;
                    } catch (e) { }
                    attempts++;
                }
                if (attempts >= 60) {
                    killPersistentGen();
                    return res.status(500).json({ error: "Failed to start persistent generation server (timeout)" });
                }
            }

            // Send generation request
            const payload = {
                sample_prompts: promptsPath,
                network_weights: req.body.network_weights ? stripQuotes(req.body.network_weights) : null,
                network_mul: req.body.network_mul || 1.0,
                flash_attn: req.body.flash_attn || false,
                sage_attn: req.body.sage_attn || false
            };

            const response = await fetch(`http://localhost:${persistentGenProcess.port}/generate`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const result = await response.json();

            if (!result.success) throw new Error(result.error);

            res.json({ success: true, message: "Generation completed (Server kept running)" });
            return;

        } else {
            // One-shot mode requested
            if (persistentGenProcess) {
                killPersistentGen();
            }

            // Standard One-Shot Logic
            const oneShotEnvVars = [
                buildEnvVar('PYTHONIOENCODING', 'utf-8'),
                gpuEnv
            ].filter(Boolean).join('\n');
            const oneShotCmd = `python -m accelerate.commands.launch --num_cpu_threads_per_process 1 ${genAccelerateFlags} "${genScript}" ${args.join(' ')}`;
            const oneShotScript = buildShellScript(venv.activate, oneShotEnvVars, oneShotCmd);

            const oneShotProc = spawnShell(oneShotScript, ROOT_DIR);

            // Write logs to file
            const oneShotLogFileName = `gen_${new Date().toISOString().replace(/[:.]/g, '-')}.log`;
            const oneShotLogStream = fs.createWriteStream(path.join(logsDir, oneShotLogFileName), { flags: 'a' });

            const oneShotAppendLog = (data) => {
                const text = data.toString();
                oneShotLogStream.write(text);
                broadcastLog(jobName, text);
            };

            oneShotProc.stdout.on('data', oneShotAppendLog);
            oneShotProc.stderr.on('data', oneShotAppendLog);

            // Prevent crashes on stream errors
            oneShotProc.stdout.on('error', (err) => console.error(`[Gen/stdout] ${err.message}`));
            oneShotProc.stderr.on('error', (err) => console.error(`[Gen/stderr] ${err.message}`));
            oneShotLogStream.on('error', (err) => console.error(`[Gen/LogFile] ${err.message}`));

            oneShotProc.on('close', (code) => {
                const msg = `\n--- Generation finished (exit code: ${code}) ---\n`;
                oneShotLogStream.write(msg);
                oneShotLogStream.end();
                broadcastLog(jobName, msg);
                runningJobs.delete(jobName);
                broadcastStatus(jobName, 'idle');
            });

            runningJobs.set(jobName, {
                process: oneShotProc,
                pid: oneShotProc.pid,
                startTime: Date.now(),
                type: 'generation',
                gpuIds: currentGpuIdsRaw
            });

            broadcastStatus(jobName, 'generating');
            res.json({ success: true, pid: oneShotProc.pid });


        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

const kreaOutcomes = new Map();
const perfMonitor = require('./lib/perf/monitor').install(app, JOBS_DIR, sanitizeName, wsClients);
function startKreaPipeline(jobName, jobPath, prepared, type) {
    const logsDir = path.join(jobPath, 'logs');
    fs.mkdirSync(logsDir, { recursive: true });
    fs.mkdirSync(path.join(jobPath, 'output'), { recursive: true });
    fs.mkdirSync(path.join(jobPath, 'samples'), { recursive: true });
    const logStream = fs.createWriteStream(path.join(logsDir, `krea2_${Date.now()}.log`));
    logStream.on('error', err => console.error('Krea 2 log:', err.message));
    const monitoring = perfMonitor.start(jobName, type, prepared);
    const job = kreaBackend.pipeline(prepared, {
        onLog: text => {
            if (monitoring && /CUDA out of memory|CUDA error: out of memory|torch\.OutOfMemoryError/i.test(text))
                monitoring.add({type:'oom',tsMs:Date.now()});
            job.logBuffer.push(text); if (job.logBuffer.length > 5000) job.logBuffer.shift();
            logStream.write(text); broadcastLog(jobName, text);
        },
        onPhase: phase => {
            if (!['completed','failed','stopped'].includes(phase)) monitoring?.add({type:'stage',phase,tsMs:Date.now()});
            broadcastLog(jobName, `[Krea 2 phase] ${phase}\n`);
            if (!['completed', 'failed', 'stopped'].includes(phase)) broadcastStatus(jobName, 'running');
        },
        onDone: (outcome, error) => {
            perfMonitor.finish(monitoring, outcome);
            logStream.end();
            kreaOutcomes.set(jobName, outcome);
            if (type === 'training') void finishTrainingJob(jobName, job, outcome === 'failed' ? error?.message : null);
            else {
                runningJobs.delete(jobName);
                broadcastStatus(jobName, 'idle');
            }
        },
        kill: proc => killProcess(proc.pid, 8000),
    });
    job.type = type;
    kreaOutcomes.delete(jobName);
    runningJobs.set(jobName, job);
    job.start().catch(err => console.error('Krea 2 pipeline:', err));
}
function startMossPipeline(jobName, jobPath, prepared, type) {
    const logsDir = path.join(jobPath, 'logs');
    fs.mkdirSync(logsDir, { recursive: true });
    const stream = fs.createWriteStream(path.join(logsDir, `moss_${Date.now()}.log`));
    stream.on('error', err => console.error('MOSS log:', err.message));
    const monitoring = perfMonitor.start(jobName, type, prepared);
    const job = mossBackend.pipeline(prepared, {
        onLog: text => { job.logBuffer.push(text); if (job.logBuffer.length > 5000) job.logBuffer.shift(); stream.write(text); broadcastLog(jobName, text); },
        onPhase: phase => {
            if (!['completed', 'failed', 'stopped'].includes(phase)) broadcastStatus(jobName, 'running');
        },
        onDone: (outcome, error) => {
            perfMonitor.finish(monitoring, outcome);
            stream.end();
            kreaOutcomes.set(jobName, outcome);
            if (type === 'training') void finishTrainingJob(jobName, job, outcome === 'failed' ? error?.message : null);
            else {
                runningJobs.delete(jobName);
                broadcastStatus(jobName, 'idle');
            }
        },
        kill: proc => killProcess(proc.pid, 8000),
    });
    job.type = type; kreaOutcomes.delete(jobName); runningJobs.set(jobName, job);
    job.start().catch(err => console.error('MOSS pipeline:', err));
}
// --- Training Control ---

app.get('/api/training-queue', (req, res) => res.json(trainingQueueStatus()));

app.post('/api/jobs/:name/train/start', (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        if (trainingQueue.includes(jobName)) return res.json({ success: true, queued: true });
        if (runningJobs.has(jobName)) return res.status(400).json({ error: 'Job already running' });
        if (!fs.existsSync(path.join(getJobPath(jobName), 'config.toml'))) {
            return res.status(404).json({ error: 'Job not found' });
        }
        if (activeTraining()) {
            trainingQueue.push(jobName);
            broadcastTrainingQueue();
            return res.status(202).json({ success: true, queued: true });
        }
        const result = startTrainingJob(jobName);
        if (result.error) return res.status(result.status).json({ error: result.error });
        broadcastTrainingQueue();
        res.json(result);
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

function startTrainingJob(jobName) {
    const jobPath = getJobPath(jobName);
    const configPath = path.join(jobPath, 'config.toml');

    if (!fs.existsSync(configPath)) {
        return { status: 404, error: 'Job not found' };
    }
    if (runningJobs.has(jobName)) {
        return { status: 400, error: 'Job already running' };
    }

    const rawJob = TOML.parse(fs.readFileSync(configPath, 'utf8'));
    if (getArchForJob(rawJob).id === 'moss_image') {
        if (runningJobs.size || persistentGenProcess) return { status: 400, error: 'GPU busy; stop other training/generation and unload the persistent model before starting MOSS' };
        const prepared = mossBackend.prepareTraining(rawJob, TOML.parse(fs.readFileSync(path.join(jobPath, 'dataset.toml'), 'utf8')), jobPath, getGlobalConfig(), toNativePath);
        startMossPipeline(jobName, jobPath, prepared, 'training');
        return { success: true, phase: 'preparing' };
    }
    if ([...runningJobs.values()].some(j => j.moss)) return { status: 400, error: 'A MOSS operation owns the GPU; stop it first' };
    if (getArchForJob(rawJob).id === 'krea2') {
        if ([...runningJobs.values()].some(j => j.krea2)) return { status: 400, error: 'Another Krea 2 operation is running' };
        if (persistentGenProcess) killPersistentGen();
        const data = TOML.parse(fs.readFileSync(path.join(jobPath, 'dataset.toml'), 'utf8'));
        const prepared = kreaBackend.prepareTraining(rawJob, data, jobPath, getGlobalConfig(), toNativePath);
        startKreaPipeline(jobName, jobPath, prepared, 'training');
        return { success: true, phase: 'preparing' };
    }
    // Auto-kill persistent gen server to free VRAM
    if (persistentGenProcess) {
        console.log("Stopping persistent generation server before training...");
        killPersistentGen();
    }

    // Build merged config and write to temp file
    const mergedConfig = buildTrainingConfig(jobName, jobPath);
    // The trainer caches text-encoder outputs once, but re-reads its prompt
    // file for every sampling pass. Keep the active run on a snapshot so a
    // prompt save in the UI cannot invalidate that cache mid-training.
    snapshotSamplePrompts(jobPath, mergedConfig);

    // TP/SP: strip options that are incompatible with the TP training script.
    const launchMode = mergedConfig.training_arguments?.multigpu_mode
        || (mergedConfig.training_arguments?.deepspeed ? 'deepspeed' : (mergedConfig.training_arguments?.use_fsdp ? 'fsdp' : 'ddp'));
    if (launchMode === 'tp_sp' && mergedConfig.training_arguments) {
        mergedConfig.training_arguments.sequence_parallel = true;
        // Normalize tp_degree with NaN guard
        let tp = Number(mergedConfig.training_arguments.tp_degree || 2);
        if (!Number.isFinite(tp)) tp = 2;
        mergedConfig.training_arguments.tp_degree = Math.max(2, tp);
        // Validate tp_backend against whitelist
        const allowedBackends = ['nccl', 'cuda_direct', 'gloo', 'mpi'];
        const rawBackend = mergedConfig.training_arguments.tp_backend || (isWindows ? 'gloo' : 'nccl');
        mergedConfig.training_arguments.tp_backend = allowedBackends.includes(rawBackend) ? rawBackend : (isWindows ? 'gloo' : 'nccl');
        delete mergedConfig.training_arguments.use_cuda_direct;
        delete mergedConfig.training_arguments.save_state;
        delete mergedConfig.training_arguments.save_state_on_train_end;
        delete mergedConfig.training_arguments.save_last_n_steps_state;
        delete mergedConfig.training_arguments.save_last_n_epochs_state;
    } else if (mergedConfig.training_arguments) {
        delete mergedConfig.training_arguments.no_fuse_qkv;
        delete mergedConfig.training_arguments.tp_backend;
        delete mergedConfig.training_arguments.tp_degree;
        delete mergedConfig.training_arguments.sequence_parallel;
    }

    if (mergedConfig.training_arguments && launchMode !== 'deepspeed') {
        delete mergedConfig.training_arguments.deepspeed;
        delete mergedConfig.training_arguments.zero_stage;
        delete mergedConfig.training_arguments.offload_optimizer_device;
        delete mergedConfig.training_arguments.offload_optimizer_nvme_path;
        delete mergedConfig.training_arguments.offload_param_device;
        delete mergedConfig.training_arguments.offload_param_nvme_path;
        delete mergedConfig.training_arguments.zero3_init_flag;
        delete mergedConfig.training_arguments.zero3_save_16bit_model;
        delete mergedConfig.training_arguments.fp16_master_weights_and_gradients;
    } else if (mergedConfig.training_arguments) {
        mergedConfig.training_arguments.deepspeed = true;
    }

    // Convert Windows paths to WSL paths when running under WSL
    if (isWSL) {
        // Convert all paths in merged config (model paths, output dirs, etc.)
        const converted = convertPathsInObject(mergedConfig);
        // Also convert image_dir entries inside dataset.toml -> write a WSL version
        const datasetPath = path.join(jobPath, 'dataset.toml');
        if (fs.existsSync(datasetPath)) {
            const datasetRaw = TOML.parse(fs.readFileSync(datasetPath, 'utf8'));
            const datasetConverted = convertPathsInObject(datasetRaw);
            const mergedDatasetPath = path.join(jobPath, '_merged_dataset.toml');
            fs.writeFileSync(mergedDatasetPath, TOML.stringify(datasetConverted), 'utf8');
            if (converted.dataset_arguments) {
                converted.dataset_arguments.dataset_config = mergedDatasetPath;
            }
        }
        Object.assign(mergedConfig, converted);
    }

    const mergedConfigPath = path.join(jobPath, '_merged_config.toml');
    fs.writeFileSync(mergedConfigPath, TOML.stringify(mergedConfig), 'utf8');

    // Ensure output dirs exist
    const outputDir = path.join(jobPath, 'output');
    const logsDir = path.join(jobPath, 'logs');
    if (!fs.existsSync(outputDir)) fs.mkdirSync(outputDir, { recursive: true });
    if (!fs.existsSync(logsDir)) fs.mkdirSync(logsDir, { recursive: true });

    // Get venv path from global config
    const globalConfig = getGlobalConfig();
    const venvPath = animaLuminaEnvironmentPath(ROOT_DIR, globalConfig, toNativePath);
    const venv = getVenvPaths(venvPath);

    const jobArch = getArchForJob(mergedConfig);
    const hasNetwork = !!(mergedConfig.network_arguments && mergedConfig.network_arguments.network_module);

    let currentGpuIds = '';
    try {
        const rawConfig = TOML.parse(fs.readFileSync(configPath, 'utf8'));
        currentGpuIds = rawConfig.gpu_ids ? rawConfig.gpu_ids.toString().trim() : '';
    } catch (err) {
        console.warn("Failed to parse config for GPU options:", err);
    }

    const launch = buildLaunchConfig(currentGpuIds, mergedConfig, mergedConfigPath, jobArch);
    if (launch.error) return { status: 400, error: launch.error };
    const { gpuEnv, accelerateFlags, tpTrainCmd } = launch;

    const resolvedMode = mergedConfig.training_arguments?.multigpu_mode
        || (mergedConfig.training_arguments?.deepspeed ? 'deepspeed' : (mergedConfig.training_arguments?.use_fsdp ? 'fsdp' : 'ddp'));

    let trainCmd;
    if (resolvedMode === 'tp_sp' && tpTrainCmd) {
        trainCmd = tpTrainCmd;
    } else {
        const scriptName = hasNetwork ? jobArch.scripts.train_network : jobArch.scripts.train;
        const targetScript = path.join(ROOT_DIR, scriptName);
        const processFlags = mergedConfig.training_arguments?.use_muon ? '--num_processes 1 --num_machines 1' : '';
        trainCmd = `python -m accelerate.commands.launch --num_cpu_threads_per_process 1 ${accelerateFlags} ${processFlags} "${targetScript}" --config_file="${mergedConfigPath}"`;
    }

    // Spawn training process
    const isMultiGpu = currentGpuIds && currentGpuIds.split(',').map(s => s.trim()).filter(s => s.length > 0).length > 1;
    const trainEnvVars = [
        buildEnvVar('PYTHONIOENCODING', 'utf-8'),
        buildEnvVar('TOKENIZERS_PARALLELISM', 'false'),
        buildEnvVar(
            'ANIMA_LOG_LANGUAGE',
            normalizeLogLanguage(globalConfig.ui?.log_language)
        ),
        gpuEnv,
        mergedConfig.training_arguments?.step_profile ? buildEnvVar('STEP_PROFILE', '1') : '',
        mergedConfig.training_arguments?.profile_microbatch ? buildEnvVar('PROFILE_MICROBATCH', '1') : '',
        (isWindows && isMultiGpu) ? buildEnvVar('USE_LIBUV', '0') : '',
        (isWindows && isMultiGpu) ? buildEnvVar('MASTER_ADDR', '127.0.0.1') : '',
        (isWindows && isMultiGpu) ? buildEnvVar('MASTER_PORT', '29500') : ''
    ].filter(Boolean).join('\n');
    const trainScript = buildShellScript(venv.activate, trainEnvVars, trainCmd);

    const scriptPath = path.join(jobPath, isWindows ? 'launch_command.ps1' : 'launch_command.sh');
    fs.writeFileSync(scriptPath, trainScript, 'utf8');
    console.log(`\n--- Training Launch Command for ${jobName} ---`);
    console.log(trainScript);
    console.log("----------------------------------------------\n");

    const prepared = { gpuIds: currentGpuIds, perf: jobArch.id === 'anima' && performanceSettings(rawJob, 'anima') };
    const monitoring = perfMonitor.start(jobName, 'training', prepared);
    let proc;
    try {
        proc = spawnShell(trainScript, ROOT_DIR, prepared.perfEnv);
    } catch (error) {
        perfMonitor.finish(monitoring, 'failed');
        throw error;
    }

    const logBuffer = [];
    const MAX_LOG_LINES = 5000;

    // Write logs to file
    const logFileName = `train_${new Date().toISOString().replace(/[:.]/g, '-')}.log`;
    const logStream = fs.createWriteStream(path.join(logsDir, logFileName), { flags: 'a' });

    const appendLog = (data) => {
        const text = data.toString();
        logBuffer.push(text);
        if (logBuffer.length > MAX_LOG_LINES) logBuffer.shift();
        logStream.write(text);
        broadcastLog(jobName, text);
    };

    proc.stdout.on('data', appendLog);
    proc.stderr.on('data', appendLog);

    // Prevent crashes on stream errors
    proc.stdout.on('error', (err) => console.error(`[Train/stdout] ${err.message}`));
    proc.stderr.on('error', (err) => console.error(`[Train/stderr] ${err.message}`));
    logStream.on('error', (err) => console.error(`[Train/LogFile] ${err.message}`));

    const job = {
        process: proc,
        pid: proc.pid,
        startTime: Date.now(),
        logBuffer,
        type: 'training',
        gpuIds: currentGpuIds
    };
    let spawnError;
    proc.once('error', (err) => {
        spawnError = err;
        appendLog(`\nERROR: ${err.message}\n`);
    });
    // Node emits close after a spawn error as well as after a normal exit.
    proc.once('close', (code, signal) => {
        const outcome = job.stopPending ? 'stopped' : code === 0 ? 'completed' : 'failed';
        perfMonitor.finish(monitoring, outcome);
        const exit = signal ? `signal: ${signal}` : `exit code: ${code}`;
        appendLog(`\n--- Training ${outcome} (${exit}) ---\n`);
        logStream.end();
        void finishTrainingJob(jobName, job, outcome === 'failed' ? spawnError?.message || exit : null);
    });
    runningJobs.set(jobName, job);

    broadcastStatus(jobName, 'running');
    return { success: true, pid: proc.pid };
}


app.get('/api/jobs/:name/train/status', (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const isRunning = runningJobs.has(jobName);
        const job = runningJobs.get(jobName);
        res.json({ running: isRunning, phase: job?.phase || kreaOutcomes.get(jobName) || null, operation: job?.type || null });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- TensorBoard API ---

const tbProcesses = new Map(); // jobName -> { process, port }
let nextTbPort = 6006;

app.post('/api/jobs/:name/tensorboard', async (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const jobPath = getJobPath(jobName);
        const config = TOML.parse(fs.readFileSync(path.join(jobPath, 'config.toml'), 'utf8'));
        const isMoss = getArchForJob(config).id === 'moss_image';
        const isKrea = getArchForJob(config).id === 'krea2';
        const kreaLogs = kreaBackend.tensorboardLogDir(jobPath);
        // Older Krea jobs used logs/; keep them readable until the next launch.
        const logsDir = isMoss ? mossBackend.tensorboardLogDir(jobPath) : isKrea && fs.existsSync(kreaLogs) ? kreaLogs : path.join(jobPath, 'logs');

        if (tbProcesses.has(jobName)) {
            const tb = tbProcesses.get(jobName);
            if ((!isKrea && !isMoss) || tb.logdir === logsDir) {
                await tb.startup;
                return res.json({ success: true, url: tensorboardPath(jobName) + '/' });
            }
            await killProcess(tb.pid, 0);
            if (tbProcesses.get(jobName) === tb) tbProcesses.delete(jobName);
        }

        if (!fs.existsSync(logsDir)) {
            fs.mkdirSync(logsDir, { recursive: true });
        }

        // Get venv path
        const globalConfig = getGlobalConfig();
        const venvPath = animaLuminaEnvironmentPath(ROOT_DIR, globalConfig, toNativePath);
        const venv = getVenvPaths(venvPath);

        const port = nextTbPort++;
        const prefix = tensorboardPath(jobName);

        const tbCmd = `python -m tensorboard.main --logdir="${logsDir}" --port=${port} --host=127.0.0.1 --path_prefix=${prefix}`;
        const tbScript = buildShellScript(venv.activate, '', tbCmd);
        const proc = isMoss ? spawn(mossBackend.runtime(globalConfig, toNativePath).python, ['-m', 'tensorboard.main', '--logdir', logsDir, '--port', String(port), '--host', '127.0.0.1', '--path_prefix', prefix], { cwd: mossBackend.VENDOR, env: mossBackend.processEnv(), windowsHide: true, detached: !isWindows }) : isKrea ? spawn(kreaBackend.runtime(globalConfig, toNativePath).python, ['-m', 'tensorboard.main', '--logdir', logsDir, '--port', String(port), '--host', '127.0.0.1', '--path_prefix', prefix], { windowsHide: true, detached: !isWindows }) : spawnShell(tbScript, ROOT_DIR);

        proc.stderr.on('data', (data) => {
            const text = data.toString();
            console.log(`[TensorBoard/${jobName}] ${text.trim()}`);
        });

        proc.on('close', (code) => {
            console.log(`[TensorBoard/${jobName}] Exited with code ${code}`);
            if (tbProcesses.get(jobName)?.process === proc) tbProcesses.delete(jobName);
        });

        const tb = { process: proc, port, pid: proc.pid, logdir: logsDir, ready: false };
        tbProcesses.set(jobName, tb);
        tb.startup = waitForTensorboard(port, prefix, proc);
        try {
            await tb.startup;
            tb.ready = true;
        } catch (error) {
            await killProcess(proc.pid, 0);
            if (tbProcesses.get(jobName) === tb) tbProcesses.delete(jobName);
            throw error;
        }
        res.json({ success: true, url: prefix + '/' });

    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});


app.get('/api/jobs/:name/tensorboard/status', (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const tb = tbProcesses.get(jobName);
        if (tb) {
            res.json({ running: tb.ready, starting: !tb.ready, url: tensorboardPath(jobName) + '/' });
        } else {
            res.json({ running: false });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Samples API ---

function collectImages(dir, relBase, jobName) {
    const images = [];
    if (!fs.existsSync(dir)) return images;
    fs.readdirSync(dir, { withFileTypes: true }).forEach(entry => {
        const fullPath = path.join(dir, entry.name);
        if (entry.isDirectory()) {
            // Recurse into subdirectories (e.g. output/sample/)
            images.push(...collectImages(fullPath, path.join(relBase, entry.name), jobName));
        } else if (/\.(png|jpg|jpeg|webp)$/i.test(entry.name)) {
            const stat = fs.statSync(fullPath);
            const relPath = path.join(relBase, entry.name).replace(/\\/g, '/');
            images.push({
                name: entry.name,
                dir: relBase.replace(/\\/g, '/'),
                mtime: stat.mtimeMs,
                path: `/api/jobs/${jobName}/samples/${relPath}`,
                thumbnail: `/api/jobs/${encodeURIComponent(jobName)}/samples/${relPath.split('/').map(encodeURIComponent).join('/')}?thumbnail=${stat.mtimeMs}-${stat.size}`
            });
        }
    });
    return images;
}

app.get('/api/jobs/:name/samples', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const samplesDir = path.join(jobPath, 'samples');
        const outputDir = path.join(jobPath, 'output');

        let images = [];
        images.push(...collectImages(samplesDir, 'samples', req.params.name));
        images.push(...collectImages(outputDir, 'output', req.params.name));

        images.sort((a, b) => b.mtime - a.mtime);
        res.set('Cache-Control', 'no-store');
        res.json(images);
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Serve sample image files (supports nested paths like output/sample/img.png)
app.get('/api/jobs/:name/samples/*', async (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const relativePath = req.params[0]; // everything after /samples/
        const filePath = path.join(jobPath, relativePath);
        if (typeof req.query.thumbnail === 'string') {
            const folder = path.relative(jobPath, filePath).split(path.sep)[0];
            if (!['samples', 'output'].includes(folder) || !/\.(png|jpe?g|webp)$/i.test(filePath)) return res.sendStatus(404);
            const target = await fs.promises.realpath(filePath);
            const relativeTarget = path.relative(await fs.promises.realpath(jobPath), target);
            if (path.isAbsolute(relativeTarget) || !['samples', 'output'].includes(relativeTarget.split(path.sep)[0])) return res.sendStatus(404);
            if (!(await fs.promises.stat(target)).isFile()) return res.sendStatus(404);
            const thumbnail = await datasetLibrary.thumbnail(target, { size: 420, quality: 92, smartSubsample: true });
            return res.type('image/webp').send(thumbnail);
        }
        if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
            res.sendFile(filePath);
        } else {
            res.status(404).json({ error: 'File not found' });
        }
    } catch (err) {
        res.status(err.code === 'ENOENT' ? 404 : err.status || 500).json({ error: err.message });
    }
});

// Extract PNG Metadata helper
function extractPngMetadata(filePath) {
    try {
        const buffer = fs.readFileSync(filePath);
        let offset = 8; // skip PNG signature
        const metadata = {};

        while (offset < buffer.length) {
            const length = buffer.readUInt32BE(offset);
            const type = buffer.slice(offset + 4, offset + 8).toString('ascii');

            if (type === 'tEXt') {
                const data = buffer.slice(offset + 8, offset + 8 + length).toString('utf8');
                const nullIdx = data.indexOf('\u0000');
                if (nullIdx !== -1) {
                    const key = data.substring(0, nullIdx);
                    const val = data.substring(nullIdx + 1);
                    metadata[key] = val;
                }
            } else if (type === 'IEND') break;

            offset += 12 + length;
        }
        return metadata;
    } catch (e) {
        return null;
    }
}

// Get image metadata
app.get('/api/jobs/:name/metadata/*', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const relativePath = req.params[0];
        const filePath = path.join(jobPath, relativePath);

        if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
            const metadata = extractPngMetadata(filePath);
            res.json(metadata || {});
        } else {
            res.status(404).json({ error: 'File not found' });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Delete a sample image
app.delete('/api/jobs/:name/samples/*', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const relativePath = req.params[0];
        const filePath = path.join(jobPath, relativePath);

        if (fs.existsSync(filePath)) {
            fs.unlinkSync(filePath);
            res.json({ success: true });
        } else {
            res.status(404).json({ error: 'File not found' });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Job Settings Actions ---

app.post('/api/jobs/:name/open-folder', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        if (fs.existsSync(jobPath)) openNative(jobPath);
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/system/open-folder', (req, res) => {
    try {
        const { path: folderPath } = req.body;
        // On WSL the frontend sends Windows-style paths; convert for fs.existsSync
        const nativePath = toNativePath(folderPath);
        if (nativePath && fs.existsSync(nativePath)) {
            openNative(folderPath);
            res.json({ success: true });
        } else {
            res.status(404).json({ error: 'Folder not found' });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/system/dataset-image-count', (req, res) => {
    try {
        const folderPath = stripQuotes(req.body?.path || '');
        const nativePath = toNativePath(folderPath);
        res.set('Cache-Control', 'no-store');
        res.json(countDatasetImages(nativePath));
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/clear-logs', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const logsPath = path.join(jobPath, 'logs');
        if (fs.existsSync(logsPath)) {
            fs.readdirSync(logsPath).forEach(file => {
                const filePath = path.join(logsPath, file);
                try {
                    const stat = fs.statSync(filePath);
                    if (stat.isFile()) fs.unlinkSync(filePath);
                    else if (stat.isDirectory()) fs.rmSync(filePath, { recursive: true });
                } catch (e) { }
            });
        }
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/reset-config', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        if (runningJobs.has(sanitizeName(req.params.name))) return res.status(400).json({ error: 'Stop the job before resetting' });
        const existing = TOML.parse(fs.readFileSync(path.join(jobPath, 'config.toml'), 'utf8'));
        const arch = getArchForJob(existing).id;
        const config = arch === 'moss_image' ? Moss.defaults() : arch === 'krea2' ? Krea2.defaults() : getDefaultConfig().config;
        fs.writeFileSync(path.join(jobPath, 'config.toml'), TOML.stringify(config), 'utf8');
        const dataset = arch === 'moss_image' ? Moss.datasetDefaults() : arch === 'krea2' ? Krea2.datasetDefaults() : getDefaultDataset();
        fs.writeFileSync(path.join(jobPath, 'dataset.toml'), TOML.stringify(dataset), 'utf8');
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Hardware Monitor ---

function getActiveGpus() {
    const active = {};
    for (const [, job] of runningJobs.entries()) {
        if (job.gpuIds) {
            job.gpuIds.split(',').forEach(id => {
                const trimmed = id.trim();
                if (trimmed) active[trimmed] = job.type === 'generation' ? 'sampling' : 'training';
            });
        }
    }
    if (persistentGenProcess && persistentGenProcess.gpuIds) {
        persistentGenProcess.gpuIds.split(',').forEach(id => {
            const trimmed = id.trim();
            if (trimmed) active[trimmed] = 'sampling';
        });
    }
    return active;
}

require('./lib/hardware').startHardwareMonitor(wss, getActiveGpus,
    () => require('./lib/memory-status').readMemoryStatuses(JOBS_DIR, runningJobs), perfMonitor);

// Prevent server crash on unhandled errors
process.on('uncaughtException', (err) => {
    console.error('CRITICAL ERROR (Uncaught Exception):', err);
});

process.on('unhandledRejection', (reason, promise) => {
    console.error('CRITICAL ERROR (Unhandled Rejection) at:', promise, 'reason:', reason);
});

// --- Start Server ---

(async () => {
    const port = await findAvailablePort(DEFAULT_PORT);

    if (!port) {
        console.error(`\nERROR: No available port found in range ${DEFAULT_PORT}-${DEFAULT_PORT + 10}`);
        process.exit(1);
    }

    if (port !== DEFAULT_PORT) {
        console.warn(`Port ${DEFAULT_PORT} was busy, using ${port} instead.`);
    }

    server.listen(port, () => {
        console.log(`Anima Training UI running at http://localhost:${port}`);
        console.log('Local and remote access require a password set on first visit; authenticated users can manage environments, benchmarks and dataset browsing.');
        try {
            if (!process.env.ANIMA_NO_BROWSER) openNative(`http://localhost:${port}`, true);
        } catch (e) {
            console.warn('Could not open browser automatically.');
        }
    });
})();


