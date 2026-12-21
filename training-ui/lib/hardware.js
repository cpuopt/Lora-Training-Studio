const { spawn } = require('child_process');
const os = require('os');
const WebSocket = require('ws');

const isWindows = process.platform === 'win32';
const HW_MONITOR_INTERVAL_MS = 1000;

let prevCpuInfo = null;

function getCpuUsagePct() {
    const cpus = os.cpus();
    if (!prevCpuInfo) {
        prevCpuInfo = cpus;
        return null;
    }
    let totalDelta = 0, idleDelta = 0;
    cpus.forEach((cpu, i) => {
        const prev = prevCpuInfo[i];
        if (!prev) return;
        const prevTotal = Object.values(prev.times).reduce((a, b) => a + b, 0);
        const currTotal = Object.values(cpu.times).reduce((a, b) => a + b, 0);
        totalDelta += currTotal - prevTotal;
        idleDelta += cpu.times.idle - prev.times.idle;
    });
    prevCpuInfo = cpus;
    if (totalDelta === 0) return 0;
    return Math.round((1 - idleDelta / totalDelta) * 100);
}

function terminateChildProcess(child, { force = false } = {}) {
    if (!child || child.pid == null) return;

    if (isWindows) {
        const args = ['/PID', String(child.pid), '/T'];
        if (force) args.splice(2, 0, '/F');
        const killer = spawn('taskkill', args, { stdio: 'ignore', windowsHide: true });
        killer.on('error', () => { });
        return;
    }

    const signal = force ? 'SIGKILL' : 'SIGTERM';
    try {
        process.kill(child.pid, signal);
    } catch (_) {
        try { process.kill(-child.pid, signal); } catch (__) { }
    }
}

function runSingleFlightProbe(state, spawnChild, timeoutMs, parseResult) {
    if (state.pending) return Promise.resolve(null);
    state.pending = true;

    return new Promise((resolve) => {
        const child = spawnChild();
        let stdout = '';
        let settled = false;
        let timedOut = false;
        let forceKillTimer = null;

        const finish = (value) => {
            if (settled) return;
            settled = true;
            state.pending = false;
            clearTimeout(timeout);
            if (forceKillTimer) clearTimeout(forceKillTimer);
            resolve(value);
        };

        const timeout = setTimeout(() => {
            timedOut = true;
            terminateChildProcess(child);
            forceKillTimer = setTimeout(() => terminateChildProcess(child, { force: true }), 1500);
        }, timeoutMs);

        child.stdout.on('data', (data) => {
            stdout += data;
        });

        child.on('close', (code) => {
            if (timedOut || code !== 0) {
                finish(null);
                return;
            }
            try {
                finish(parseResult(stdout));
            } catch (_) {
                finish(null);
            }
        });

        child.on('error', () => {
            finish(null);
        });
    });
}

const cpuTempProbeState = { pending: false };
const gpuStatsProbeState = { pending: false };
const pcieProbeState = { pending: false };

function parsePcieStats(stdout) {
    const rates = new Map();
    const rate = value => /^\d+(?:\.\d+)?$/.test(value) ? Number(value) : null;
    for (const line of stdout.split(/\r?\n/)) {
        const [index, rx, tx] = line.trim().split(/\s+/);
        if (!/^\d+$/.test(index)) continue;
        rates.set(Number(index), { pcieRxMBps: rate(rx), pcieTxMBps: rate(tx) });
    }
    return rates;
}

function getPcieStats() {
    return runSingleFlightProbe(
        pcieProbeState,
        () => spawn('nvidia-smi', ['dmon', '-s', 't', '-c', '1'], { windowsHide: true }),
        1500,
        parsePcieStats
    );
}

function getCpuTemp() {
    return runSingleFlightProbe(
        cpuTempProbeState,
        () => {
            if (isWindows) {
                return spawn('powershell', [
                    '-NoProfile', '-NonInteractive', '-Command',
                    'Get-WmiObject -Namespace root/wmi -Class MSAcpi_ThermalZoneTemperature | Select-Object -ExpandProperty CurrentTemperature'
                ], { windowsHide: true });
            }

            return spawn('bash', ['-c',
                'paste -sd+ /sys/class/thermal/thermal_zone*/temp 2>/dev/null | bc'
            ], { windowsHide: true });
        },
        4000,
        (stdout) => {
            if (!stdout.trim()) return null;

            if (isWindows) {
                const vals = stdout.trim().split('\n')
                    .map(l => parseFloat(l.trim()))
                    .filter(v => !isNaN(v) && v > 0);
                if (!vals.length) return null;
                return Math.round(vals.reduce((a, b) => a + b, 0) / vals.length / 10 - 273.15);
            }

            const val = parseFloat(stdout.trim());
            return isNaN(val) ? null : Math.round(val / 1000);
        }
    );
}

function getGpuStats() {
    return runSingleFlightProbe(
        gpuStatsProbeState,
        () => spawn('nvidia-smi', [
            '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,uuid',
            '--format=csv,noheader,nounits'
        ], { windowsHide: true }),
        3000,
        (stdout) => {
            if (!stdout.trim()) return null;

            return stdout.trim().split('\n').map(line => {
                const parts = line.split(',').map(s => s.trim());
                const value = i => /^\d+(\.\d+)?$/.test(parts[i]) ? Math.round(Number(parts[i])) : null;
                return {
                    index: parseInt(parts[0]),
                    name: parts[1],
                    util: value(2), memUsed: value(3), memTotal: value(4), temp: value(5),
                    powerDraw: value(6), powerLimit: value(7), uuid: parts[8]
                };
            });
        }
    );
}

// wss       - WebSocket.Server instance
// getActiveGpus - () => { [gpuIndex]: 'training'|'sampling' }
function startHardwareMonitor(wss, getActiveGpus, getMemoryStatuses = () => [], perf) {
    const cache = {};
    function probe(key, read, interval = 1000) {
        const entry = cache[key] ||= { next: 0, failures: 0 };
        if (entry.busy || entry.next > Date.now()) return;
        entry.busy = true;
        entry.next = Date.now() + interval;
        Promise.resolve().then(read).catch(() => null).then(value => {
            entry.busy = false;
            if (value == null) {
                entry.next = Date.now() + [2000,5000,15000,30000][Math.min(3,entry.failures++)];
            } else Object.assign(entry, { value, time: Date.now(), failures: 0 });
        });
    }
    return setInterval(() => {
        if (!wss.clients.size && !perf?.active.size) { prevCpuInfo = null; return; }
        probe('gpu', getGpuStats);
        probe('pcie', getPcieStats);
        probe('temp', getCpuTemp, 10000);

        const cpuPct = getCpuUsagePct();
        const totalMem = os.totalmem();
        const freeMem = os.freemem();
        const tsMs = Date.now();
        const fresh = (key, ttl=3000) => tsMs - cache[key]?.time <= ttl ? cache[key].value : null;
        const gpus = (fresh('gpu') || []).map(g => ({ ...g }));
        const cpuTemp = fresh('temp', 30000), pcie = fresh('pcie');

        const activeGpus = getActiveGpus();
        gpus.forEach(gpu => {
            gpu.activity = activeGpus[String(gpu.index)] || null;
            const rates = pcie?.get(gpu.index);
            gpu.pcieRxMBps = rates?.pcieRxMBps ?? null;
            gpu.pcieTxMBps = rates?.pcieTxMBps ?? null;
        });

        perf?.sample({ tsMs, cpu:cpuPct, cpuTemp, ramAvailableBytes: freeMem, ramTotalBytes: totalMem, gpus,
            gpuTs:cache.gpu.time, pcieTs:cache.pcie.time });
        if (!wss.clients.size) return;
        const payload = JSON.stringify({
            type: 'hw_stats',
            data: {
                cpu: cpuPct,
                tsMs, gpuTs:cache.gpu.time, pcieTs:cache.pcie.time,
                cpuTemp,
                ram: { total: totalMem, used: totalMem - freeMem },
                gpus,
                memoryProcesses: getMemoryStatuses()
            }
        });

        wss.clients.forEach(client => {
            if (client.readyState === WebSocket.OPEN && client.bufferedAmount < 1024 * 1024) {
                client.send(payload);
            }
        });
    }, HW_MONITOR_INTERVAL_MS);
}

module.exports = { startHardwareMonitor, parsePcieStats };
