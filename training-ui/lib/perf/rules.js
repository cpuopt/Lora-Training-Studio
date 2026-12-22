'use strict';
const quantile = (xs, p) => xs.length ? [...xs].sort((a,b) => a-b)[Math.ceil(p*xs.length)-1] : null;
const median = xs => quantile(xs, .5);
const training = new Set(['data_wait','prepare','forward','loss','backward','optimizer']);
const previews = new Set(['turbo','park_raw','adapter','denoise','park_dit','vae','restore_dit','restore_raw','release_turbo','write']);
const push = (xs, val, n) => { xs.push(val); if (xs.length > n) xs.shift(); };

const GiB = 1024 ** 3;
const MiB = 1024 ** 2;

class Rules {
  constructor() {
    this.open = new Map();
    this.buckets = new Map();
    this.windows = new Map();
    this.steps = [];
    this.swap = [];
    this.samples = new Map();
    this.powerSamples = [];
    this.low = this.clear = this.missed = this.fresh = 0;
    this.pagingHits = this.pagingClear = 0;
    this.sharedBase = null;
    this.lastSlow = false;
    this.stage = 'init';
    this.last = null;
  }
  update(e) {
    const alerts = [], now = e.tsMs;
    const set = (code, on, reason) => {
      if (this.open.has(code) === on) return;
      const since = this.open.get(code) ?? now;
      if (on) this.open.set(code, since); else this.open.delete(code);
      alerts.push({type:'alert',code,on,reason,tsMs:now,since,step:this.step,phase:this.stage});
    };
    if (e.type === 'stage') {
      if (previews.has(this.stage) && now >= this.since) {
        const xs = this.windows.get(this.stage) || [];
        push(xs,now-this.since,30);
        this.windows.set(this.stage,xs);
      }
      set('R05',false,'阶段已结束');
      this.stage = e.phase;
      this.since = now;
      if (e.phase === 'data_wait' && e.step !== this.step) {
        if(this.last==null)this.last=e.step-1;
        this.started = now;
        this.step = e.step;
        this.bucket = null;
      }
      if (e.bucket) this.bucket = e.bucket;
      if (!training.has(e.phase)) set('R01',false,'训练窗口结束');
    }
    if (e.type === 'shape') this.bucket=e.bucket;
    if (e.type === 'step') {
      this.last = e.step;
      this.samples.set(e.step,e.wallMs);
      if (this.samples.size > 200) this.samples.delete(this.samples.keys().next().value);
      if (!e.cold && !e.skipped) {
        const prevBase = this.steps.length >= 5 ? median(this.steps) : null;
        this.lastSlow = prevBase != null && e.wallMs > prevBase * 1.4;
        push(this.steps,e.wallMs,100);
        const xs = this.buckets.get(e.bucket) || [];
        push(xs,e.wallMs,35);
        this.buckets.set(e.bucket,xs);
        if (!this.open.has('R02')) {
          if (xs.length >= 10) {
            const base = median(xs.slice(0,-5));
            if (xs.slice(-5).filter(n=>n>base*1.5).length >= 3) {
              this.slow = {bucket:e.bucket,base};
              set('R02',true,'同桶最近 5 步至少 3 步超过基线 '+Math.round(base)+' ms 的 1.5 倍');
            }
          } else if (this.steps.length >= 10) {
            const base = median(this.steps.slice(0,-5));
            if (this.steps.slice(-5).filter(n=>n>base*1.5).length >= 3) {
              this.slow = {bucket:null,base};
              set('R02',true,'最近 5 步至少 3 步超过基线 '+Math.round(base)+' ms 的 1.5 倍');
            }
          }
        } else if (this.slow?.bucket===e.bucket && xs.slice(-5).every(n=>n<this.slow.base*1.2)) {
          set('R02',false,'同桶连续 5 步恢复');
        } else if (this.slow?.bucket===null && this.steps.slice(-5).every(n=>n<this.slow.base*1.2)) {
          set('R02',false,'连续 5 步耗时恢复');
        }
      }
    }
    if (e.type === 'allocator') {
      if (e.retryDelta > 0) this.retry = now;
      if (e.oomDelta > 0) set('R07',true,'检测到 GPU 分配失败');
    }
    if (e.type === 'oom') set('R07',true,'日志报告 CUDA OOM');
    if (e.type === 'block_swap_adjust') {
      this.steps = [];
      this.buckets.clear();
      this.lastSlow = false;
      set('R02', false, 'Blocks to Swap 已调整，重建耗时基线');
      set('R07', false, `已自动调整 Blocks to Swap (${e.fromBlocks} → ${e.toBlocks}) 并重试`);
      alerts.push({
        type: 'alert',
        code: 'SWAP',
        on: false,
        reason: `OOM 自动调整 Blocks to Swap (${e.fromBlocks} → ${e.toBlocks}${e.maxBlocks != null ? ` / 上限 ${e.maxBlocks}` : ''}${e.bucket ? ` · ${e.bucket}` : ''})`,
        tsMs: now,
        since: now,
        step: this.step,
        phase: this.stage,
      });
    }
    if (e.type === 'gpu' && this.samples.get(e.measuredStep) && e.waits) {
      const ratio = ((e.gpuMs.wait_fwd || 0)+(e.gpuMs.wait_bwd || 0))/this.samples.get(e.measuredStep);
      push(this.swap,ratio,5);
      if (this.swap.length===5 && this.swap.filter(x=>x>.2).length>=3)
        set('R04',true,'计算流等待超过训练墙钟的 20%，检查交换层数和锁页策略');
      if (this.swap.length>=3 && this.swap.slice(-3).every(x=>x<.1)) set('R04',false,'交换等待回落');
    }
    if (e.type === 'gap') {
      this.fresh=0;
      set('R06',true,'采集缺口 · '+e.reason);
    }
    if (e.type === 'resource') {
      const gpu = e.gpus.find(g=>g.index===e.primary);
      if (!e.gpus.length || now-e.gpuTs>3000) {
        this.fresh=0;
        if (++this.missed>=3) set('R06',true,'整卡探针连续缺测');
      } else if (this.gpuTs !== e.gpuTs) {
        this.gpuTs=e.gpuTs;
        this.missed=0;
        if (++this.fresh>=2) set('R06',false,'硬件采集已恢复');
        if (gpu?.memTotal && gpu.memUsed!=null) {
          const free=gpu.memTotal-gpu.memUsed, threshold=Math.max(512,gpu.memTotal*.05);
          this.low=free<threshold ? this.low+1 : 0;
          this.clear=free>threshold*1.5 ? this.clear+1 : 0;
          const inTrain = training.has(this.stage);
          const sharedBytes = e.process?.sharedBytes;
          if (inTrain && Number.isFinite(sharedBytes)) {
            if (free >= threshold) this.sharedBase = sharedBytes;
            else if (this.sharedBase == null) this.sharedBase = sharedBytes;
          }
          const powerBase = this.powerSamples.length >= 5 ? median(this.powerSamples) : null;
          if (inTrain && gpu.util >= 50 && Number.isFinite(gpu.powerDraw) && gpu.powerDraw > 0 &&
              !this.open.has('R02') && !this.open.has('R08') && !this.lastSlow &&
              (powerBase == null || gpu.powerDraw >= powerBase * 0.72)) {
            push(this.powerSamples, gpu.powerDraw, 60);
          }
          const sharedDelta = (Number.isFinite(sharedBytes) && this.sharedBase != null) ? sharedBytes - this.sharedBase : 0;
          const sharedSpill = sharedDelta >= 256 * MiB;
          const pcieTotal = (Number.isFinite(gpu.pcieRxMBps) ? gpu.pcieRxMBps : 0) + (Number.isFinite(gpu.pcieTxMBps) ? gpu.pcieTxMBps : 0);
          const powerCollapse = powerBase != null && powerBase >= 120 && gpu.util >= 85 &&
            Number.isFinite(gpu.powerDraw) && gpu.powerDraw <= powerBase * 0.65;
          if (inTrain && free < threshold && powerCollapse && (sharedSpill || pcieTotal >= 2500)) {
            this.pagingHits = Math.min(10, this.pagingHits + 1);
            this.pagingClear = 0;
            if (this.pagingHits >= 3) {
              const parts = ['GPU 利用率 '+Math.round(gpu.util)+'% 但功耗骤降至 '+Math.round(gpu.powerDraw)+' W（基线 '+Math.round(powerBase)+' W）'];
              if (sharedSpill) parts.push('进程共享显存 +'+(sharedDelta/GiB).toFixed(2)+' GiB');
              if (pcieTotal >= 2500) parts.push('PCIe 吞吐 '+(pcieTotal/1000).toFixed(1)+' GB/s');
              set('R08', true, '确认 WDDM 显存换页：' + parts.join('，'));
            }
          } else if (inTrain || this.clear >= 5) {
            this.pagingHits = Math.max(0, this.pagingHits - 1);
            if (this.open.has('R08')) {
              if (this.clear >= 10 || (!this.open.has('R02') && !this.lastSlow && !powerCollapse && ++this.pagingClear >= 10)) {
                set('R08', false, '显存换页特征已消除');
                this.pagingClear = 0;
              }
            }
          }
          if (this.low>=5 && (now-this.retry<15000 || this.open.has('R01') || this.open.has('R02') || this.open.has('R08'))) {
            const msg = this.open.has('R08') || (sharedSpill && this.pagingHits >= 2)
              ? '整卡余量低且检测到共享显存换页特征（功耗骤降 / PCIe 抖动）'
              : '整卡余量低且出现慢步或分配重试，无法据此确认换页';
            set('R03',true,msg);
          }
          if (this.clear>=10) set('R03',false,'显存余量恢复');
        }
      }
      const xs=this.buckets.get(this.bucket) || [];
      const limit=xs.length>=20 ? Math.max(60000,3*median(xs)) : 120000;
      if (training.has(this.stage) && now-this.started>limit)
        set('R01',true,'超过 '+Math.round(limit/1000)+' 秒未收到更新完成事件，检查最后阶段与采集状态');
      const ps=this.windows.get(this.stage);
      if (ps?.length>=5 && now-this.since>Math.max(30000,median(ps)*3))
        set('R05',true,'预览阶段超过历史基线，检查分辨率、步数和底模是否一致');
    }
    return alerts;
  }
  summary() {
    const xs=this.steps;
    return { phase:this.stage, since:this.since, step:this.step, last:this.last, started:this.started,
      buckets:[...this.buckets].map(([bucket,values])=>({bucket,n:values.length,p50:median(values),
        p95:values.length>=20?quantile(values,.95):null})),
      alerts:[...this.open.keys()], n:xs.length, p50:median(xs), p95:xs.length>=20?quantile(xs,.95):null,
      p99:xs.length>=100?quantile(xs,.99):null, max:xs.length?Math.max(...xs):null };
  }
}
module.exports={Rules,quantile};
