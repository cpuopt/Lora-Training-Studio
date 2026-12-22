'use strict';
const fs=require('node:fs');
const path=require('node:path');
const {randomUUID}=require('node:crypto');
const {spawn}=require('node:child_process');
const {createInterface}=require('node:readline');
const {Rules}=require('./rules');
const ID=/^[0-9a-f-]{36}$/;
const CAP=256*1024*1024;
const segment=cursor=>'events-'+String(Math.floor((cursor-1)/512)).padStart(8,'0')+'.jsonl';
const normalize=id=>String(id || '').toLowerCase().replace(/^gpu-/,'');
const metaFile=dir=>path.join(dir,'manifest.json');
const sql=require('./sqlite');
const readMeta=async dir=>fs.existsSync(sql.file(dir)) ? sql.readMeta(dir)
  : JSON.parse(await fs.promises.readFile(metaFile(dir),'utf8'));

function windowsCounters(pid, callback) {
  if(process.platform!=='win32' || !Number.isSafeInteger(pid) || pid<1) return;
  // Use a single helper per trainer. Counters may cover several adapters.
  const script = '$ErrorActionPreference="SilentlyContinue"; while($p=Get-Process -Id '+pid+'){'+
    '$a=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -OperationTimeoutSec 5 | Where-Object {$_.Name -like "pid_'+pid+'_*"};'+
    '$d=$s=$c=$null; if($a){foreach($v in $a){$d+=[long]$v.DedicatedUsage;$s+=[long]$v.SharedUsage;$c+=[long]$v.TotalCommitted}};'+
    '[Console]::WriteLine((@{dedicatedBytes=$d;sharedBytes=$s;commitBytes=$c;rssBytes=$p.WorkingSet64}|ConvertTo-Json -Compress));Start-Sleep -Seconds 2}';
  const child=spawn('powershell.exe',['-NoProfile','-NonInteractive','-Command',script],{windowsHide:true,stdio:['ignore','pipe','ignore']});
  child.on('error',()=>{});
  createInterface({input:child.stdout}).on('line',line=>{
    try {callback({...JSON.parse(line),scope:'pid-all',tsMs:Date.now()});} catch {}
  });
  return child;
}

class Run {
  constructor(root,job,kind,prepared,notify) {
    const id=randomUUID();
    this.dir=path.join(root,job,'logs','perf',id);
    fs.mkdirSync(this.dir,{recursive:true});
    this.meta={v:2,job,runId:id,start:Date.now(),kind,settings:prepared.perf,gpuIds:prepared.gpuIds,status:'running',cursor:0};
    this.rules=new Rules();
    this.cursor=this.bytes=this.offset=this.dropped=this.queued=0;
    this.tail=''; this.pending=[]; this.chain=Promise.resolve();
    this.notify=notify;
    this.mode=prepared.perf.mode;
    this.writer=new sql.Writer(sql.file(this.dir),this.meta);
    prepared.perfEnv={K2_PERF_DIR:this.dir,K2_PERF_MODE:this.mode,K2_PERF_STEP:String(prepared.perf.start)};
  }
  add(item) {
    const e={...item,cursor:++this.cursor};
    this.pending.push(e);
    const alerts=e.type==='alert'?[]:this.rules.update(e);
    if (this.pending.length>=200) this.flush();
    for(const alert of alerts) this.add(alert);
  }
  snapshot(){
    return {...this.meta,...this.rules.summary(),cursor:this.cursor,storageError:this.storageError||this.writeWarning,pid:this.pid,primary:this.primary};
  }
  flush(){
    const events=this.pending.splice(0);
    if(!events.length) return;
    const meta={...this.snapshot(),updatedMs:Date.now()};
    try {this.notify(meta,events);} catch { /* client disconnected */ }
    if(this.storageError) return;
    for(const e of events) this.bytes+=Buffer.byteLength(JSON.stringify(e))+1;
    if(this.bytes>CAP || this.queued>16 || (this.free!=null && this.free<256*1024**2)) this.storageError='磁盘余量低或历史记录达到容量上限';
    meta.storageError=this.storageError;
    this.queued++;
    this.chain=this.chain.then(async()=>{
      const batch=this.retryBatch ? this.retryBatch.concat(events) : events;
      try {
        await this.writer.append(batch,meta);
        this.retryBatch=this.writeWarning=undefined;
      } catch(err) {
        // A rolled-back batch can be included in the next transaction. Bound memory
        // during a prolonged outage and mark missing history explicitly.
        this.retryBatch=batch.length<=1000 ? batch : [{
          type:'gap',cursor:meta.cursor,tsMs:meta.updatedMs,reason:'SQLite 不可用，部分历史记录缺失'
        }];
        throw err;
      }
    }).catch(err=>{
      this.writeWarning='历史写入失败，等待重试 ('+err.message+')';
      console.warn('performance SQLite', this.dir, err.message);
    }).finally(()=>this.queued--);
  }
  async readTrainer() {
    const file=path.join(this.dir,'trainer.jsonl');
    const fd=await fs.promises.open(file,'r').catch(()=>null);
    if(!fd) return;
    try {
      const buf=Buffer.allocUnsafe(256*1024);
      const {bytesRead}=await fd.read(buf,0,buf.length,this.offset);
      this.offset+=bytesRead;
      const lines=(this.tail+buf.toString('utf8',0,bytesRead)).split('\n');
      this.tail=lines.pop();
      if(this.tail.length>65536){this.tail='';this.add({type:'gap',tsMs:Date.now(),reason:'超长事件'});}
      if(this.offset>=64*1024**2&&!this.capped){
        this.capped=true;
        this.add({type:'gap',tsMs:Date.now(),reason:'训练器记录达到容量上限'});
      }
      for(const line of lines){
        try{
          const e=JSON.parse(line);
          if(!Number.isSafeInteger(e.pid)||e.pid<=0||e.pid!== (this.pid??e.pid)||!Number.isFinite(e.tsMs)||
             !['stage','shape','step','allocator','gpu','progress','block_swap_adjust'].includes(e.type)||line.length>65536) throw Error();
          if(e.type==='block_swap_adjust' && Number.isInteger(e.toBlocks) && this.meta.settings) {
            this.meta.settings = { ...this.meta.settings, swap: e.toBlocks };
          }
          if(!this.pid){
            this.pid=e.pid;
            this.helper=windowsCounters(e.pid,p=>{this.process=p;});
          }
          if(e.gpuUuid) this.uuid=normalize(e.gpuUuid);
          if(e.dropped>this.dropped){
            this.dropped=e.dropped;this.add({type:'gap',tsMs:e.tsMs,reason:'训练器丢弃 '+e.dropped+' 条'});
          }
          this.add(e);
        } catch {this.add({type:'gap',tsMs:Date.now(),reason:'无效记录'});}
      }
      return bytesRead===buf.length;
    } finally {await fd.close();}
  }
  async tick(frame){
    if(this.busy||this.ending) return;
    this.busy=this.readTrainer();
    try{
      await this.busy;
      const ids=String(this.meta.gpuIds??'').split(',').map(s=>s.trim()).filter(Boolean);
      const exact=this.uuid && frame.gpus.find(g=>normalize(g.uuid)===this.uuid);
      this.primary=exact?.index ?? (ids.length===1?Number(ids[0]):frame.gpus.length===1?frame.gpus[0].index:null);
      if(!this.diskTs||frame.tsMs-this.diskTs>=10000){
        this.diskTs=frame.tsMs;
        fs.promises.statfs(this.dir).then(s=>{this.free=s.bavail*s.bsize;}).catch(()=>{this.free=null;});
      }
      this.add({...frame,type:'resource',primary:this.primary,matched:!!exact,outputFreeBytes:this.free,
        process:frame.tsMs-this.process?.tsMs<=6000?this.process:null});
      this.flush();
    } finally {this.busy=null;}
  }
  async finish(status){
    this.ending=true;
    try{
      await this.busy;
      const until=Date.now()+5000;
      while(await this.readTrainer() && Date.now()<until) {}
    } finally {
      this.helper?.kill();
      Object.assign(this.meta,{status,end:Date.now()});
      this.add({type:'stage',phase:status,tsMs:this.meta.end});
      this.add({type:'end',status,tsMs:this.meta.end});
      this.flush();
      await this.chain;
      this.writer.close();
    }
  }
}

async function* records(dir,meta,after=0,from=0,to=Infinity,filter=false){
  const type=filter===true?'alert':filter;
  if(fs.existsSync(sql.file(dir))){
    yield* sql.records(dir,meta.cursor,after,from,to,type);
    return;
  }
  const alertsOnly=type==='alert';
  const segments=await fs.promises.readFile(path.join(dir,'index.json'),'utf8').then(JSON.parse).catch(()=>[]);
  for(let i=Math.floor(after/512)*512+1;i<=meta.cursor;i+=512){
    const part=segments[(i-1)/512];
    if(part&&(part.max<from||part.min>=to||(alertsOnly&&!part.alerts)))continue;
    const text=await fs.promises.readFile(path.join(dir,segment(i)),'utf8');
    for(const line of text.split('\n')){
      if(!line) continue;
      let e;
      try{e=JSON.parse(line);}catch{continue;}
      if(e.cursor>after&&e.cursor<=meta.cursor) yield e;
    }
  }
}

function install(app,root,sanitize,clients){
  const active=new Map();
  const notify=(meta,events)=>{
    const payload=JSON.stringify({type:'perf.delta',job:meta.job,meta,events});
    for(const ws of clients.get(meta.job)||[]){
      if(ws.readyState===1 && ws.bufferedAmount<1048576) ws.send(payload);
    }
  };
  app.get('/api/jobs/:name/perf/:action/:view?',async(req,res)=>{
    try{
      const {name,action,view}=req.params;
      if(!name || name!==sanitize(name) || /[\\/]/.test(name)||name==='..'||name==='.') return res.sendStatus(400);
      const base=path.join(root,name,'logs','perf');
      res.set('Cache-Control','no-store');
      if(action==='runs'&&!view){
        const dirs=await fs.promises.readdir(base).catch(()=>[]);
        const runs=[];
        for(const id of dirs.filter(id=>ID.test(id))){
          const meta=await readMeta(path.join(base,id)).catch(()=>null);
          if(!meta||meta.job!==name||meta.runId!==id) continue;
          if(meta.status==='running' && active.get(name)?.meta.runId!==id) {
            meta.status='interrupted';
            meta.end=meta.updatedMs??Math.floor((await fs.promises.stat(meta.v===2?sql.file(path.join(base,id)):metaFile(path.join(base,id)))).mtimeMs);
          }
          runs.push(meta);
        }
        return res.json(runs.sort((a,b)=>b.start-a.start).slice(0,100));
      }
      if(!ID.test(action)||!['events','series','export'].includes(view)) return res.sendStatus(404);
      const dir=path.join(base,action),meta=await readMeta(dir);
      if(meta.job!==name||meta.runId!==action) return res.sendStatus(404);
      const q=req.query,after=Number(q.afterCursor??0),limit=Number(q.limit??1000);
      const from=Number(q.fromMs??0),to=Number(q.toMs??Number.MAX_SAFE_INTEGER);
      if(![after,limit,from,to].every(n=>Number.isSafeInteger(n)&&n>=0)||limit<1||limit>1000||from>=to) return res.sendStatus(400);
      const csv=q.format==='csv';
      if(q.type!=null && typeof q.type!=='string') return res.sendStatus(400);
      const events=[],bins=new Map();
      const width=Math.max(1,Math.ceil((Math.min(meta.end||Date.now(),to)-Math.max(from,meta.start))/1500));
      if(view==='export'){
        res.attachment('performance-'+action+(csv?'.csv':'.jsonl'));
        if(csv) res.write('cursor,time_ms,type,step,phase,wall_ms,details_json\n');
      }
      let next=after;
      for await(const e of records(dir,meta,after,from,to,q.type)){
        if(res.destroyed) return;
        next=e.cursor;
        if(e.tsMs<from||e.tsMs>=to||(q.type&&q.type!==e.type)) continue;
        if(view==='export'){
          const line=JSON.stringify(e);
          const row=csv?[e.cursor,e.tsMs,e.type,e.step,e.phase,e.wallMs,line].map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(','):line;
          if(!res.write(row+'\n')) await new Promise(resolve=>{
            const done=()=>{res.off('drain',done);res.off('close',done);resolve();};
            res.once('drain',done);res.once('close',done);
          });
        } else if(view==='series'){
          const value=q.metric==='wallMs' ? e.wallMs : e.gpus?.find(g=>g.index===Number(q.gpu??e.primary))?.[q.metric||'memUsed'];
          if(!Number.isFinite(value)) continue;
          const t=Math.floor((e.tsMs-Math.max(from,meta.start))/width)*width+Math.max(from,meta.start);
          const b=bins.get(t)||{t,min:value,max:value,first:value,count:0};
          b.last=value;b.count++;b.min=Math.min(b.min,value);b.max=Math.max(b.max,value);bins.set(t,b);
        } else {
          events.push(e);
          if(events.length>=limit) break;
        }
      }
      if(view==='export') return res.end();
      if(view==='series') return res.json([...bins.values()]);
      const hasMore=events.length===limit && next<meta.cursor;
      res.json({meta,events,nextCursor:hasMore?next:meta.cursor,hasMore});
    }catch(err){if(!res.headersSent) res.sendStatus(err.code==='ENOENT'?404:500);else res.end();}
  });
  return {active,
    start(job,kind,prepared){
      if(!['light','detail'].includes(prepared.perf?.mode)) return;
      try{
        const run=new Run(root,job,kind,prepared,notify);
        active.set(job,run);
        return run;
      }catch(e){console.warn('performance unavailable',e.message);}
    },
    sample(frame){
      for(const run of active.values()) run.tick(frame).catch(e=>console.warn('performance sample',e.message));
    },
    finish(run,status){
      if(!run) return;
      active.delete(run.meta.job);
      run.finish(status).catch(e=>console.warn('performance end',e.message));
    }
  };
}
module.exports={install,Run,records};
