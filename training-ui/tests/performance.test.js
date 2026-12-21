const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');
const express=require('express');
const {once}=require('node:events');
const {Rules}=require('../lib/perf/rules');
const {install}=require('../lib/perf/monitor');
const K=require('../shared/krea2');

test('legacy defaults, mode whitelist and step boundaries',()=>{
  const c=K.defaults();
  K.validate(c);
  c.krea2_arguments.perf_mode='detail';
  c.krea2_arguments.perf_start_step=451;
  K.validate(c);
  c.krea2_arguments.perf_start_step=-1;
  assert.throws(()=>K.validate(c));
  c.krea2_arguments.perf_start_step=0;
  c.krea2_arguments.perf_mode='always';
  assert.throws(()=>K.validate(c));
});
const frame=tsMs=>({type:'resource',tsMs,gpuTs:tsMs,gpus:[{index:0,memTotal:16384,memUsed:16000}],primary:0});
test('WAL readers see committed batches during contention, rollback keeps cursor and events together',async t=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'perf-publish-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const {Run}=require('../lib/perf/monitor');
  const run=new Run(root,'test','training',{perf:{mode:'light',start:0}},()=>{});
  const sql=require('../lib/perf/sqlite');
  const db=new (require('node:sqlite').DatabaseSync)(sql.file(run.dir));
  try {
    assert.equal(db.prepare('PRAGMA journal_mode').get().journal_mode,'wal');
    run.add(frame(100));run.flush();await run.chain;
    db.exec('BEGIN IMMEDIATE');
    run.add(frame(200));run.flush();
    await new Promise(resolve=>setTimeout(resolve,30));
    assert.equal(sql.readMeta(run.dir).cursor,1);
    db.exec('ROLLBACK');
    await run.chain;
    assert.equal(sql.readMeta(run.dir).cursor,2);
    await assert.rejects(run.writer.append([3,2].map(cursor=>({...frame(300),cursor})),{cursor:3}));
    assert.equal(db.prepare('SELECT count(*) n FROM events').get().n,2);
    assert.equal(sql.readMeta(run.dir).cursor,2);
    const rows=[];
    for await(const e of sql.records(run.dir,2,0,150,300,'resource'))rows.push(e.cursor);
    assert.deepEqual(rows,[2]);
    assert.equal(fs.existsSync(path.join(run.dir,'manifest.json')),false);
  } finally {db.close();await run.finish('completed');}
  assert.equal(sql.readMeta(run.dir).status,'completed');
});
test('legacy history remains readable and migrates once with unpublished trailing events',async t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'perf-legacy-'));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const {records}=require('../lib/perf/monitor');
  const {migrate}=require('../scripts/migrate-perf-wal');
  const meta={runId:path.basename(dir),status:'completed',cursor:1};
  const original=JSON.stringify(meta);
  fs.writeFileSync(path.join(dir,'manifest.json'),original);
  fs.writeFileSync(path.join(dir,'events-00000000.jsonl'),[1,2].map(cursor=>JSON.stringify({...frame(cursor),cursor})).join('\n'));
  const before=[];
  for await(const row of records(dir,meta))before.push(row.cursor);
  assert.deepEqual(before,[1]);
  await migrate(dir);
  assert.equal(await migrate(dir),'already migrated');
  const after=[];
  for await(const row of records(dir,require('../lib/perf/sqlite').readMeta(dir)))after.push(row.cursor);
  assert.deepEqual(after,[1,2]);
  assert.equal(fs.readFileSync(path.join(dir,'manifest.json'),'utf8'),original);
});
test('open step vs preview and memory pressure; retain real slow steps',()=>{
  const r=new Rules();
  for(let i=1;i<=30;i++)r.update({type:'step',bucket:'a',wallMs:10000,step:i});
  r.update({type:'stage',phase:'data_wait',step:31,tsMs:0});
  r.update({type:'shape',bucket:'a'});
  r.update({type:'stage',phase:'backward',tsMs:1000});
  for(let i=57;i<63;i++)r.update(frame(i*1000));
  assert.deepEqual(r.summary().alerts,['R01','R03']);
  assert.equal(r.summary().n,30);
  r.update({type:'stage',phase:'idle',tsMs:70000});
  r.update({type:'step',step:31,wallMs:70000,bucket:'a'});
  for(let i=0;i<6;i++){
    r.update({type:'stage',phase:'vae',tsMs:71000+i*2000});
    r.update({type:'stage',phase:'write',tsMs:72000+i*2000});
  }
  r.update({type:'stage',phase:'vae',tsMs:85000});
  r.update(frame(200000));
  assert.ok(r.open.has('R05')&&!r.open.has('R01'));
  assert.equal(r.summary().max,70000);
  for(let i=0;i<10;i++)r.update({...frame(201000+i*1000),gpus:[{index:0,memUsed:12000,memTotal:16384}]});
  assert.ok(!r.open.has('R03'));
});
test('slow buckets, late timing, telemetry gaps and OOM',()=>{
  const r=new Rules();
  for(let i=0;i<30;i++)r.update({type:'step',step:i,bucket:'a',wallMs:i>=27?20000:10000});
  assert.ok(r.open.has('R02'));
  for(let i=25;i<30;i++)r.update({type:'gpu',measuredStep:i,gpuMs:{wait_bwd:6000},waits:1});
  assert.ok(r.open.has('R04'));
  for(let i=0;i<5;i++)r.update({type:'step',step:30+i,bucket:'a',wallMs:10000});
  assert.ok(!r.open.has('R02'));
  for(let i=0;i<3;i++)r.update({...frame(i),gpus:[]});
  assert.ok(r.open.has('R06'));
  r.update({type:'allocator',oomDelta:1});
  assert.ok(r.open.has('R07'));
});
test('WDDM shared memory paging confirmation (R08) and recovery',()=>{
  const r=new Rules();
  r.update({type:'stage',phase:'forward',step:1,tsMs:1000});
  // Learn normal training power (~200W) and shared memory baseline (1 GiB) with healthy VRAM headroom
  for(let i=0;i<8;i++){
    r.update({type:'resource',tsMs:2000+i*1000,gpuTs:2000+i*1000,primary:0,
      gpus:[{index:0,memTotal:16384,memUsed:14500,util:85,powerDraw:200,pcieRxMBps:500,pcieTxMBps:200}],
      process:{sharedBytes:1024**3}});
  }
  assert.ok(!r.open.has('R08'));
  // Simulate WDDM spill: low VRAM + sharedBytes jump (+0.55 GiB) + 100% util with 75W power collapse + high PCIe
  let r08Reason='', r03Reason='';
  for(let i=0;i<6;i++){
    for(const a of r.update({type:'resource',tsMs:12000+i*1000,gpuTs:12000+i*1000,primary:0,
      gpus:[{index:0,memTotal:16384,memUsed:15900,util:100,powerDraw:75,pcieRxMBps:9000,pcieTxMBps:2500}],
      process:{sharedBytes:Math.round(1.55*1024**3)}})){
      if(a.code==='R08'&&a.on) r08Reason=a.reason;
      if(a.code==='R03'&&a.on) r03Reason=a.reason;
    }
  }
  assert.ok(r.open.has('R08'));
  assert.ok(r.open.has('R03'));
  assert.match(r08Reason,/确认 WDDM 显存换页/);
  assert.match(r03Reason,/共享显存换页特征/);
  // Recover when VRAM headroom returns
  for(let i=0;i<11;i++){
    r.update({type:'resource',tsMs:20000+i*1000,gpuTs:20000+i*1000,primary:0,
      gpus:[{index:0,memTotal:16384,memUsed:12000,util:80,powerDraw:195,pcieRxMBps:200,pcieTxMBps:100}],
      process:{sharedBytes:1024**3}});
  }
  assert.ok(!r.open.has('R08'));
  assert.ok(!r.open.has('R03'));
});
test('headless recording, partial lines, pagination, CSV, filters and isolation',async t=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'k2-perf-'));
  const app=express(),svc=install(app,root,x=>x,new Map());
  const server=app.listen(0,'127.0.0.1');
  await once(server,'listening');
  t.after(()=>{server.close();fs.rmSync(root,{recursive:true,force:true});});
  const prepared={perf:{mode:'light',start:0},gpuIds:'0'};
  const run=svc.start('demo','training',prepared);
  const url='http://127.0.0.1:'+server.address().port+'/api/jobs/demo/perf/';
  const file=path.join(run.dir,'trainer.jsonl');
  fs.writeFileSync(file,'{"type":"step","pid":'+process.pid);
  await run.tick(frame(Date.now()));
  assert.equal(run.rules.last,null);
  fs.appendFileSync(file,',"tsMs":'+Date.now()+',"wallMs":12345,"step":451,"bucket":"a"}\n');
  await run.tick(frame(Date.now()));
  for(let i=0;i<520;i++)run.add({type:'stage',phase:'vae',tsMs:Date.now()});
  await run.finish('completed');
  svc.active.clear();
  const [meta]=await (await fetch(url+'runs')).json();
  assert.equal(meta.last,451);
  const base=url+meta.runId;
  const page=await (await fetch(base+'/events?limit=2')).json();
  assert.ok(page.hasMore);
  assert.equal(page.events[1].step,451);
  const end=await (await fetch(base+'/events?afterCursor=512')).json();
  assert.equal(end.events[0].cursor,513);
  assert.equal(end.events.at(-1).type,'end');
  assert.match(await (await fetch(base+'/export?format=csv')).text(),/12345/);
  assert.equal((await (await fetch(base+'/series?metric=wallMs')).json())[0].max,12345);
  assert.equal((await fetch(base.replace('/demo/','/other/')+'/events')).status,404);
  assert.equal((await fetch(base+'/events?limit=2000')).status,400);
});
