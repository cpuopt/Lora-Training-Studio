const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { EventEmitter } = require('node:events');
const { monitoring } = require('../lib/perf/settings');

test('Anima defaults and Krea legacy options stay independent', () => {
  const c = { krea2_arguments: { perf_mode: 'light' } };
  assert.equal(monitoring(c,'anima').mode,'off');
  assert.equal(monitoring(c,'krea2').mode,'light');
  for (const invalid of [{perf_mode:'detailed'}, {perf_start_step:-1}, {perf_start_step:1e9+1}, {unknown:1}]) {
    assert.throws(() => monitoring({performance_arguments:invalid},'anima'));
  }
});

// Exercise the real launch/close handlers with in-memory config, logs and child.
for (const outcome of ['completed','failed','stopped']) {
  test('Anima shell telemetry closes once on ' + outcome, () => {
    const source = fs.readFileSync(path.join(__dirname,'../server.js'),'utf8');
    const launch = source.slice(source.indexOf('function startTrainingJob('),
      source.indexOf("app.get('/api/jobs/:name/train/status'"));
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    const runningJobs = new Map(), finished = [];
    const run = { runId:'mock' };
    const noop = () => {};
    const raw = {gpu_ids:'2',performance_arguments:{perf_mode:'detail',perf_start_step:451}};
    const context = {
      runningJobs, path, persistentGenProcess:null, isWSL:false, isWindows:true, ROOT_DIR:'root',
      fs:{existsSync:()=>true, readFileSync:()=>raw, writeFileSync:noop,
        createWriteStream:()=>Object.assign(new EventEmitter(),{write:noop,end:noop})},
      TOML:{parse:x=>x,stringify:JSON.stringify}, console:{log:noop},
      getJobPath:()=> 'job', getArchForJob:()=>({id:'anima',scripts:{train:'anima_train.py'}}),
      getGlobalConfig:()=>({}), buildTrainingConfig:()=>({training_arguments:{}}), snapshotSamplePrompts:noop,
      animaLuminaEnvironmentPath:noop, toNativePath:noop, getVenvPaths:()=>({}), buildLaunchConfig:()=>({}),
      buildEnvVar:noop, normalizeLogLanguage:noop, buildShellScript:noop,
      broadcastStatus:noop, broadcastLog:noop, finishTrainingJob:noop,
      performanceSettings:monitoring,
      perfMonitor:{
        start(name,kind,prepared) {
          assert.deepEqual([name,kind,prepared.gpuIds,prepared.perf.mode,prepared.perf.start],
            ['demo','training','2','detail',451]);
          prepared.perfEnv={K2_PERF_DIR:'test-run'};
          return run;
        },
        finish(owner,status){assert.equal(owner,run);finished.push(status);}
      },
      spawnShell(script,cwd,env){assert.equal(env.K2_PERF_DIR,'test-run');return child;}
    };
    vm.runInNewContext(launch,context);
    assert.equal(context.startTrainingJob('demo').success,true);
    if (outcome==='stopped') runningJobs.get('demo').stopPending=Promise.resolve();
    if (outcome==='failed') child.emit('error',new Error('spawn failed'));
    child.emit('close',outcome==='completed'?0:1);
    assert.deepEqual(finished,[outcome]);
  });
}
