"""Preflight, detached sequential execution and same-Batch resume controller."""
import argparse,fcntl,json,os,pathlib,shutil,subprocess,sys,time,traceback
from audit_utils import *
from config_interface import *
def gpu_check():
 need(os.environ.get('CUDA_VISIBLE_DEVICES')=='1' and os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','GPU1 environment required')
 mapping=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=index,uuid,name,memory.total,memory.used','--format=csv,noheader'],text=True).strip()
 need([s.strip() for s in mapping.split(',')][:2]==['1',GPU],'Physical GPU1 UUID/index mismatch')
 busy=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
 need(not busy,'GPU1 occupied; stop without killing/switching/retrying. PIDs: '+busy);return mapping
def child(batch,script,args,log,fd=None,cpu=False):
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
 if cpu:env['CUDA_VISIBLE_DEVICES']='-1'
 target=inside(log,batch);target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('a',buffering=1) as output:
  output.write('\nATTEMPT '+now()+'\n');output.flush()
  result=subprocess.run([PY,'-B',str(CODE/script),*args],env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,pass_fds=(() if fd is None else (fd,)))
 need(result.returncode==0,'Worker failed: '+script+' exit='+str(result.returncode)+' log='+str(target))
def preflight(batch=None):
 need(batch is not None,'Specify the existing --batch; recovery must not create a replacement Batch')
 p=read_protocol(batch);batch=batch_path(batch)
 # Keep prior failed canonical reports immutable before continuing the same Batch.
 attempt=batch/'preflight_attempts'/str(time.time_ns());attempt.mkdir(parents=True,exist_ok=False)
 for name in ('PREFLIGHT_STATUS.json','PREFLIGHT.md'):
  q=batch/name
  if q.exists():shutil.copyfile(q,attempt/name)
 write(attempt/'SOURCE_AT_ENTRY.json',source_files(),batch,True)
 need(not any((batch/'checkpoints').glob('seed_*/last.pt')),'Formal checkpoints exist; do not repeat preflight')
 # Static/dynamic receipts remain explicitly incomplete until all checks pass.
 write(batch/'PREFLIGHT_STATUS.json',dict(status='RUNNING',started=now()),batch)
 try:
  for q in CODE.rglob('*.py'):compile(q.read_text(),str(q),'exec')
  subprocess.run(['bash','-n',str(CODE/'run_all.sh')],check=True)
  if (batch/'CPU_ACCEPTANCE.json').exists():
   need(read(batch/'CPU_ACCEPTANCE.json').get('source_hashes')==source_files(),'Completed CPU receipt/source mismatch; stop for review')
  else:child(batch,'acceptance.py',['--batch',str(batch)],batch/'logs'/'cpu_acceptance.log',cpu=True)
  need(read(batch/'CPU_ACCEPTANCE.json')['status']=='PASS','CPU acceptance failed')
  p=read(batch/'MASK_PROTOCOL.json');p['code_sha256']=source_files();write(batch/'MASK_PROTOCOL.json',p,batch)
  with open(LOCK,'r') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);mapping=gpu_check()
   write(batch/'GPU_MAPPING_PREFLIGHT.json',dict(mapping=mapping,timestamp=now()),batch)
   child(batch,'acceptance.py',['--batch',str(batch),'--gpu'],batch/'logs'/'gpu_smoke.log',fd=lock.fileno())
   gpu_check()
  need(read(batch/'GPU_SMOKE.json')['status']=='PASS','GPU smoke failed')
  p=read_protocol(batch);identity=identity_audit(p);write(batch/'SPLIT_IDENTITY_AUDIT.json',identity,batch)
  write(batch/'SOURCE_HASH_MANIFEST.json',dict(authored_and_generated_code=p['code_sha256'],frozen_authority=p['authority_sha256'],mask_protocol_sha256=sha(batch/'MASK_PROTOCOL.json'),generated_source_registry=read(batch/'GENERATED_SOURCE_REGISTRY.json')),batch)
  lines=['# DR-Mask PREFLIGHT','PASS','Code: '+str(CODE),'Batch: '+str(batch),'GPU1 UUID: '+GPU,'Original protocol:300 epochs/AdamW/OneCycle/maxlr0.0008/wd1e-5/batch64/workers10, original Ignite order; final300 only','CPU/backward/defaultFalse equivalence/strict historical checkpoint loads/parameter count3026881: PASS','Mask residual-only zero/shared path/variable graph sizes/finite gradients: PASS','Continuous4 vs interrupted2+resume4 full model/optimizer/scheduler/RNG/engine/order equality: PASS','10-worker initialization random-signature reproducibility and abstract Unix tensor transport: PASS','Corrupt/config-mismatched checkpoint refusal and partial-temp retention: PASS','Train/Val/Test ID/raw_pos/split SHA and frozen train normalization: PASS (Test labels not read)','Test loader/metric runtime guard and all-seed barrier: PASS','Python/Shell/JSON/import/output paths/GPU1 visibility/shared lock: PASS','PyG generated program sources stay in CODE/generated; filesystem caches/checkpoints stay in Batch','Linux abstract sockets are kernel IPC resources, not files outside Batch','No Test MAE/RMSE was computed during preflight/training','No automatic deletion; last/best canonical files use mandated atomic replacements','Storage estimate: '+json.dumps(p['storage']),'Unresolved issues: none in required preflight scope. GPU bitwise cross-run determinism is not promised by original protocol.']
  atomic_bytes(batch/'PREFLIGHT.md',('\n\n'.join(lines)+'\n').encode(),batch)
  write(batch/'PREFLIGHT_STATUS.json',dict(status='PASS',source_hash=digest(p['code_sha256']),mask_protocol_sha256=sha(batch/'MASK_PROTOCOL.json'),completed=now(),gpu_uuid=GPU),batch)
  print('PREFLIGHT_PASS '+str(batch),flush=True);return batch
 except BaseException as error:
  write(batch/'PREFLIGHT_STATUS.json',dict(status='FAIL',error=repr(error),traceback=traceback.format_exc(),timestamp=now()),batch)
  atomic_bytes(batch/'PREFLIGHT.md',('# PREFLIGHT FAIL\n\n'+traceback.format_exc()).encode(),batch)
  print('PREFLIGHT_FAIL '+str(batch),flush=True);raise
def find_batch(resume=False):
 found=[]
 for b in OUT.glob('batch_*'):
  if (b/'PREFLIGHT_STATUS.json').exists() and read(b/'PREFLIGHT_STATUS.json')['status']=='PASS' and not(b/'COMPLETE.json').exists():
   state=read(b/'training_state.json')
   if resume or state['status']=='PREFLIGHT':found.append(b)
 need(len(found)==1,'Specify --batch: ambiguous/no eligible Batch');return found[0]
def launch(batch,resume):
 p=read_protocol(batch);status=read(batch/'PREFLIGHT_STATUS.json')
 need(status['status']=='PASS' and status['mask_protocol_sha256']==sha(batch/'MASK_PROTOCOL.json'),'Preflight missing/stale')
 if not resume:need(read(batch/'training_state.json')['status']=='PREFLIGHT','Existing run: use --resume')
 owner=batch/'RUNNING_OWNER.json'
 if owner.exists():
  pid=read(owner).get('pid')
  if pid:
   try:os.kill(pid,0);raise RuntimeError('Controller already alive: '+str(pid))
   except ProcessLookupError:pass
 need(not(batch/'COMPLETE.json').exists(),'Completed experiment cannot rerun')
 log=batch/'logs'/('controller_'+str(time.time_ns())+'.log')
 with log.open('x') as stream:
  proc=subprocess.Popen([PY,'-B',str(CODE/'orchestrate.py'),'--execute','--batch',str(batch),*(['--resume'] if resume else [])],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
 write(owner,dict(pid=proc.pid,started=now(),log=str(log),session_independent=True,mechanism='Popen(start_new_session=True), stdin=/dev/null; tmux unavailable'),batch)
 print(json.dumps(dict(status='FORMAL_PIPELINE_LAUNCHED',batch=str(batch),pid=proc.pid,log=str(log))),flush=True)
def execute(batch,resume=False):
 p=read_protocol(batch);need(read(batch/'PREFLIGHT_STATUS.json')['status']=='PASS','Preflight failed')
 with (batch/'run.lock').open('a+') as run_lock:
  fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with open(LOCK,'r') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   try:
    for seed in SEEDS:
     directory=batch/'checkpoints'/('seed_'+str(seed))
     if (directory/'TRAINING_COMPLETE.json').exists():
      d=read(directory/'TRAINING_COMPLETE.json');need(d['epochs']==300 and d['dr_radial_mask'] and sha(directory/'last.pt')==d['checkpoint_sha256'],'Completed seed invalid');continue
     gpu_check();need(shutil.disk_usage(OUT).free>=p['storage']['required_free_bytes'],'Measured storage budget no longer available')
     state=read(batch/'training_state.json');state.update(status='TRAINING',active_seed=seed,updated=now());write(batch/'training_state.json',state,batch)
     args=['--batch',str(batch),'--seed',str(seed),'--lock-fd',str(lock.fileno())]
     if (directory/'last.pt').exists():need(resume,'Unexpected prior checkpoint');args+=['--resume']
     child(batch,'train_mask.py',args,batch/'logs'/('seed_'+str(seed))/'train.log',fd=lock.fileno())
     gpu_check()
    from data_access import barrier
    barrier(batch,p)
    write(batch/'test_state.json',dict(status='READY_ALL_THREE_TRAINED',started=now(),checkpoint_sha256={str(s):sha(batch/'checkpoints'/('seed_'+str(s))/'last.pt') for s in SEEDS}),batch)
    for seed in SEEDS:
     done=batch/'predictions'/('seed_'+str(seed))/'TEST_COMPLETE.json'
     if done.exists():
      for q,h in read(done)['artifacts'].items():need(sha(q)==h,'Completed Test asset changed')
      continue
     gpu_check();write(batch/'test_state.json',dict(status='RUNNING',active_seed=seed,started=now()),batch)
     child(batch,'evaluate_mask.py',['--batch',str(batch),'--seed',str(seed)],batch/'logs'/('seed_'+str(seed))/'test.log',fd=lock.fileno())
     gpu_check()
    child(batch,'evaluate_mask.py',['--batch',str(batch),'--final-audit'],batch/'logs'/'final_audit.log',cpu=True)
    print('COMPLETE '+str(batch),flush=True)
   except BaseException as error:
    write(batch/'STOP_REPORT.json',dict(status='INTERRUPTED_OR_FAILED_RESUME_SAME_BATCH',error=repr(error),traceback=traceback.format_exc(),timestamp=now()),batch)
    state=read(batch/'training_state.json');state.update(status='INTERRUPTED_OR_FAILED',error=repr(error));write(batch/'training_state.json',state,batch)
    raise
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--run',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--execute',action='store_true');ap.add_argument('--batch');a=ap.parse_args()
 if a.execute:execute(batch_path(a.batch),a.resume);return
 need(sum([a.preflight,a.run,a.resume])==1,'Choose --preflight/--run/--resume')
 if a.preflight:preflight(batch_path(a.batch) if a.batch else None);return
 batch=batch_path(a.batch) if a.batch else find_batch(a.resume);launch(batch,a.resume)
if __name__=='__main__':main()
