"""Test-only restart: immutable training assets, frozen evaluator, no training entry."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time,traceback
from audit_utils import *
from config_interface import read_protocol
B=OUT/'batch_20261102_190048_513116'
def immutable():
 return {str(q):sha(q) for base in [B/'checkpoints',B/'configs'] for q in base.rglob('*') if q.is_file()}|{str(B/'training_state.json'):sha(B/'training_state.json')}
def readonly_load(directory,config,batch,completed_allowed=True):
 import torch
 d=pathlib.Path(directory);h=sha(d/'last.pt');receipts=[read(q) for q in (d/'receipts').glob('*.json')]
 need(sum(r['sha256']==h for r in receipts)==1,'Final receipt mismatch')
 state=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
 need(state['current_epoch']==300 and state['global_step']==208800,'Not completed final300')
 need(state['configuration']==config and state['configuration_sha256']==digest(config),'Frozen configuration mismatch')
 need(state['seed']==config['seed'] and state['dr_radial_mask'] is True,'Seed/Mask mismatch')
 for k in ['source_hashes','split_identity','normalization_identity']:need(state[k]==config[k],'Identity mismatch: '+k)
 need(all(torch.isfinite(v).all().item() for v in state['model_state_dict'].values()),'Nonfinite model')
 need(state['dataloader_generator_state'] and state['rng'] and state['engine'],'Missing full state')
 need(read(d/'TRAINING_COMPLETE.json')['checkpoint_sha256']==h,'Completion SHA mismatch')
 return state
def guard_training():
 protected=B/'checkpoints'
 def audit(event,args):
  values=[]
  if event=='open' and not isinstance(args[0],int):
   flags=args[2];mode=args[1]
   if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC) or isinstance(mode,str) and any(c in mode for c in 'wax+'):values=[args[0]]
  elif event in ('os.rename','os.remove','os.rmdir','os.mkdir','os.link','os.symlink','os.chmod','os.truncate'):values=args[:2] if event in ('os.rename','os.link','os.symlink') else args[:1]
  for v in values:
   if isinstance(v,(str,bytes,os.PathLike)):
    q=pathlib.Path(os.fsdecode(v)).resolve()
    need(not(q==protected or protected in q.parents or q==B/'training_state.json' or B/'configs' in q.parents),'Training asset write blocked: '+str(q))
 sys.addaudithook(audit)
def preflight(attempt):
 p=read_protocol(B,'test')
 from data_access import barrier
 barrier(B,p)
 from runtime_env import bootstrap
 T,_=bootstrap(B,cpu=True,stage='test');T.set_num_threads(1);guard_training()
 from train_mask import configuration
 split=read(p['split_manifest']);rows=[]
 for seed in SEEDS:
  pr=p['original_protocols'][str(seed)];binding=p['bindings'][str(seed)]
  need(pr['formal_Test_checkpoint']=='FINAL_EPOCH300_ONLY' and binding['epoch']==300,'Original selection unclear')
  cfg=configuration(p,seed,'cuda:0',300,696,False);st=readonly_load(B/'checkpoints'/('seed_'+str(seed)),cfg,B)
  d=B/'checkpoints'/('seed_'+str(seed));best=T.load(d/'best_val.pt',map_location='cpu',weights_only=True);bh=sha(d/'best_val.pt')
  need(best['current_epoch']==st['best_epoch'] and best['seed']==seed and best['configuration']==cfg,'Best identity mismatch')
  need(any(read(q)['sha256']==bh and read(q)['epoch']==st['best_epoch'] for q in (d/'receipts').glob('*.json')),'Best receipt mismatch')
  old=read(binding['prediction'])
  need(len(old)==5572 and [r['index'] for r in old]==list(range(5572)),'Original Test row count/order invalid')
  need([(r['jid'],r['raw_pos']) for r in old]==list(zip(split['test_jids'],split['test_raw_positions'])),'Test ID/raw_pos mismatch')
  need(len({r['jid'] for r in old})==5572 and len({r['raw_pos'] for r in old})==5572,'Duplicate Test identity')
  need(binding['normalization']==p['normalization']==pr['normalization'],'Normalization mismatch')
  rows.append(dict(seed=seed,epoch=300,checkpoint_sha256=sha(d/'last.pt'),best_sha256=bh,best_epoch=st['best_epoch'],test_rows=5572,ordered_identity_sha256=digest([(r['index'],r['jid'],r['raw_pos'],r['target'],r['normalized_target']) for r in old])))
 result=dict(status='PASS_CPU_PROTOCOL_AND_CHECKPOINT',selection='FINAL_EPOCH300_ONLY',normalization=p['normalization'],seeds=rows,training_assets=immutable(),frozen_source_sha256=p['code_sha256'],restart_source_sha256=sha(__file__),old_failed_test_log_sha256=sha(B/'logs/seed_42/test.log'))
 write(attempt/'PREFLIGHT.json',result,B,True);print('PREFLIGHT_PASS',flush=True)
def worker(seed,attempt):
 p=read_protocol(B,'test');guard_training()
 import checkpoint_manager
 checkpoint_manager.load=readonly_load
 from evaluate_mask import evaluate
 evaluate(B,seed)
 before=read(attempt/'PREFLIGHT.json')['training_assets'];need(immutable()==before,'Training assets changed')
def finish(attempt):
 guard_training()
 import audit_utils
 original=audit_utils.write
 def preserved(path,*args,**kwargs):
  if pathlib.Path(path)==B/'training_state.json':return
  return original(path,*args,**kwargs)
 audit_utils.write=preserved
 from evaluate_mask import final_audit
 need(immutable()==read(attempt/'PREFLIGHT.json')['training_assets'],'Training assets changed')
 final_audit(B)
 write(attempt/'TRAINING_ASSETS_UNCHANGED.json',dict(status='PASS',files=immutable()),B,True)
def controller(attempt):
 from orchestrate import gpu_check
 with (B/'run.lock').open('a+') as runlock,open(LOCK,'r') as gpulock:
  fcntl.flock(runlock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpulock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   gpu_check()
   def child(args,name,cpu=False):
    env=dict(os.environ)
    if cpu:env['CUDA_VISIBLE_DEVICES']='-1'
    with (attempt/name).open('x') as out:r=subprocess.run([PY,'-B',__file__,*args,'--attempt',str(attempt)],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=env)
    need(r.returncode==0,'Stopped without retry: '+name)
   child(['--preflight'],'preflight.log',True)
   # Tiny CUDA access check; actual physical binding recorded before final Test.
   child(['--probe'],'gpu_access.log')
   for seed in SEEDS:
    gpu_check()
    done=B/'predictions'/('seed_'+str(seed))/'TEST_COMPLETE.json'
    if done.exists():
     for q,h in read(done)['artifacts'].items():need(sha(q)==h,'Existing Test artifact changed')
     continue
    write(attempt/('seed_'+str(seed)+'_ATTEMPT.json'),dict(seed=seed,started=now(),protocol='NORMAL_MASK_TRUE_FINAL300',previous_failed_outputs_preserved=True),B,True)
    write(B/'test_state.json',dict(status='RUNNING_TEST_ONLY',active_seed=seed,attempt=str(attempt),started=now()),B)
    child(['--worker',str(seed)],'seed_'+str(seed)+'_test.log')
    need(immutable()==read(attempt/'PREFLIGHT.json')['training_assets'],'Training mutation detected')
    gpu_check()
   child(['--finish'],'final_audit.log',True)
   write(attempt/'COMPLETE_TEST_ONLY.json',dict(status='COMPLETE',timestamp=now()),B,True)
  except BaseException as e:
   write(attempt/'STOP_REPORT.json',dict(status='STOPPED_NO_AUTO_RETRY',error=repr(e),traceback=traceback.format_exc(),timestamp=now()),B,True);raise
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--probe',action='store_true');ap.add_argument('--worker',type=int,choices=SEEDS);ap.add_argument('--finish',action='store_true');ap.add_argument('--controller',action='store_true');ap.add_argument('--attempt',required=True);a=ap.parse_args();attempt=inside(pathlib.Path(a.attempt),B)
 if a.preflight:preflight(attempt)
 elif a.probe:
  from orchestrate import gpu_check
  gpu_check()
  from runtime_env import bootstrap,verify_cuda_pid,environment
  T,_=bootstrap(B,cpu=False,stage='test');verify_cuda_pid(T,B);T.ones(8,device='cuda:0').sum().item();T.cuda.synchronize();write(attempt/'GPU_ACCESS.json',dict(status='PASS',environment=environment(T),uuid=GPU),B,True)
 elif a.worker is not None:worker(a.worker,attempt)
 elif a.finish:finish(attempt)
 elif a.controller:controller(attempt)
 else:raise RuntimeError('Explicit Test-only mode required')
if __name__=='__main__':main()
