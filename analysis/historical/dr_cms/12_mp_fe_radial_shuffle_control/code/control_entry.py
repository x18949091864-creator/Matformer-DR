"""Independent manual two-arm entry. --check is stdlib-only, never queries GPU.

No automatic task queue or Test entry. Formal modes are for future user execution.
"""
from pathlib import Path
import argparse,copy,datetime,fcntl,hashlib,json,os,re,shutil,signal,sys,time
HERE=Path(__file__).resolve().parent;O=HERE.parent
CODE=Path(__import__('matformer_public.paths', fromlist=['location']).location('src', 'experiments/MP_FE_FiveTask_Batch32_v1'))
BASE=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'mp_fe_five_task_batch32_v1_runs/batch_20261105_182955_857701'))
GPU=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid();LOCK=__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/.dr_multiseed_gpu1.lock');RUNS=O/'formal_runs'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8')as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def check():
 f=read(O/'TRAINING_PROTOCOL_FREEZE.json');a=read(O/'CPU_PREFLIGHT_ACCEPTANCE.json')
 assert a['status']=='MP_FE_RADIAL_SHUFFLE_CPU_PREFLIGHT_PASS'
 static=read(O/'ENTRY_STATIC_ACCEPTANCE.json');assert static['status']=='PASS'
 for p,h in static['entry_hashes'].items():assert sha(p)==h,'Entry static evidence stale: '+p
 for p,h in a['tested_code_hashes'].items():assert sha(p)==h,'CPU evidence stale: '+p
 for p,x in f['source_bindings'].items():assert sha(p)==x['sha256'],'Frozen source/input changed: '+p
 assert f['decision']=='B'and f['seeds']==[123,42,2025]and f['parameters']==3026881
 assert f['execution']['physical_batch_size']==32 and f['execution']['gradient_accumulation_steps']==1 and f['optimizer_steps_total']==937500
 cache=read(O/'GRAPH_CACHE_REUSE_AUDIT.json')
 for part,count in [('train',60000),('validation',4992)]:
  with (BASE/'data'/('FE_'+part+'.jsonl')).open()as stream:
   rows=[json.loads(line)for line in stream]
  assert len(rows)==(60000 if part=='train'else 5000)
  missing=[i for i,r in enumerate(rows[:count])if not any((Path(root)/('raw_'+str(r['raw_pos'])+'.json.gz')).is_file()for root in cache['immutable_roots'])]
  assert not missing,'Consumed immutable graph cache missing: '+part+str(missing[:10])
 return f
def names(pair,seed):
 assert re.fullmatch(r'[A-Za-z0-9_-]{1,48}',pair),'Unsafe pair ID';assert seed in [123,42,2025]
 root=RUNS.resolve();assert root==RUNS and O in root.parents,'Unsafe output root'
 return root/(pair+'_seed'+str(seed)+'_INIT'),{arm:root/(pair+'_seed'+str(seed)+'_'+arm)for arm in ['NORMAL','TRAIN_SHUFFLE']}
def prepare_pair(pair,seed):
 """Future explicit CPU preparation, creates fresh pair only; never starts training."""
 f=check();init,arms=names(pair,seed);assert not init.exists()and all(not q.exists()for q in arms.values()),'Pair exists: no overwrite or reinitialization'
 files=[BASE/'data/FE_train.jsonl',BASE/'data/FE_validation.jsonl',BASE/'audit/COMPRESSED_CACHE_INDEX.json',BASE/'GENERATED_SOURCE_REGISTRY.json',BASE/'normalization/FE.json']
 estimated=2*sum(q.stat().st_size for q in files)+3*3026881*4*4
 assert shutil.disk_usage(O).free>estimated*2,'Insufficient actual input/checkpoint reserve'
 RUNS.mkdir(exist_ok=True);init.mkdir();p0=read(BASE/'MP_TRAINING_PROTOCOL.json')
 for b in [init,*arms.values()]:
  b.mkdir(exist_ok=b==init);p=copy.deepcopy(p0);p['batch_dir']=str(b);p['jobs']=[dict(task='FE',model='DR',seed=seed)];p['shared_config']['output_dir']=str(b/'results');p['task_configs']['FE']['output_dir']=str(b/'results')
  p['immutable_graph_cache_roots']=[str(BASE/'graph_cache')]+p0.get('immutable_graph_cache_roots',[])
  for q in files:
   rel=q.relative_to(BASE);dest=b/rel;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copy2(q,dest);assert sha(dest)==sha(q)
  p['normalization_hashes']={str(b/'normalization/FE.json'):sha(b/'normalization/FE.json')}
  p['data_hashes']={str(b/'data'/q.name):sha(q)for q in files if q.parent.name=='data'}
  p['code_hashes'].update({str(q):sha(q)for q in HERE.glob('*.py')})
  p['forbidden_target_sources']=[*p0['forbidden_target_sources'],str(b/'data/FE_test.jsonl')]
  arm=next((k for k,v in arms.items()if v==b),'INIT')
  p['radial_control']=dict(pair_id=pair,seed=seed,arm=arm,initialization=str(init/'INITIALIZATION.pt'),normal_batch=str(arms['NORMAL']),shuffle_batch=str(arms['TRAIN_SHUFFLE']),pre_registration_SHA256=sha(O/'CONTROL_PRE_REGISTRATION.md'))
  put(b/'MP_TRAINING_PROTOCOL.json',p);put(b/'training_state.json',dict(status='NOT_STARTED',jobs={'FE_DR_seed'+str(seed):'NOT_STARTED'},epoch=0,global_step=0))
 # CPU-only bootstrap uses the existing immutable source registry. No GPU API called.
 sys.path[:0]=[str(CODE.parent.parent),str(CODE),str(CODE/'seed2025_supplement_v1')]
 import common;common.OUT=RUNS
 from runtime_env import bootstrap
 T,p=bootstrap(init,cpu=True,codegen=False,stage='paired_initialization')
 from train import seed_all
 import models
 from seed2025_dr_model import Pilot
 from ppaic_s1_pilot.resume_state import capture_rng
 models.DR=Pilot;seed_all(seed,'cpu');m=models.make('DR',p['model_config'],seed);assert sum(v.numel()for v in m.parameters())==3026881
 state=dict(seed=seed,model_config=p['model_config'],model=m.state_dict(),rng_after_init=capture_rng(T.Generator().manual_seed(seed),T.device('cpu')))
 with(init/'INITIALIZATION.pt').open('xb')as out:T.save(state,out);out.flush();os.fsync(out.fileno())
 common.write(init/'INIT_COMPLETE.json',dict(seed=seed,pair_id=pair,SHA256=sha(init/'INITIALIZATION.pt'),parameters=3026881,CPU_only=True,model_config=p['model_config']),init,True)
 assert not T.cuda.is_initialized();print('PAIR_PREPARED_NO_TRAINING',str(init),flush=True)
def train_one(pair,seed,arm,resume):
 f=check();init,arms=names(pair,seed);b=arms[arm];p=read(b/'MP_TRAINING_PROTOCOL.json');marker=read(init/'INIT_COMPLETE.json')
 assert marker['seed']==seed and marker['pair_id']==pair and sha(init/'INITIALIZATION.pt')==marker['SHA256']
 assert p['radial_control']['arm']==arm and p['radial_control']['pair_id']==pair
 for q,h in {**p['authority'],**p['code_hashes'],**p['normalization_hashes'],**p['data_hashes']}.items():assert sha(q)==h,'Config/source/input changed: '+q
 d=b/'checkpoints'/('FE_DR_seed'+str(seed))
 assert (d/'last.pt').exists()if resume else not d.exists(),'Wrong explicit start/resume mode'
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==GPU and os.environ.get('CUBLAS_WORKSPACE_CONFIG')is None,'Different GPU/CUBLAS environment'
 # Shared target GPU lock, then UUID-only boundary. No GPU0 dependency or polling.
 with open(LOCK,'a+')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  sys.path[:0]=[str(CODE.parent.parent),str(CODE),str(CODE/'seed2025_supplement_v1')]
  import common;common.OUT=RUNS
  from gpu_guard import boundary,verify_context
  before=boundary();attempt=b/'attempts'/('attempt_'+str(time.time_ns()));attempt.mkdir(parents=True)
  try:
   from runtime_env import bootstrap,environment
   T,bound=bootstrap(b,cpu=False,codegen=False,stage='radial_control_training');assert p==bound
   verify_context(T)
   assert not T.backends.cuda.matmul.allow_tf32 and T.backends.cudnn.allow_tf32 and T.backends.cudnn.enabled and not T.backends.cudnn.benchmark and not T.backends.cudnn.deterministic
   assert not T.are_deterministic_algorithms_enabled(),'Pre-engine flag differs; frozen Ignite enables warn-only determinism on GPU at STARTED'
   actual_env=environment(T)
   historical=read(O/'HISTORICAL_PAIRABILITY.json')['historical'][0]['runtime_records'][0]['value']
   assert actual_env['versions']==historical['versions'] and actual_env['cuda_build']==historical['cuda_build'],'Frozen software/CUDA build mismatch'
   common.write(attempt/'RUNTIME_ENVIRONMENT.json',actual_env,b,True)
   # Explicit model load audit also records actual CUDA RNG; second arm must match.
   from train import seed_all
   import models
   from seed2025_dr_model import Pilot
   models.DR=Pilot;seed_all(seed,'cuda:0')
   cuda_rng_SHA256=hashlib.sha256(T.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
   other=arms['TRAIN_SHUFFLE'if arm=='NORMAL'else'NORMAL']/'INITIAL_RUNTIME_BINDING.json'
   runtimebind=dict(seed=seed,initialization_SHA256=marker['SHA256'],cuda_initial_rng_SHA256=cuda_rng_SHA256,versions=environment(T)['versions'])
   if other.exists():assert read(other)==runtimebind,'Paired GPU initial RNG/runtime mismatch'
   if not (b/'INITIAL_RUNTIME_BINDING.json').exists():common.write(b/'INITIAL_RUNTIME_BINDING.json',runtimebind,b,True)
   from s12_adapter import Adapter
   adapter=Adapter(p,seed,arm,init/'INITIALIZATION.pt',audit_dir=attempt/'shuffle_audit').install()
   import checkpoint,train
   # Signals only request an epoch-boundary stop, after the atomic checkpoint commit.
   request={'stop':False}
   def signal_stop(*args):request['stop']=True
   signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)
   orig_save=checkpoint.save;orig_factory=__import__('ignite.engine',fromlist=['create_supervised_trainer']).create_supervised_trainer;engines=[]
   import ignite.engine as ie
   def factory(*args,**kwargs):
    e=orig_factory(*args,**kwargs);engines.append(e)
    @e.on(ie.Events.STARTED)
    def engine_environment(engine):
     assert T.are_deterministic_algorithms_enabled() and T.is_deterministic_algorithms_warn_only_enabled(),'Frozen Ignite warn-only GPU mode mismatch'
     common.write(attempt/'ENGINE_STARTED_ENVIRONMENT.json',environment(T),b,True)
    return e
   ie.create_supervised_trainer=factory
   def save(*args,**kwargs):
    h=orig_save(*args,**kwargs)
    if request['stop']or(b/'STOP').exists():engines[-1].terminate()
    return h
   checkpoint.save=save
   try:state=train.run(p,dict(task='FE',model='DR',seed=seed),d,device='cuda:0',epochs=500,resume=resume)
   finally:
    checkpoint.save=orig_save;ie.create_supervised_trainer=orig_factory;adapter.close()
    __import__('gc').collect()
   boundary(allow_pid=os.getpid());common.write(attempt/'RETURN_STATE.json',dict(epoch=state['epoch'],global_step=state['global_step'],checkpoint_SHA256=sha(d/'last.pt'),status='COMPLETE'if state['epoch']==500 else'PAUSED_AFTER_COMMIT',automatic_next_task=False,Test_run=False),b,True)
  except BaseException as exc:
   # Preserve the last committed epoch, all partial/attempt evidence and nonzero exit.
   if not(attempt/'STOP_REPORT.json').exists():
    common.write(attempt/'STOP_REPORT.json',dict(error=repr(exc),no_retry=True,no_GPU_switch=True,no_skip=True,last_checkpoint=str(d/'last.pt'),last_checkpoint_SHA256=sha(d/'last.pt')if(d/'last.pt').is_file()else None),b,True)
   raise
def main():
 a=argparse.ArgumentParser(allow_abbrev=False);g=a.add_mutually_exclusive_group(required=True);g.add_argument('--check',action='store_true');g.add_argument('--prepare-pair',action='store_true');g.add_argument('--start',action='store_true');g.add_argument('--resume',action='store_true');a.add_argument('--seed',type=int,choices=[123,42,2025]);a.add_argument('--arm',choices=['NORMAL','TRAIN_SHUFFLE']);a.add_argument('--pair-id');x=a.parse_args()
 if x.check:
  f=check();assert 'torch'not in sys.modules
  print(json.dumps(dict(status='CPU_DRY_RUN_PASS',decision='B_SIX_NEW_RUNS',training_parameters=f['execution'],run_order=['123 NORMAL','123 TRAIN_SHUFFLE','42 NORMAL','42 TRAIN_SHUFFLE','2025 NORMAL','2025 TRAIN_SHUFFLE'],output_root=str(RUNS),output_root_created=RUNS.exists(),GPU_queried=False,PyTorch_imported=False,formal_training_started=False),indent=2));return
 assert x.seed and x.pair_id
 if x.prepare_pair:prepare_pair(x.pair_id,x.seed)
 else:assert x.arm;train_one(x.pair_id,x.seed,x.arm,x.resume)
if __name__=='__main__':main()
