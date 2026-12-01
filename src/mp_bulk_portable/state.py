"""Atomic immutable commits, strict loading and original rolling2/best5 retention."""
from .common import *
import torch as T,numpy as np,random,os
def pack(x):
 if x is T.optim.lr_scheduler.OneCycleLR._annealing_cos:return {'__onecycle_anneal__':'cos'}
 if isinstance(x,np.ndarray):return {'__ndarray__':True,'dtype':str(x.dtype),'data':x.tolist()}
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:pack(v) for k,v in x.items()}
 if isinstance(x,tuple):return tuple(pack(v) for v in x)
 if isinstance(x,list):return [pack(v) for v in x]
 return x
def unpack(x):
 if isinstance(x,dict) and x.get('__onecycle_anneal__')=='cos':return T.optim.lr_scheduler.OneCycleLR._annealing_cos
 if isinstance(x,dict) and x.get('__ndarray__') is True:return np.asarray(x['data'],dtype=x['dtype'])
 if isinstance(x,dict):return {k:unpack(v) for k,v in x.items()}
 if isinstance(x,tuple):return tuple(unpack(v) for v in x)
 if isinstance(x,list):return [unpack(v) for v in x]
 return x
def rng():
 return dict(python=random.getstate(),numpy=np.random.get_state(),torch=T.get_rng_state(),cuda=T.cuda.get_rng_state_all() if T.cuda.is_initialized() else [])
def restore_rng(x):
 random.setstate(x['python']);np.random.set_state(x['numpy']);T.set_rng_state(x['torch'])
 if x['cuda']:T.cuda.set_rng_state_all(x['cuda'])
def finite_state(x):
 if T.is_tensor(x):require(bool(T.isfinite(x).all()),'Nonfinite checkpoint tensor')
 elif isinstance(x,dict):
  for v in x.values():finite_state(v)
 elif isinstance(x,(list,tuple)):
  for v in x:finite_state(v)
def save_new(path,obj):
 path=within(path);require(not path.exists(),'No checkpoint overwrite')
 tmp=path.with_name(path.name+'.partial')
 with tmp.open('xb') as f:T.save(pack(obj),f);f.flush();os.fsync(f.fileno())
 tmp.rename(path)
def load(path):
 return unpack(T.load(path,map_location='cpu',weights_only=True))
def receipt_chain(run):
 run=within(run);commits=sorted((run/'checkpoints').glob('epoch_*/COMMIT.json'))
 prev=None;rows=[]
 for i,p in enumerate(commits,1):
  r=read(p);require(r['epoch']==i and r['global_step']==i*r['steps_per_epoch'] and r['previous_receipt_SHA256']==prev,'Non-contiguous commit chain')
  state=p.parent/'state.pt'
  if state.exists():require(sha(state)==r['state_SHA256'],'Checkpoint integrity failure')
  else:
   retire=p.parent/'RETIRED.json';require(retire.exists() and read(retire)['state_SHA256']==r['state_SHA256'],'Unexplained checkpoint missing')
  prev=sha(p);rows.append((p,r))
 return rows
def commit(run,epoch,state,metrics,steps,best,allow_retire=True):
 parent=within(run)/'checkpoints';parent.mkdir(exist_ok=True)
 final=parent/('epoch_'+str(epoch).zfill(3));require(not final.exists(),'Existing committed epoch; no overwrite')
 d=parent/('.pending_epoch_'+str(epoch)+'_'+now());d.mkdir()
 finite_state(state['model']);finite_state(state['optimizer'])
 state['metrics']=metrics;state['best']=best
 save_new(d/'state.pt',state)
 chain=receipt_chain(run);require(len(chain)==epoch-1,'Epoch already committed or missing')
 r=dict(epoch=epoch,global_step=state['global_step'],steps_per_epoch=steps,state_SHA256=sha(d/'state.pt'),previous_receipt_SHA256=sha(chain[-1][0]) if chain else None,config_SHA256=state['config_SHA256'],metrics=metrics,selection='FINAL_EPOCH500_TEST;BestValidationSavedSeparately')
 write(d/'COMMIT.json',r)
 d.rename(final);d=final
 require(sha(d/'state.pt')==r['state_SHA256'],'Failed checkpoint post-write validation')
 if allow_retire:
  for p,old in chain[:-1]:
   cp=p.parent/'state.pt'
   if cp.exists():
    # Original upstream retention is2full states. Never retire any file outside this new run.
    write(p.parent/'RETIRED.json',dict(state_SHA256=sha(cp),retained_commit=True,reason='Original rolling2 retention',replaced_by_epoch=epoch))
    cp.unlink()
 return d/'state.pt'
def validate_resume(run,path,config_hash,arm,seed,steps=72,allow_fixture=False):
 run=within(run)
 identity=read(run/'RUN_IDENTITY.json');require(identity['kind']=='FORMAL_MP_BULK_PORTABLE_TRAINING' or allow_fixture and identity['kind']=='CPU_SYNTHETIC_FIXTURE','Synthetic/unknown checkpoint cannot resume formal training')
 path=Path(path).resolve();require(run in path.parents and path.name=='state.pt','Only this run formal checkpoint, not a test fixture')
 chain=receipt_chain(run)
 if chain:
  require(path==chain[-1][0].parent/'state.pt','Resume requires latest complete commit');r=chain[-1][1]
 else:
  require(path==run/'initial/state.pt','No committed epoch: explicit initial checkpoint required');r=read(run/'initial/COMMIT.json')
 require(sha(path)==r['state_SHA256'],'Checkpoint hash mismatch')
 s=load(path)
 require(s['arm']==arm and s['seed']==seed and s['config_SHA256']==config_hash,'Wrong task/config')
 require(s['epoch']*steps==s['global_step']==r['global_step'] and s['scheduler']['last_epoch']==s['global_step'] and s['scheduler']['_step_count']==s['global_step']+1,'Step/scheduler discontinuity')
 require(s['trainer']['iteration']==s['global_step'] and 'engine_seed' in s and 'rng' in s,'Missing engine/RNG state')
 finite_state(s['model']);finite_state(s['optimizer'])
 if identity['kind']=='FORMAL_MP_BULK_PORTABLE_TRAINING':
  require(len(s['rng']['cuda'])==1,'Formal CUDA RNG state incomplete')
  if s['global_step']:
   expected=read(HERE/'OPTIMIZER_STATE_SCHEMA.json')[arm]['active_optimizer_state_ids']
   require(sorted(s['optimizer']['state'])==expected,'Incomplete AdamW active-state coverage')
 for v in s['optimizer']['state'].values():
  require(set(['step','exp_avg','exp_avg_sq'])<=set(v),'AdamW moments missing')
  require(v['exp_avg'].shape==v['exp_avg_sq'].shape,'AdamW moment shape mismatch')
  require(int(v['step'])==s['global_step'],'AdamW update counter mismatch')
 return s
