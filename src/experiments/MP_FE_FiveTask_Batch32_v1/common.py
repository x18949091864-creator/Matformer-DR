"""Shared paths, immutable protocol and atomic batch-confined publication."""
import pathlib,hashlib,json,os,uuid,datetime
ROOT=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('src', ''))
CODE=ROOT/'experiments/MP_FE_FiveTask_Batch32_v1'
OUT=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'mp_fe_five_task_batch32_v1_runs'))
PY=str(ROOT.parents[2]/'matformer_env/bin/python')
GPU=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
LOCK=__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/.dr_multiseed_gpu1.lock')
SEEDS=(42,123,3407)
def need(x,s):
 if not x:raise RuntimeError(s)
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def batch_path(p):
 p=pathlib.Path(p);need(p.is_absolute() and p.parent==OUT and p.resolve()==p,'Wrong/symlink Batch');return p
def inside(p,b):
 p=pathlib.Path(p);b=batch_path(b);need(p.resolve()==p and (p==b or b in p.parents),'Write outside Batch');return p
def fsync_dir(p):
 fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def atomic_bytes(p,v,b,exclusive=False):
 p=inside(p,b);p.parent.mkdir(parents=True,exist_ok=True);need(not exclusive or not p.exists(),'Refuse existing '+str(p))
 t=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('xb') as f:f.write(v);f.flush();os.fsync(f.fileno())
 os.replace(t,p);fsync_dir(p.parent)
def write(p,v,b,exclusive=False):atomic_bytes(p,(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n').encode(),b,exclusive)
def code_hashes():return {str(p):sha(p) for p in CODE.rglob('*') if p.is_file() and p.suffix in ['.py','.sh','.md']}
def protocol(batch):
 b=batch_path(batch);p=read(b/'MP_TRAINING_PROTOCOL.json')
 need(p['batch_dir']==str(b) and p['epochs']==500 and p['workers']==8 and p['jobs']==[dict(task='FE',model=m,seed=s) for m,s in [('DR',123),('Matformer',42),('DR',42),('Matformer',3407),('DR',3407)]],'Protocol mismatch')
 for q,h in p['authority'].items():need(sha(q)==h,'Historical authority changed '+q)
 for q,h in p.get('code_hashes',{}).items():need(sha(q)==h,'New source changed; resume refused '+q)
 for q,h in p['normalization_hashes'].items():need(sha(q)==h,'Normalizer file changed')
 for q,h in p.get('job_config_hashes',{}).items():need(sha(q)==h,'Job config changed '+q)
 for task in ['FE']:need(read(b/'normalization'/f'{task}.json')==p['normalization'][task],'Normalizer metadata mismatch')
 for q,h in p['data_hashes'].items():need(sha(q)==h,'Input data changed '+q)
 need(p['execution']['gradient_accumulation_steps']==1 and p['execution']['effective_batch_size']==32,'Not true Batch32')
 return p
def job_id(j):return j['task']+'_'+j['model']+'_seed'+str(j['seed'])

def training_barrier(p):
 b=pathlib.Path(p['batch_dir'])
 for j in p['jobs']:
  d=b/'checkpoints'/job_id(j);r=read(d/'TRAINING_COMPLETE.json')
  need(r['job']==j and r['epoch']==500 and sha(d/'last.pt')==r['sha256'],'ALL_12_TRAINING_BARRIER failed')
