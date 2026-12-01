"""Batch-confined durable output and hashing; all authored code stays in CODE_DIR."""
import csv,datetime,hashlib,json,os,pathlib,uuid
ROOT=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('src', ''))
CODE=ROOT/'experiments/DR_Bandgap_Training_RadialShuffle_v1'
OUT=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'dr_training_radial_shuffle_bandgap_v1_runs'))
SEEDS=(42,123,3407)
GPU=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
PY=__import__('matformer_public.paths', fromlist=['location']).location('lab', 'matformer_env/bin/python')
LOCK=__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/.dr_multiseed_gpu1.lock')
def need(ok,message):
 if not ok:raise RuntimeError(message)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(pathlib.Path(path).read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def batch_path(path):
 p=pathlib.Path(path);need(p.is_absolute() and p.resolve()==p and p.parent==OUT and p.name.startswith('batch_'),'Invalid canonical Batch')
 need(not p.is_symlink() and OUT.resolve()==OUT,'Symlink output redirection');return p
def inside(path,batch):
 p=pathlib.Path(path);batch=batch_path(batch)
 need(p.is_absolute() and p.resolve()==p and (p==batch or batch in p.parents),'Output outside Batch: '+str(p));return p
def fsync_dir(p):
 fd=os.open(str(p),os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def atomic_bytes(path,data,batch,exclusive=False):
 p=inside(path,batch);p.parent.mkdir(parents=True,exist_ok=True)
 need(not exclusive or not p.exists(),'Refuse overwrite: '+str(p))
 tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.tmp')
 with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p);fsync_dir(p.parent)
def write(path,value,batch,exclusive=False):atomic_bytes(path,(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode(),batch,exclusive)
def csvwrite(path,rows,batch):
 p=inside(path,batch);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
