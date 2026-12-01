"""Shared immutable experiment identity and CPU-safe utilities; no torch imports."""
from pathlib import Path
import os,json,hashlib,datetime,io,pickle
ROOT=Path(os.environ.get('MATFORMER_OUTPUT_ROOT','outputs')).resolve()
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent
SEEDS=(123,42,2025)
ARMS=('Standard','DR','ActiveMLP','DRAll')
EXPECTED={'train':'a2ab536c7e659745c084dfae44f88c8b341d7768305f4fb632c73a10fd05d72a','val':'bb2ef0895bf17a1e22ded01a21bda33d81ec4f93557bb1ea80bac11e641a7e55','test':'680826542d6228a2327eda27cd41d756019d91cf474bffd559273c5935b62167'}
COUNTS={'train':4664,'val':393,'test':393}
def require(v,msg):
 if not v:raise RuntimeError(msg)
def now():return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def stable(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def safe_rows(path):
 import torch as T
 class Reader(pickle.Unpickler):
  def find_class(self,m,n):
   if (m,n)==('torch.storage','_load_from_bytes'):return lambda b:T.load(io.BytesIO(b),map_location='cpu',weights_only=True)
   allowed={('numpy','dtype'),('numpy','ndarray'),('numpy.core.multiarray','_reconstruct'),('numpy.core.multiarray','scalar'),('torch._utils','_rebuild_tensor_v2'),('collections','OrderedDict')}
   require((m,n) in allowed,'Unapproved data pickle global '+m+'.'+n);return super().find_class(m,n)
 return Reader(io.BytesIO(Path(path).read_bytes())).load()
def within(path):
 p=Path(path).resolve();require(ROOT==p or ROOT in p.parents,'Output outside experiment root');return p
def load_plan(path=None):
 return read(path or ROOT/'LAUNCH_PLAN.json')
def verify_plan(plan,check_cache=True):
 require(sha(plan['protocol'])==plan['protocol_SHA256'],'Changed frozen numerical protocol')
 manifest=read(HERE/'CODE_MANIFEST.json')
 require(sha(HERE/'CODE_MANIFEST.json')==plan['code_manifest_SHA256'],'Changed runtime code manifest')
 for f,h in manifest['files'].items():require(sha(HERE/f)==h,'Changed runtime source '+f)
 for item in plan.get('task_configs',{}).values():require(sha(item['path'])==item['SHA256'],'Changed frozen task configuration')
 for f,h in plan['sources'].items():require(sha(f)==h,'Changed frozen source/data '+f)
 cache=read(plan['cache_manifest'])
 require(sha(plan['cache_manifest'])==plan['cache_manifest_SHA256'],'Changed data/graph manifest')
 if check_cache:
  for item in cache['files'].values():require(sha(item['path'])==item['SHA256'],'Changed graph cache')
 require(cache['status']=='FULL5450_DATA_GRAPH_AUDIT_PASS','Full graph gate not passed')
 return cache

def configuration(plan,arm,seed,cache):
 require(arm in ARMS and seed in SEEDS,'Wrong arm/seed')
 original=read(plan['historical_configs'][arm+'_seed'+str(seed)])
 cfg=dict(original,arm=arm,parameters=original['parameters'],protocol_SHA256=plan['protocol_SHA256'],data_manifest_SHA256=plan['cache_manifest_SHA256'],code_manifest_SHA256=plan['code_manifest_SHA256'])
 require(cfg['normalization']==cache['normalization'],'Normalization drift')
 if plan.get('task_configs'):
  item=plan['task_configs'][arm+'_seed'+str(seed)]
  require(cfg==read(item['path']),'Task configuration differs from frozen preparation')
 return cfg

def make_temp():
 import tempfile
 return Path(tempfile.mkdtemp(prefix='mp_core_v1_',dir='/tmp'))
