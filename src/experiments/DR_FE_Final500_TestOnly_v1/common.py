"""Canonical paths, immutable provenance, scoped CPU/GPU setup."""
import ast,csv,datetime,hashlib,importlib.util,json,math,os,pathlib,sys,tempfile,uuid
ROOT=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('src', ''))
CODE=ROOT/'experiments/DR_FE_Final500_TestOnly_v1';OUT=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'dr_fe_final500_testonly_runs'))
P=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot'));R=ROOT.parents[2]/'dr-rizhimove'
PY=str(ROOT.parents[2]/'matformer_env/bin/python');GPU=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid();SEEDS=(42,123,3407)
RUNS={42:R/'multiseed_dr_seed42_20261023_180800',123:R/'full_original_dense_seed123_v1',3407:R/'multiseed_dr_seed3407_20261024_155108'}
LOCK=P/'.dr_multiseed_gpu1.lock'
def need(x,s):
 if not x:raise RuntimeError(s)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,x):
 p=pathlib.Path(p)
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def csvout(p,rows):
 with pathlib.Path(p).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def snapshot_code():return {str(q):sha(q) for q in CODE.rglob('*') if q.is_file() and q.suffix in ('.py','.sh','.md')}
def verify(p):
 for q,h in {**p['frozen_inputs'],**p['code_hashes']}.items():need(sha(q)==h,'Frozen file changed: '+q)
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def setup(batch,stage,cpu=True,codegen=False):
 batch=pathlib.Path(batch);need(batch.is_absolute() and batch.resolve()==batch and batch.parent==OUT,'Invalid Batch')
 sys.path[:0]=[str(ROOT),str(CODE)];os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
 for key in ['TMPDIR','TMP','TEMP','XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR']:
  q=batch/'runtime'/stage/key.lower();q.mkdir(parents=True,exist_ok=True);os.environ[key]=str(q)
 tempfile.tempdir=os.environ['TMPDIR']
 original_tmp=tempfile.TemporaryDirectory
 def persistent(*a,**k):
  if pathlib.Path(sys._getframe(1).f_code.co_filename).as_posix().endswith('/torch/distributed/nn/jit/instantiator.py'):
   from types import SimpleNamespace
   return SimpleNamespace(name=str(CODE/'generated'))
  return original_tmp(*a,**k)
 tempfile.TemporaryDirectory=persistent
 def guard(event,args):
  paths=[]
  if event=='open' and not isinstance(args[0],int):
   flags=args[2];mode=args[1]
   if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) or isinstance(mode,str) and any(c in mode for c in 'wax+'):paths=[args[0]]
  elif event in ['os.mkdir','os.rename','os.remove','os.rmdir','os.link','os.symlink','os.chmod','os.truncate']:
   need(event!='os.symlink','No symlinks');paths=args[:2] if event in ['os.rename','os.link'] else args[:1]
  for value in paths:
   if isinstance(value,(str,bytes,os.PathLike)):
    q=pathlib.Path(os.fsdecode(value)).resolve()
    need(batch==q or batch in q.parents or (codegen and q.parent==CODE/'generated' and q.suffix=='.py') or str(q)=='/dev/null','Historical/outside write blocked: '+str(q))
    need(not(batch in q.parents and q.suffix in ['.py','.sh','.pyc']),'Program source in output forbidden')
 sys.addaudithook(guard)
 from ppaic_s1_pilot.runtime import bootstrap
 T=bootstrap(cpu_only=cpu)
 if cpu:T.manual_seed=lambda s:T.random.default_generator.manual_seed(int(s))
 import torch_geometric.nn.conv.message_passing as mp
 from jinja2 import Environment,FileSystemLoader
 def generated(module_name,template_path,tmp_dirname,**kwargs):
  source=Environment(loader=FileSystemLoader(str(pathlib.Path(template_path).parent))).get_template(pathlib.Path(template_path).name).render(**kwargs)
  h=hashlib.sha256(source.encode()).hexdigest();q=CODE/'generated'/(module_name.replace('.','_')+'_'+h[:16]+'.py')
  if q.exists():need(sha(q)==h,'Generated source differs')
  else:
   need(codegen,'New generated source after freeze')
   with q.open('x') as f:f.write(source)
  if module_name in sys.modules:return sys.modules[module_name]
  spec=importlib.util.spec_from_file_location(module_name,q);m=importlib.util.module_from_spec(spec);sys.modules[module_name]=m;spec.loader.exec_module(m);return m
 mp.module_from_template=generated
 return T
def original_functions(seed,T,model,norm,cpu_fixture=False):
 # Extract exact historical functions; never import/run old console top level.
 from torch_geometric.data import Batch
 env=dict(torch=T,Path=pathlib.Path,Batch=Batch,model=model,norm=norm,check=need,require=need,json=json,math=math)
 path=R/'eval_dense490_console.py' if seed==123 else ROOT/'ppaic_s1_full/multiseed/evaluate.py'
 source=path.read_text();names=['evaluate'] if seed==123 else ['metrics','infer_stream','validate_predictions']
 nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
 need(len(nodes)==len(names),'Historical evaluator functions missing')
 if cpu_fixture and seed==123:
  for n in nodes:
   for item in ast.walk(n):
    if isinstance(item,ast.Constant) and item.value=='cuda:0':item.value='cpu'
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
 return env
def create_model(seed,cfg):
 from ppaic_s1_pilot.runtime import cpu_seed
 cpu_seed(seed)
 if seed==123:
  from ppaic_s1_full.original_protocol.model import Pilot
  return Pilot('A2-Dense-Radial-Control',cfg)
 from ppaic_s1_full.multiseed.model import Pilot
 return Pilot('dr',cfg,seed)
def checkpoint(binding,T):
 state=T.load(binding['checkpoint'],map_location='cpu',weights_only=True)
 need(state['completed_epoch']==500 and state['global_step']==348000,'Not full500')
 need(state['protocol']==binding['protocol'],'Checkpoint protocol differs from archived config')
 pr=state['protocol'];need(pr['arm'] in ['dr','A2-Dense-Radial-Control'] and pr['seed']==binding['seed'],'Wrong model/seed')
 need(pr['original_baseline_config']['target']=='formation_energy_peratom','Wrong task')
 need([h['record']['epoch'] for h in state['history']]==list(range(1,501)),'History gaps')
 need(state['history'][-1]['record']==read(pathlib.Path(binding['run'])/'epoch_500/metrics.json'),'History/log binding differs')
 weights=state['model'];need(all(T.isfinite(t).all().item() for t in weights.values()),'Nonfinite checkpoint')
 need({n:[list(t.shape),str(t.dtype)] for n,t in weights.items()}==pr['model_state_spec'],'Model names/shapes/dtypes differ')
 return state
def frozen_io():return load_module('final500_frozen_graph_io',ROOT/'experiments/DR_RadialShuffle_FE_JARVIS_v1/run.py')
def evaluate(seed,T,model,items,norm,device,path):
 env=original_functions(seed,T,model,norm,cpu_fixture=(device=='cpu'))
 if seed==123:
  def stream():
   for g,yn,jid,y in items:yield g,yn,jid,y,int(g.shuffle_id.item())
  _,metric=env['evaluate'](stream(),save=str(path))
  rows=[json.loads(x) for x in path.read_text().splitlines()]
  # Historical123 CUDA float32 normalized MAE and CUDA float64 squared-error reduction.
  metric.update(metric_rule='historical_seed123_normalized_float32_batch64_MAE_CUDA_float64_RMSE',unit='eV/atom')
 else:
  def stream():
   for g,yn,jid,y in items:yield g,dict(raw_pos=int(g.shuffle_id.item()),jid=jid,target=y),yn
  rows,metric=env['infer_stream'](model,stream(),norm,device,path)
  metric.update(metric_rule='historical_multiseed_raw64_MAE_RMSE',unit='eV/atom')
 return rows,metric
