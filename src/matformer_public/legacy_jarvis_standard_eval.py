"""NEW_FINAL500_EVALUATION. CPU --check and independently manual GPU --run."""
import argparse,ast,contextlib,csv,fcntl,hashlib,importlib.util,json,math,os,sys,time,tempfile,subprocess
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
TAG='NEW_FINAL500_EVALUATION';PASS='JARVIS_FE_A0_FINAL500_CPU_PREFLIGHT_PASS'
def need(x,msg):
 if not x:raise RuntimeError(msg)
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 with Path(p).open('x')as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def csvread(p):return list(csv.DictReader(Path(p).open()))
def csvwrite(p,rows):
 with Path(p).open('x',newline='')as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def code_hashes():
 files=list(HERE.glob('*.py'))+list((HERE/'source_snapshot').glob('*.py'))+[HERE/'INPUT_BINDINGS.json']
 return {str(p):sha(p)for p in sorted(files)}
def verify_inputs():
 p=read(HERE/'INPUT_BINDINGS.json')
 need(p['evaluation_tag']==TAG and p['checkpoint_selection']=='FINAL_EPOCH500','Wrong evaluation identity')
 for file,h in p['source_sha256'].items():need(sha(file)==h,'Frozen input changed: '+file)
 need(Path(p['shared_lock']).is_file(),'Existing shared GPU lock missing; do not create/bypass historical lock')
 return p
def model_digest(model):
 h=hashlib.sha256()
 for name,t in model.state_dict().items():h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def runtime(seed,cpu,work):
 """Confine generated caches/code to this independent version, never old sources."""
 work=Path(work);work.mkdir(parents=True,exist_ok=True)
 os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
 if cpu:os.environ['CUDA_VISIBLE_DEVICES']='-1'
 for k in ['XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH','XDG_CONFIG_HOME']:
  d=work/k.lower();d.mkdir(exist_ok=True);os.environ[k]=str(d)
 # No multiprocessing/DataLoader is used. Temporary modules remain within this new version.
 tmp=work/'tmp';tmp.mkdir(exist_ok=True);tempfile.tempdir=str(tmp)
 for k in ['TMPDIR','TEMP','TMP']:os.environ[k]=str(tmp)
 def io_guard(event,args):
  paths=[]
  if event=='open'and not isinstance(args[0],int):
   flags=args[2];mode=args[1]
   if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)or isinstance(mode,str)and any(t in mode for t in 'wax+'):paths=[args[0]]
  elif event in ['os.mkdir','os.remove','os.rmdir','os.rename','os.chmod','os.truncate','os.link','os.symlink']:
   need(event!='os.symlink','No symlink creation');paths=args[:2]if event in ['os.rename','os.link']else args[:1]
  for value in paths:
   if isinstance(value,(str,bytes,os.PathLike)):
    q=Path(os.fsdecode(value)).resolve();need(q==HERE or HERE in q.parents or str(q)=='/dev/null','Historical/outside write blocked: '+str(q))
  if cpu and event=='subprocess.Popen':
   cmd=args[1];need(isinstance(cmd,(list,tuple))and cmd and Path(cmd[0]).name in ['fc-list','fc-match'],'CPU preflight cannot query GPU or launch tasks')
 sys.addaudithook(io_guard)
 if cpu:
  def profile(frame,event,arg):
   if event=='call'and '/torch/cuda/'in frame.f_code.co_filename.replace('\\','/')and frame.f_code.co_name in ['init','_lazy_init','is_available','device_count','manual_seed','manual_seed_all','synchronize','get_device_properties','current_device','get_device_name','set_device','mem_get_info']:
    raise RuntimeError('CUDA operation blocked before execution during --check')
   if event=='c_call'and getattr(arg,'__name__','').startswith('_cuda_')and 'getCompiledVersion'not in getattr(arg,'__name__',''):raise RuntimeError('Native CUDA call blocked during --check')
  sys.setprofile(profile)
 import torch as T
 T.set_num_threads(1);T.set_default_dtype(T.float32)
 if cpu:
  T.cuda.is_available=lambda:False;T.cuda.device_count=lambda:0
  def forbidden(*a,**k):raise RuntimeError('GPU access forbidden in CPU preflight')
  for name in ['init','_lazy_init','manual_seed','manual_seed_all','synchronize','set_device','get_device_properties','get_device_name','current_device','mem_get_info']:
   setattr(T.cuda,name,forbidden)
  T.manual_seed=lambda s:T.random.default_generator.manual_seed(int(s))
 T.random.default_generator.manual_seed(seed)
 # Avoid writes by PyG code generation into frozen generated source directories.
 import torch_geometric.nn.conv.message_passing as mp
 from jinja2 import Environment,FileSystemLoader
 generated=work/'generated';generated.mkdir(exist_ok=True)
 def from_template(module_name,template_path,tmp_dirname,**kwargs):
  text=Environment(loader=FileSystemLoader(str(Path(template_path).parent))).get_template(Path(template_path).name).render(**kwargs)
  h=hashlib.sha256(text.encode()).hexdigest();q=generated/(module_name.replace('.','_')+'_'+h[:16]+'.py')
  if not q.exists():q.write_text(text)
  need(sha(q)==h,'Generated propagation source changed')
  if module_name in sys.modules:return sys.modules[module_name]
  spec=importlib.util.spec_from_file_location(module_name,q);mod=importlib.util.module_from_spec(spec);sys.modules[module_name]=mod;spec.loader.exec_module(mod);return mod
 mp.module_from_template=from_template
 return T

def instantiate(p,seed,T):
 import inspect
 sys.path.insert(0,p['code_root'])
 # features.py's unused import-time device probe was also neutralized by the original DR wrapper.
 probe=T.cuda.is_available;T.cuda.is_available=lambda:False
 try:from matformer.models.pyg_att import Matformer,MatformerConfig
 finally:T.cuda.is_available=probe
 b=p['bindings'][str(seed)];state=T.load(b['checkpoint'],map_location='cpu',weights_only=False)
 tr=state['trainer'];need(tr['iteration']==348000 and tr['epoch_length']==696 and tr['max_epochs']==500,'Checkpoint is not Epoch500/348000')
 need(state['lr_scheduler']['last_epoch']==348000,'OneCycle state does not match final step')
 weights=state['model'];need(all(T.isfinite(t).all().item()for t in weights.values()),'Nonfinite checkpoint model/buffer')
 model=Matformer(MatformerConfig(**b['model_config']))
 need(str(Path(inspect.getfile(type(model))).resolve())==str(Path(p['code_root'])/'matformer/models/pyg_att.py'),'Unexpected model source')
 need(type(model).__module__=='matformer.models.pyg_att'and type(model).__name__=='Matformer','Wrong architecture class')
 need(sum(v.numel()for v in model.parameters())==2880641,'Wrong Standard Matformer parameter count')
 need(len(model.att_layers)==5 and all(type(v).__name__=='MatformerConv'and type(v).__module__=='matformer.models.transformer'for v in model.att_layers),'Wrong message layer implementation')
 need(not any('geometry_residual'in n for n in model.state_dict()),'DR residual found in Standard baseline')
 # No key remapping, shape surgery, strict=False, or alternate model is permitted.
 incompatible=model.load_state_dict(weights,strict=True);need(not incompatible.missing_keys and not incompatible.unexpected_keys,'Strict state mismatch')
 need(all(T.equal(v,weights[n])for n,v in model.state_dict().items()),'Loaded state differs')
 hist=read(b['history_validation']);need(all(len(hist[k])==500 for k in ['loss','mae','neg_mae']),'Incomplete validation history')
 need(len(state['optimizer']['state'])>0 and len(tr.get('rng_states',[]))==3,'Missing optimizer/RNG metadata')
 evidence={'strict_load':True,'state_keys_renamed':False,'parameters':2880641,'model_class':type(model).__module__+'.'+type(model).__name__,'model_source':inspect.getfile(type(model)),'model_source_sha256':sha(inspect.getfile(type(model))),'epoch':500,'global_step':348000,'trainer_epoch_length':696,'scheduler_last_epoch':state['lr_scheduler']['last_epoch'],'optimizer_state_present':True,'RNG_state_present':True,'native_training_complete_sidecar':'ABSENT; native final trainer state plus500-entry validation history, not a fabricated receipt','native_source_version':b['native_source_version'],'historical_git_gap_disclosed':seed==123,'all_model_tensors_finite':True}
 model.eval();model.requires_grad_(False);del state,weights
 class OriginalForwardInterface(T.nn.Module):
  """Only adapt the original tuple signature to the unchanged DR evaluator interface."""
  def __init__(self,base):super().__init__();self.base=base;self.shapes=[]
  def forward(self,g):
   v=self.base((g,None,None));n=int(g.num_graphs)
   need(v.numel()==n and (v.ndim==0 and n==1 or tuple(v.shape)in [(n,),(n,1)]),'Prediction/graph shape mismatch: '+str(tuple(v.shape))+' vs '+str(n))
   need(T.isfinite(v).all().item(),'Nonfinite prediction')
   self.shapes.append({'graphs':n,'output_shape':list(v.shape)})
   return v
 interface=OriginalForwardInterface(model).eval();return model,interface,evidence

def records(p):
 import zipfile
 with zipfile.ZipFile(p['archive'])as z:raw=json.loads(z.read(p['archive_member']))
 ident=csvread(p['test_identity']);need(len(ident)==5572,'Test identity count changed')
 for i,row in enumerate(ident):
  pos=int(row['raw_pos']);v=raw[pos]
  need(int(row['test_row_id'])==i and v['jid']==row['jid']and float(v['formation_energy_peratom'])==float(row['target']),'Test row/ID/label mismatch')
  h=hashlib.sha256(json.dumps(v['atoms'],sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest();need(h==row['structure_sha256'],'Test structure changed')
 return raw,ident
def graph_provider(p,T):
 spec=importlib.util.spec_from_file_location('jv_a0_exact_historical_graphs',p['historical_graph_snapshot']);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 from jarvis.core.atoms import Atoms
 from torch_geometric.data import Data
 lookup=mod.PygStructureDataset._get_attribute_lookup('cgcnn')
 def graph(raw,row,compare=False):
  atoms=Atoms.from_dict(raw['atoms']);g=mod.PygGraph.atom_dgl_multigraph(atoms,**p['graph_kwargs'])
  if compare:
   from ppaic_s1_pilot.provenance import trace_graph
   other,trace=trace_graph(atoms)
   need(trace['row_exact_replay']and T.equal(g.x,other.x)and T.equal(g.edge_index,other.edge_index)and T.equal(g.edge_attr,other.edge_attr),'Historical Standard graph differs from actual DR trace')
  x=T.as_tensor(lookup[g.x.to(T.int64).reshape(-1).numpy()],dtype=T.float32)
  need(x.shape==(g.num_nodes,92)and T.isfinite(x).all()and T.isfinite(g.edge_attr).all(),'Invalid graph features')
  data=Data(x=x,edge_index=g.edge_index,edge_attr=g.edge_attr,shuffle_id=T.tensor([int(row['raw_pos'])],dtype=T.long))
  y=float(row['target']);yn=float((T.tensor(y,dtype=T.float32)-p['normalization']['mean'])/p['normalization']['std'])
  return data,yn,row['jid'],y
 return graph

def historical_evaluator(p,seed,T,model,cpu):
 from torch_geometric.data import Batch
 env={'torch':T,'model':model,'norm':p['normalization'],'Batch':Batch,'check':need,'require':need,'json':json,'math':math,'Path':Path}
 path=p['evaluator_seed123']if seed==123 else p['evaluator_multiseed']
 names=['evaluate']if seed==123 else ['metrics','infer_stream','validate_predictions']
 nodes=[n for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.FunctionDef)and n.name in names];need(len(nodes)==len(names),'Historical evaluator missing')
 if cpu and seed==123:
  for node in nodes:
   for n in ast.walk(node):
    if isinstance(n,ast.Constant)and n.value=='cuda:0':n.value='cpu'
 exec(compile(ast.Module(body=nodes,type_ignores=[]),path,'exec'),env);return env
def evaluate(p,seed,T,model,items,out,cpu):
 e=historical_evaluator(p,seed,T,model,cpu)
 if seed==123:
  stream=((g,yn,jid,y,int(g.shuffle_id.item()))for g,yn,jid,y in items)
  _,met=e['evaluate'](stream,save=str(out));r=[json.loads(s)for s in out.read_text().splitlines()]
 else:
  stream=((g,{'raw_pos':int(g.shuffle_id.item()),'jid':jid,'target':y},yn)for g,yn,jid,y in items)
  r,met=e['infer_stream'](model,stream,p['normalization'],'cpu'if cpu else 'cuda:0',out)
 return r,met

def mock_safety(checkdir):
 d=checkdir/'safety_mock';d.mkdir()
 with (d/'exclusive.claim').open('x')as f:f.write('synthetic no-overwrite test')
 blocked=False
 try:(d/'exclusive.claim').open('x')
 except FileExistsError:blocked=True
 need(blocked,'Exclusive output guard failed')
 with (d/'lock').open('a+')as a,(d/'lock').open('r')as b:
  fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB);busy=False
  try:fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:busy=True
  need(busy,'flock exclusion failed');fcntl.flock(a,fcntl.LOCK_UN)
 return {'exclusive_create_duplicate_rejected':True,'flock_nonblocking_contention_rejected':True,'tested_only_in_isolated_CPU_mock':True}

def check(seed):
 p=verify_inputs();need(str(seed)in p['bindings'],'Wrong seed')
 out=Path(p['bindings'][str(seed)]['output']);need(not out.exists(),'Formal result already exists; audit it instead of overwriting')
 d=HERE/'cpu_preflight'/f'seed_{seed}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}_{time.time_ns()}'
 d.mkdir(parents=True,exist_ok=False)
 T=runtime(seed,True,d/'runtime');model,interface,identity=instantiate(p,seed,T)
 raw,ident=records(p);g=graph_provider(p,T)
 # A genuine 64-graph batch, the true final four, and scalar single-graph behavior.
 from torch_geometric.data import Batch,Data
 before=model_digest(model);samples=[]
 for ids in [list(range(64)),list(range(5568,5572)),[0]]:
  items=[g(raw[int(ident[i]['raw_pos'])],ident[i],compare=True)for i in ids]
  b=Batch.from_data_list([v[0]for v in items])
  with T.no_grad():v=interface(b)
  samples.append({'test_indices':ids,'materials':[ident[i]['jid']for i in ids],'batch_graphs':len(ids),'batch_nodes':b.num_nodes,'batch_edges':b.num_edges,'prediction_shape':list(v.shape),'normalized_predictions':v.reshape(-1).tolist(),'all_predictions_finite':True,'historical_graph_equals_DR_trace':True,'formal_Test_metric_computed':False})
 need(before==model_digest(model),'Model/buffers changed during CPU forward')
 # Execute the exact evaluator's full64+4 control flow using synthetic data, not real full Test inference.
 class Synthetic(T.nn.Module):
  def forward(self,b):return T.full((b.num_graphs,),.25)
 synth=[]
 for i in range(5572):
  z=Data(x=T.zeros(2,92),edge_index=T.tensor([[0,1],[1,0]]),edge_attr=T.tensor([[1.,0,0],[-1.,0,0]]),shuffle_id=T.tensor([i]))
  synth.append((z,0.,'SYNTHETIC_ONLY_'+str(i),p['normalization']['mean']))
 rr,met=evaluate(p,seed,T,Synthetic().eval(),iter(synth),d/'synthetic_metric_rows.jsonl',True);expected=.25*p['normalization']['std']
 need(len(rr)==5572 and abs(met['mae']-expected)<1e-7 and abs(met['rmse']-expected)<1e-12,'Historical evaluator CPU synthetic acceptance failed')
 safety=mock_safety(d);verify_inputs();need(not T.cuda.is_initialized(),'CUDA initialized during --check')
 report={'status':PASS,'evaluation_tag':TAG,'seed':seed,'created_utc':now(),'checkpoint':p['bindings'][str(seed)]['checkpoint'],'checkpoint_sha256':p['bindings'][str(seed)]['checkpoint_sha256'],'model_identity':identity,'real_CPU_samples':samples,'real_sample_unique_materials':68,'Test_identity_rows_verified':5572,'normalization':p['normalization'],'source_code_hashes':code_hashes(),'metric_synthetic_acceptance':{'count':len(rr),'batch_size':64,'final_batch_size':4,'expected_abs_error':expected,'actual':met,'CPU_seed123_AST_device_override_only':seed==123},'output_and_lock_safety':safety,'shared_GPU_lock_checked_for_existence_only':p['shared_lock'],'GPU_UUID_check':'Static expected UUID; actual nvidia-smi query occurs only in --run','GPU_query_executed':False,'CUDA_initialized':False,'model_and_buffers_unchanged':True,'formal_Test_results_written':False,'formal_output':str(out),'source_provenance_limits':['Seed123 original native git versionNA disclosed; exact audited Standard core used, strict state load without adaptation','No native TRAINING_COMPLETE sidecar; completion supported by native trainer/scheduler and500-entry validation history','DR123 formal float32 MAE preserved; common raw64 pairing separately reported']}
 write(d/'CPU_PREFLIGHT.json',report)
 print(json.dumps({'status':PASS,'seed':seed,'report':str(d/'CPU_PREFLIGHT.json'),'samples_unique':68,'test_identity_count':5572,'cuda_initialized':False}),flush=True)

def gpu_ready(p):
 need(os.environ.get('CUDA_VISIBLE_DEVICES')==p['GPU_UUID'],'Set exact physicalGPU1 UUID in CUDA_VISIBLE_DEVICES')
 q=subprocess.check_output(['nvidia-smi','-i',p['GPU_UUID'],'--query-gpu=index,uuid','--format=csv,noheader'],text=True).strip()
 need([s.strip()for s in q.split(',')]==['1',p['GPU_UUID']],'PhysicalGPU1 identity mismatch')
 busy=subprocess.check_output(['nvidia-smi','-i',p['GPU_UUID'],'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();need(not busy,'PhysicalGPU1 occupied; stop without killing/retry')
def run(seed):
 p=verify_inputs();idx=read(HERE/'CPU_PREFLIGHT_INDEX.json');item=idx[str(seed)];need(sha(item['report'])==item['sha256'],'CPU evidence changed')
 acceptance=read(item['report']);need(acceptance['status']==PASS and acceptance['source_code_hashes']==code_hashes(),'CPU evidence missing/stale; rerun --check')
 out=Path(p['bindings'][str(seed)]['output']);need(not out.exists(),'Refusing duplicate or overwrite')
 claim=HERE/'launch_claims'/f'seed_{seed}.json';claim.parent.mkdir(exist_ok=True)
 need(not claim.exists(),'Already attempted; no automatic retry or repeated Test')
 with open(p['shared_lock'],'r')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);gpu_ready(p)
  write(claim,{'seed':seed,'PID':os.getpid(),'started':now(),'evaluation_tag':TAG,'checkpoint_sha256':p['bindings'][str(seed)]['checkpoint_sha256']})
  out.mkdir(parents=True,exist_ok=False)
  try:
   T=runtime(seed,False,out/'runtime');need(T.cuda.device_count()==1,'Only mappedGPU1 must be visible')
   model,interface,identity=instantiate(p,seed,T);before=model_digest(model);interface.to('cuda:0');interface.eval()
   token=T.ones(1,device='cuda:0');T.cuda.synchronize();del token
   owner=subprocess.check_output(['nvidia-smi','-i',p['GPU_UUID'],'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
   need(str(os.getpid())in owner.split(),'Actual CUDA process not bound to specified GPU')
   raw,ident=records(p);make=graph_provider(p,T);started=time.perf_counter()
   items=(make(raw[int(row['raw_pos'])],row,False)for row in ident)
   r,metric=evaluate(p,seed,T,interface,items,out/'evaluator_rows.jsonl',False)
   need(len(r)==5572 and [(int(x['raw_pos']),x['jid'],float(x['target']))for x in r]==[(int(x['raw_pos']),x['jid'],float(x['target']))for x in ident],'Formal prediction identity mismatch')
   need(before==model_digest(model),'Model/buffers changed')
   errors=[x['prediction']-x['target']for x in r];need(all(math.isfinite(v)for v in errors),'Nonfinite output')
   raw64={'mae':math.fsum(abs(v)for v in errors)/5572,'rmse':math.sqrt(math.fsum(v*v for v in errors)/5572)}
   if seed!=123:need(abs(raw64['mae']-metric['mae'])<1e-12,'Saved-array MAE mismatch')
   need(abs(raw64['rmse']-metric['rmse'])<1e-12,'Saved-array RMSE mismatch')
   b=p['bindings'][str(seed)];metric.update(evaluation_tag=TAG,model='Standard Matformer',seed=seed,epoch=500,global_step=348000,checkpoint=b['checkpoint'],checkpoint_sha256=b['checkpoint_sha256'],checkpoint_selection='FINAL_EPOCH500',unit='eV/atom',metric_rule=b['metric_rule'],raw64_common_metrics=raw64,normalization=p['normalization'],inference_seconds=time.perf_counter()-started,count=5572)
   detailed=[]
   for i,(x,t)in enumerate(zip(r,ident)):
    detailed.append(dict(test_row_id=i,jid=x['jid'],raw_pos=int(x['raw_pos']),target=x['target'],prediction=x['prediction'],normalized_prediction=(x['prediction']-p['normalization']['mean'])/p['normalization']['std'],normalized_target=float((T.tensor(x['target'],dtype=T.float32)-p['normalization']['mean'])/p['normalization']['std']),absolute_error=abs(x['prediction']-x['target']),structure_sha256=t['structure_sha256'],seed=seed,evaluation_tag=TAG))
   csvwrite(out/'predictions.csv',detailed);write(out/'metrics.json',metric)
   write(out/'MODEL_STATE_AUDIT.json',dict(identity,before=before,after=model_digest(model),unchanged=True))
   write(out/'RUNTIME_ENVIRONMENT.json',{'uuid':p['GPU_UUID'],'mapped_device':'cuda:0','pid':os.getpid(),'torch':T.__version__,'CUDA':T.version.cuda,'TF32_matmul':T.backends.cuda.matmul.allow_tf32,'cuDNN_deterministic':T.backends.cudnn.deterministic,'deterministic_algorithms':T.are_deterministic_algorithms_enabled(),'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),'batch_output_shapes':interface.shapes})
   verify_inputs()
   write(out/'TEST_MANIFEST.json',{'evaluation_tag':TAG,'not_historical_export_recovery':True,'checkpoint_selection':'FINAL_EPOCH500','epoch':500,'global_step':348000,'checkpoint':b['checkpoint'],'checkpoint_sha256':b['checkpoint_sha256'],'seed':seed,'test_count':5572,'identity_file':p['test_identity'],'identity_sha256':sha(p['test_identity']),'normalization':p['normalization'],'model':identity,'source_hashes':p['source_sha256'],'evaluation_code_hashes':code_hashes(),'paired_DR_Final500':{k:v for k,v in b.items()if k.startswith('DR_')},'metric_comparison':'Per-seed original formal rules plus common raw64 saved-array metrics, never Best/Final mixing','training_executed':False,'validation_executed':False})
   payload={f.name:sha(f)for f in sorted(out.iterdir())if f.is_file()}
   complete={'status':'TEST_COMPLETE','evaluation_tag':TAG,'seed':seed,'epoch':500,'global_step':348000,'count':5572,'completed':now(),'files':payload,'checkpoint_sha256':b['checkpoint_sha256']}
   blob=(json.dumps(complete,ensure_ascii=False,indent=2)+'\n').encode();pending=out/'.TEST_COMPLETE.pending'
   with pending.open('xb')as f:f.write(blob);f.flush();os.fsync(f.fileno())
   sums=dict(payload,**{'TEST_COMPLETE.json':hashlib.sha256(blob).hexdigest()})
   with (out/'SHA256SUMS').open('x')as f:f.write(''.join(h+'  '+n+'\n'for n,h in sorted(sums.items())))
   os.link(pending,out/'TEST_COMPLETE.json');pending.unlink()
   need(all(sha(out/n)==h for n,h in sums.items()),'Final output checksum mismatch')
   print(json.dumps({'status':'TEST_COMPLETE','evaluation_tag':TAG,'seed':seed,'output':str(out),'metrics':metric}),flush=True)
  except BaseException as e:
   if not(out/'STOP_REPORT.json').exists():write(out/'STOP_REPORT.json',{'status':'STOPPED_NO_RETRY','seed':seed,'error':repr(e),'evaluation_tag':TAG,'timestamp':now()})
   raise
def main(seed):
 ap=argparse.ArgumentParser(description=TAG);m=ap.add_mutually_exclusive_group(required=True);m.add_argument('--check',action='store_true');m.add_argument('--run',action='store_true');a=ap.parse_args()
 if a.check:return check(seed)
 return run(seed)
