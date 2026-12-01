"""One explicitly manual EP/Mask Final500 Test; no training or automatic GPU queue."""
from pathlib import Path
import argparse,csv,fcntl,hashlib,importlib.util,json,math,os,subprocess,sys,time
HERE=Path(__file__).resolve().parent.parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def put(p,d):
 with Path(p).open('x')as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def inputs():
 p=read(HERE/'INPUT_BINDINGS.json')
 if (HERE/'STAGE14_PRELAUNCH_ACCEPTANCE.json').exists():assert read(HERE/'STAGE14_PRELAUNCH_ACCEPTANCE.json')['input_bindings_SHA256']==sha(HERE/'INPUT_BINDINGS.json'),'Binding configuration changed'
 for q,h in p['source_sha256'].items():assert sha(q)==h,'Frozen source changed: '+q
 for q,h in p['runtime_code_hashes'].items():assert sha(q)==h,'Evaluation code changed: '+q
 return p
def mp_stop(p):
 b=Path(p['MP_shuffle_batch']);state=read(b/'training_state.json');ret=read(b/p['MP_return_record'])
 for q in Path('/proc').glob('[0-9]*/cmdline'):
  try:s=q.read_bytes()
  except OSError:continue
  assert b'historical_shuffle_entry.py'not in s,'MP Shuffle process still present; no task killed'
 assert not Path('/proc/'+str(state['pid'])).exists(),'Recorded MP PID now exists; inspect manually'
 assert(b/'STOP').is_file()and ret['status']=='PAUSED_AFTER_COMMIT'
 cp=b/'checkpoints/FE_DR_seed123/last.pt';assert sha(cp)==ret['checkpoint_SHA256']
 return dict(process_absent=True,STOP_preserved=True,return_status=ret['status'],epoch=ret['epoch'],global_step=ret['global_step'],stale_training_state_disclosed=state['status'],checkpoint_SHA256=ret['checkpoint_SHA256'])
def helper(p):
 h=module('stage14_frozen_evaluator_helpers',HERE/'source_snapshot/a0_helper.py');h.HERE=HERE;return h
def construct(p,key,T):
 b=p['targets'][key];assert sha(b['checkpoint'])==b['checkpoint_SHA256'],'Checkpoint bytes changed';s=T.load(b['checkpoint'],map_location='cpu',weights_only=False)
 assert s['completed_epoch']==500 and s['global_step']==348000,'Not Final500'
 assert s['scheduler']['last_epoch']==348000 and len(s['history'])==500,'Incomplete final training state'
 weights=s['model'];proto=s['protocol'];assert proto['seed']==b['seed']and proto['epochs']==500 and proto['total_steps']==348000
 assert proto['arm']==('ep_control'if b['arm']=='EP'else'Dense-NoDirectRadial'if b['seed']==123 else'mask'),'Checkpoint arm mismatch'
 assert proto['normalization']['mean']==p['normalization']['mean']and proto['normalization']['std']==p['normalization']['std'],'Normalizer mismatch'
 cfg=p['model_config'];sys.path.insert(0,p['code_root'])
 if b['arm']=='EP':
  design=module('stage14_exact_endpoint_capacity_design',p['EP_design']);m=design.Pilot(cfg,b['seed'])
  assert all(type(l.geometry_residual[0]).__name__=='EndpointProductLinear'for l in m.backbone.att_layers)
 elif b['seed']==123:
  from ppaic_s1_full.radial_ablation.model import Pilot
  m=Pilot(cfg)
 else:
  from ppaic_s1_full.multiseed.model import Pilot
  m=Pilot('mask',cfg,b['seed'])
 if b['arm']=='Mask':assert all(type(l.geometry_residual[0]).__name__=='NoDirectRadialLinear'for l in m.backbone.att_layers)
 assert sum(v.numel()for v in m.parameters())==3026881
 assert all(T.isfinite(v).all()for v in weights.values());bad=m.load_state_dict(weights,strict=True)
 assert not bad.missing_keys and not bad.unexpected_keys
 assert all(T.equal(v,weights[k])for k,v in m.state_dict().items())
 m.eval();m.requires_grad_(False);del weights,s
 return m,dict(arm=b['arm'],seed=b['seed'],epoch=500,global_step=348000,parameters=3026881,strict_load=True,missing_keys=[],unexpected_keys=[],class_name=type(m).__module__+'.'+type(m).__name__,all_model_tensors_finite=True,no_weight_reinitialization_after_strict_load=True)
def graphs(p,T):
 from jarvis.core.atoms import Atoms
 from ppaic_s1_pilot.provenance import trace_graph
 from matformer.graphs import PygStructureDataset
 lookup=PygStructureDataset._get_attribute_lookup('cgcnn')
 def make(raw,row):
  g,trace=trace_graph(Atoms.from_dict(raw['atoms']));assert trace['row_exact_replay']
  g.x=T.as_tensor(lookup[g.x.to(T.int64).reshape(-1).numpy()],dtype=T.float32)
  g.pilot_physical=g.pilot_origin==1;g.pilot_geo=T.zeros(g.num_edges,1);g.pilot_gate=T.zeros(g.num_edges);g.shuffle_id=T.tensor([int(row['raw_pos'])])
  assert T.isfinite(g.x).all()and T.isfinite(g.edge_attr).all()
  y=float(row['target']);yn=float((T.tensor(y,dtype=T.float32)-p['normalization']['mean'])/p['normalization']['std'])
  return g,yn,row['jid'],y
 return make
def cpu_worker(key):
 p=inputs();h=helper(p);parent=HERE/'cpu_preflight'/key;parent.mkdir(parents=True,exist_ok=True);out=parent/('attempt_'+str(time.time_ns()));out.mkdir()
 T=h.runtime(p['targets'][key]['seed'],True,out/'runtime');m,e=construct(p,key,T);before=h.model_digest(m)
 raw,ident=h.records(p);make=graphs(p,T)
 # Train-only fixed CPU shape/finite checks; no formal Test inference/metrics.
 testpos={int(r['raw_pos'])for r in ident};chosen=[]
 for i,r in enumerate(raw):
  if i not in testpos and len(r['atoms']['elements'])<=16:chosen.append(i)
  if len(chosen)==2:break
 from torch_geometric.data import Batch
 items=[make(raw[i],dict(raw_pos=i,jid=raw[i]['jid'],target=raw[i]['formation_energy_peratom']))for i in chosen]
 with T.no_grad():v=m(Batch.from_data_list([x[0]for x in items]))
 assert v.numel()==2 and T.isfinite(v).all()and before==h.model_digest(m)
 assert not T.cuda.is_initialized()
 report=dict(status='PASS',identity=e,sample_raw_positions=chosen,sample_JIDs=[raw[i]['jid']for i in chosen],sample_selection='First two non-Test archive records with<=16atoms, frozen by this check; shape/finite only',state_unchanged=True,shape=list(v.shape),strict_load=True,Test_identity_rows_verified=len(ident),no_Test_metric=True,CUDA_initialized=False,runtime_code_hashes=p['runtime_code_hashes'])
 put(out/'CPU_ACCEPTANCE.json',report);put(parent/'CPU_ACCEPTANCE.json',dict(report,source_report=str(out/'CPU_ACCEPTANCE.json')))
 print('CPU_PASS',key,flush=True)
def check():
 p=inputs();st=mp_stop(p)
 with open(p['shared_lock'],'r')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_UN)
 for k in p['targets']:
  a=read(HERE/'cpu_preflight'/k/'CPU_ACCEPTANCE.json');assert a['status']=='PASS'and a['runtime_code_hashes']==p['runtime_code_hashes']
  assert not(HERE/'test_results'/k).exists(),'Result exists; independent audit required, not overwrite'
 print(json.dumps(dict(status='JARVIS_FE_EP_MASK_FINAL500_PRELAUNCH_PASS',CPU_model_checks=6,MP_stop=st,shared_lock_available=True,GPU_health='Not queried in CPU phase; required again at manual --run',GPU_initialized=False,formal_Test_run=False),indent=2))
def run(key):
 p=inputs();mp_stop(p);b=p['targets'][key];a=read(HERE/'STAGE14_PRELAUNCH_ACCEPTANCE.json');assert a['status']=='JARVIS_FE_EP_MASK_FINAL500_PRELAUNCH_PASS'
 ca=read(HERE/'cpu_preflight'/key/'CPU_ACCEPTANCE.json');assert ca['status']=='PASS'and ca['runtime_code_hashes']==p['runtime_code_hashes']
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==p['GPU_UUID']
 out=HERE/'test_results'/key;claim=HERE/'launch_claims'/key;assert not out.exists()and not claim.exists(),'Duplicate result/attempt refused'
 with open(p['shared_lock'],'r')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  q=subprocess.check_output(['nvidia-smi','-i',p['GPU_UUID'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip();assert q==p['GPU_UUID']
  busy=subprocess.check_output(['nvidia-smi','-i',p['GPU_UUID'],'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();assert not busy,'GPU occupied; no kill/retry'
  claim.parent.mkdir(exist_ok=True);put(claim,dict(PID=os.getpid(),key=key,checkpoint_SHA256=b['checkpoint_SHA256'],started=time.time()));out.mkdir(parents=True)
  try:
   h=helper(p);T=h.runtime(b['seed'],False,out/'runtime')
   # Verify actual mapped context UUID with unchanged project guard.
   sys.path.insert(0,p['guard_code_dir']);from gpu_guard import verify_context
   gpu=verify_context(T);m,e=construct(p,key,T);before=h.model_digest(m);m.to('cuda:0');m.eval()
   raw,ident=h.records(p);make=graphs(p,T);start=time.perf_counter()
   rr,native=h.evaluate(p,b['seed'],T,m,(make(raw[int(row['raw_pos'])],row)for row in ident),out/'evaluator_rows.jsonl',False)
   assert len(rr)==5572 and [(r['jid'],int(r['raw_pos']),float(r['target']))for r in rr]==[(r['jid'],int(r['raw_pos']),float(r['target']))for r in ident]
   assert before==h.model_digest(m),'Model state changed'
   err=[float(r['prediction'])-float(r['target'])for r in rr];assert all(math.isfinite(x)for x in err)
   metrics=dict(mae=math.fsum(abs(x)for x in err)/5572,rmse=math.sqrt(math.fsum(x*x for x in err)/5572),count=5572,unit='eV/atom',seed=b['seed'],arm=b['arm'],selection='FINAL_EPOCH500',evaluation_tag='NEW_FINAL500_EVALUATION',checkpoint=b['checkpoint'],checkpoint_sha256=b['checkpoint_SHA256'],epoch=500,global_step=348000,native_evaluator_metrics=native,metric_rule='COMMON_RAW64; seed123 historical float32 MAE retained separately',inference_seconds=time.perf_counter()-start)
   rows=[dict(test_row_id=i,jid=r['jid'],raw_pos=int(r['raw_pos']),structure_sha256=ident[i]['structure_sha256'],target=float(r['target']),prediction=float(r['prediction']),absolute_error=abs(err[i]),arm=b['arm'],seed=b['seed'],evaluation_tag='NEW_FINAL500_EVALUATION')for i,r in enumerate(rr)]
   h.csvwrite(out/'predictions.csv',rows);put(out/'metrics.json',metrics);put(out/'MODEL_STATE_AUDIT.json',dict(e,before=before,after=h.model_digest(m),unchanged=True));put(out/'RUNTIME_ENVIRONMENT.json',dict(gpu=gpu,torch=T.__version__,CUDA=T.version.cuda,TF32_matmul=T.backends.cuda.matmul.allow_tf32,cuDNN_benchmark=T.backends.cudnn.benchmark,deterministic_algorithms=T.are_deterministic_algorithms_enabled(),PID=os.getpid()))
   inputs();put(out/'TEST_MANIFEST.json',dict(evaluation_tag='NEW_FINAL500_EVALUATION',arm=b['arm'],seed=b['seed'],checkpoint=b['checkpoint'],checkpoint_sha256=b['checkpoint_SHA256'],epoch=500,global_step=348000,selection='FINAL_EPOCH500',Test_identity=p['test_identity'],Test_identity_SHA256=sha(p['test_identity']),normalization=p['normalization'],source_sha256=p['source_sha256'],code_sha256=p['runtime_code_hashes'],training=False,validation=False))
   hashes={q.name:sha(q)for q in out.iterdir()if q.is_file()};put(out/'TEST_COMPLETE.json',dict(status='TEST_COMPLETE',key=key,count=5572,epoch=500,checkpoint_sha256=b['checkpoint_SHA256'],files=hashes,completed=time.time()))
   hashes['TEST_COMPLETE.json']=sha(out/'TEST_COMPLETE.json')
   with(out/'SHA256SUMS').open('x')as f:
    for n,v in hashes.items():f.write(v+'  '+n+'\n')
   assert all(sha(out/n)==v for n,v in hashes.items());print('TEST_COMPLETE',key,str(out),flush=True)
  except BaseException as ex:
   if not(out/'STOP_REPORT.json').exists():put(out/'STOP_REPORT.json',dict(status='FAILED_NO_RETRY',error=repr(ex),key=key))
   raise
def main():
 a=argparse.ArgumentParser(allow_abbrev=False);g=a.add_mutually_exclusive_group(required=True);g.add_argument('--check',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--cpu-worker',action='store_true');a.add_argument('--arm',choices=['EP','Mask']);a.add_argument('--seed',type=int,choices=[123,42,3407]);x=a.parse_args()
 if x.check:check()
 else:
  assert x.arm and x.seed;key=x.arm+'_seed'+str(x.seed)
  if x.cpu_worker:cpu_worker(key)
  else:run(key)
if __name__=='__main__':main()
