"""Workflow control is stdlib-only. Torch is imported only inside authorized workers."""
import argparse,ast,contextlib,csv,datetime,hashlib,json,math,os,pathlib,statistics,subprocess,sys
from zoneinfo import ZoneInfo
HERE=pathlib.Path(__file__).resolve().parent;CODE=HERE.parent
sys.path.insert(0,str(CODE))
import run as base
BATCH=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/dr_radial_shuffle_fe_runs/batch_20261031_124144_403857'))
SEEDS=(42,123,3407)
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,data):
 p=base.output_path(p)
 with p.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
def sha(p):return base.sha(p)
def stamp():return datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
def verify_sources():
 p=read(HERE/'WORKFLOW_PROTOCOL.json')
 require(p['seed42_original_source_manifest_sha256']==p['sources'][str(CODE/'SOURCE_MANIFEST.json')],'Seed42 historical source manifest differs from frozen base')
 for path,h in p['sources'].items():require(sha(path)==h,'Frozen workflow/source changed: '+path)
 for path,h in read(CODE/'CPU_ACCEPTANCE.json')['tested_files'].items():require(sha(path)==h,'Frozen tested model/dependency changed: '+path)
 return p
def config(seed):return read(BATCH/f'seed_{seed}'/'config.json')
def scientific(c):
 return {k:c[k] for k in ('target','split_seed','epochs','batch_size','learning_rate','optimizer','weight_decay','pct_start','steps_per_epoch','total_steps','cache','original_protocol','normalization','selection','shuffle')}
def trainlog(seed):
 out=BATCH/f'seed_{seed}';records=[json.loads(v) for v in (out/'training.jsonl').read_text().splitlines()]
 require(len(records)==500,'Expected 500 training rows seed'+str(seed))
 for i,v in enumerate(records,1):
  require(v['epoch']==i and v['global_step']==i*696,'Training progress mismatch')
  require(all(math.isfinite(v['validation'][k]) for k in ('mae','rmse','normalized_float32_mae')) and math.isfinite(v['train_normalized_mse']),'Nonfinite history')
 require(scientific(config(seed))==scientific(config(42)),'Scientific configuration mismatch')
 require(config(seed)['training_seed']==seed,'Training seed mismatch')
 return records
def predictions(seed):
 out=BATCH/f'seed_{seed}';metric=read(out/'test_metrics.json')
 with (out/'test_predictions.csv').open() as f:rows=list(csv.DictReader(f))
 split=read(out/'split_ids.json')
 require(len(rows)==metric['count']==5572,'Test count mismatch')
 keys=[(int(v['raw_pos']),v['jid']) for v in rows]
 require(len(set(k[0] for k in keys))==len(set(k[1] for k in keys))==5572,'Duplicate raw_pos or material ID')
 require([k[1] for k in keys]==split['test_jids'],'Test order/split mismatch')
 errors=[]
 for v in rows:
  for k in ('target','prediction','absolute_error'):require(math.isfinite(float(v[k])),'Nonfinite CSV')
  e=float(v['prediction'])-float(v['target']);require(abs(abs(e)-float(v['absolute_error']))<1e-12,'Absolute error mismatch');errors.append(e)
 mae=math.fsum(abs(e) for e in errors)/len(rows);rmse=math.sqrt(math.fsum(e*e for e in errors)/len(rows))
 require(abs(mae-metric['mae'])<1e-12 and abs(rmse-metric['rmse'])<1e-12,'Saved metrics do not reproduce')
 cp=out/'final_epoch500.pt'
 require(metric['epoch']==500 and metric['selection']=='final500_not_best' and metric['validation_used_for_selection'] is False,'Wrong Test selection')
 require(metric['checkpoint']==str(cp) and sha(cp)==metric['checkpoint_sha256'],'Checkpoint SHA mismatch')
 require(sha(out/'test_predictions.csv')==metric['predictions_sha256'],'Prediction SHA mismatch')
 complete=read(out/'COMPLETE.json');require(complete['seed']==seed and complete['epoch']==500 and complete['global_step']==348000,'Completion mismatch')
 require(abs(complete['test']['mae']-metric['mae'])<1e-12 and abs(complete['test']['rmse']-metric['rmse'])<1e-12,'Completion Test mismatch')
 return rows,metric
def accept42():
 out=BATCH/'seed_42'
 for n in ('training.jsonl','final_epoch500.pt','test_predictions.csv','test_metrics.json','COMPLETE.json','split_ids.json','config.json','shuffle_config.json','console.log'):require((out/n).is_file(),'Seed42 missing '+n)
 trainlog(42);rows,metric=predictions(42)
 require(scientific(config(42))==scientific(read(CODE/'seed_42.json')),'Seed42 frozen config differs')
 require(read(out/'shuffle_config.json')==config(42)['shuffle'],'Seed42 Shuffle config mismatch')
 p=read(HERE/'WORKFLOW_PROTOCOL.json')
 for path,h in p['seed42_binding'].items():require(sha(path)==h,'Seed42 historical asset changed: '+path)
 require(config(42)['source_manifest_sha256']==p['seed42_original_source_manifest_sha256'],'Historical source identity mismatch')
 return {'status':'PASS_SKIP_NO_TRAIN_NO_TEST','seed':42,'count':len(rows),'mae':metric['mae'],'rmse':metric['rmse'],'checkpoint_sha256':metric['checkpoint_sha256']}
def preflight():
 verify_sources();receipt=accept42()
 require(not (BATCH/'CONTINUATION_ATTEMPT.json').exists(),'Prior continuation attempt; human review required')
 for seed in (123,3407):
  out=BATCH/f'seed_{seed}'
  require(not out.exists() and not out.is_symlink(),'Pending seed output exists; no overwrite or automatic recovery: '+str(out))
 return receipt
def derive_training():
 source=(CODE/'run.py').read_text();tree=ast.parse(source);f=next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='train')
 kept=[]
 for n in f.body:
  # Cut before the first Test inference; preserve final checkpoint save.
  if isinstance(n,ast.Assign) and any(isinstance(v,ast.Call) and isinstance(v.func,ast.Name) and v.func.id=='test_stream' for v in ast.walk(n)):break
  if isinstance(n,ast.If) and any(isinstance(v,ast.Call) and (isinstance(v.func,ast.Name) and v.func.id=='input' or isinstance(v.func,ast.Attribute) and v.func.attr=='isatty') for v in ast.walk(n)):continue
  kept.append(n)
 f.body=kept;f.name='_frozen_training_only';f=ast.fix_missing_locations(f)
 require(not any(isinstance(v,ast.Call) and isinstance(v.func,ast.Name) and v.func.id in ('test_stream','summarize') for v in ast.walk(f)),'Test leaked into training')
 ns=dict(vars(base));exec(compile(ast.Module(body=[f],type_ignores=[]),str(CODE/'run.py'),'exec'),ns)
 return ns[f.name],ast.dump(f,include_attributes=False)
def worker_authorized(a):
 require(a.authorized_by_workflow and os.environ.get('RS_WORKFLOW_AUTHORIZED')=='1','Use single-confirmation workflow launcher')
 verify_sources()
def training_worker(a):
 worker_authorized(a);require(a.seed in (123,3407),'Seed42 must be skipped')
 require(not (BATCH/f'seed_{a.seed}').exists(),'Output exists; no recovery')
 func,_=derive_training();a.run=True;a.batch_dir=str(BATCH);func(a)
 out=BATCH/f'seed_{a.seed}';trainlog(a.seed)
 write(out/'TRAINING_COMPLETE.json',dict(status='TRAINING_COMPLETE_NO_TEST',seed=a.seed,epoch=500,global_step=348000,checkpoint=str(out/'final_epoch500.pt'),checkpoint_sha256=sha(out/'final_epoch500.pt'),training_log_sha256=sha(out/'training.jsonl'),config_sha256=sha(out/'config.json'),test_run=False,workflow_protocol_sha256=sha(HERE/'WORKFLOW_PROTOCOL.json')))
 print('TRAINING_COMPLETE_NO_TEST seed'+str(a.seed),flush=True)
def training_complete(seed):
 if seed==42:return accept42()
 trainlog(seed);out=BATCH/f'seed_{seed}';j=read(out/'TRAINING_COMPLETE.json')
 require(j['status']=='TRAINING_COMPLETE_NO_TEST' and j['seed']==seed and j['epoch']==500 and j['global_step']==348000 and j['test_run'] is False,'Training incomplete')
 require(j['checkpoint']==str(out/'final_epoch500.pt') and j['checkpoint_sha256']==sha(out/'final_epoch500.pt'),'Training checkpoint mismatch')
 require(j['training_log_sha256']==sha(out/'training.jsonl') and j['config_sha256']==sha(out/'config.json'),'Training metadata mismatch')
 require(j['workflow_protocol_sha256']==sha(HERE/'WORKFLOW_PROTOCOL.json'),'Workflow identity changed')
 return j
@contextlib.contextmanager
def gpu_context():
 require(os.environ.get('CUDA_VISIBLE_DEVICES')=='1' and os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','Physical GPU1 only')
 import fcntl
 with open(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/.dr_multiseed_gpu1.lock'),'r') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  mapping=subprocess.check_output(['nvidia-smi','-i',__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid(),'--query-gpu=index,uuid','--format=csv,noheader'],text=True).strip()
  require(mapping.replace(' ','')==__import__('os').environ['MATFORMER_GPU_INDEX'] + ',' + __import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid(),'GPU1 mapping changed')
  busy=subprocess.check_output(['nvidia-smi','-i',__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid(),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
  require(not busy,'GPU1 occupied')
  yield mapping
def test_worker(a):
 worker_authorized(a);require(a.seed in (123,3407),'Never retest Seed42')
 for seed in (123,3407):training_complete(seed)
 phase=read(BATCH/'TRAINING_PHASE_COMPLETE.json');require(phase['status']=='ALL_TRAINING_COMPLETE','Test gated by all training')
 out=BATCH/f'seed_{a.seed}'
 for n in ('TEST_ATTEMPT.json','test_predictions.csv','test_metrics.json','COMPLETE.json'):require(not (out/n).exists(),'Test attempt/output exists; no retry '+n)
 cp=out/'final_epoch500.pt';j=training_complete(a.seed)
 write(out/'TEST_ATTEMPT.json',dict(seed=a.seed,checkpoint=str(cp),checkpoint_sha256=j['checkpoint_sha256'],mode='TEST_ONLY_NO_VALIDATION',protocol_sha256=sha(HERE/'WORKFLOW_PROTOCOL.json')))
 base.configure_runtime_paths(out)
 with gpu_context():
  from ppaic_s1_pilot.runtime import bootstrap,cpu_seed
  T=bootstrap(cpu_only=False);require(T.cuda.is_available() and T.cuda.device_count()==1,'Only mapped cuda:0 allowed')
  state=T.load(cp,map_location='cpu');require(state['epoch']==500 and state['global_step']==348000 and state['training_seed']==a.seed,'Wrong checkpoint internals')
  c=config(a.seed);require(state['protocol']==c,'Checkpoint config identity mismatch')
  norm=c['normalization'];cpu_seed(a.seed)
  from model import RadialShuffleDR
  m=RadialShuffleDR(c['original_protocol']['original_config']['model'],a.seed);m.load_state_dict(state['model'],strict=True);m.to('cuda:0');del state
  rows,metric=base.evaluate(m,base.test_stream(norm,T),norm,T,'cuda:0')
  split=read(out/'split_ids.json');require(len(rows)==5572 and len({v['raw_pos'] for v in rows})==5572 and [v['jid'] for v in rows]==split['test_jids'],'Test identities differ')
  with (out/'test_predictions.csv').open('x',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  write(out/'test_metrics.json',dict(metric,epoch=500,checkpoint=str(cp),checkpoint_sha256=sha(cp),selection='final500_not_best',predictions_sha256=sha(out/'test_predictions.csv'),validation_used_for_selection=False))
  write(out/'COMPLETE.json',dict(seed=a.seed,epoch=500,global_step=348000,test=metric))
 print('TEST_ONLY_COMPLETE seed'+str(a.seed),flush=True)
def aggregate(result_dir):
 verify_sources();accept42();data={};metrics=[]
 for seed in SEEDS:
  trainlog(seed);rows,m=predictions(seed);data[seed]=rows;metrics.append(dict(seed=seed,mae=m['mae'],rmse=m['rmse']))
  if seed!=42:training_complete(seed)
 reference=[(v['raw_pos'],v['jid'],float(v['target'])) for v in data[42]]
 for seed in (123,3407):require([(v['raw_pos'],v['jid'],float(v['target'])) for v in data[seed]]==reference,'Cross-seed Test IDs/order/ground truth differ')
 result_dir=base.output_path(result_dir);require(result_dir.parent==BATCH and result_dir.name.startswith('unified_test_results_'),'Wrong result root')
 result_dir.mkdir(exist_ok=False)
 with (result_dir/'DR_RadialShuffle_FE_summary.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['seed','mae','rmse']);w.writeheader();w.writerows(metrics)
 stat={name:{'mean':statistics.mean(v[name] for v in metrics),'sample_sd_ddof1':statistics.stdev(v[name] for v in metrics)} for name in ('mae','rmse')}
 write(result_dir/'AGGREGATE.json',stat)
 sources={}
 for seed in SEEDS:
  for n in ('config.json','split_ids.json','shuffle_config.json','final_epoch500.pt','training.jsonl','test_predictions.csv','test_metrics.json','COMPLETE.json'):
   p=BATCH/f'seed_{seed}'/n;sources[str(p)]=sha(p)
 sources[str(HERE/'WORKFLOW_PROTOCOL.json')]=sha(HERE/'WORKFLOW_PROTOCOL.json')
 write(result_dir/'SOURCE_HASH_MANIFEST.json',sources);write(result_dir/'UNIFIED_TEST_PROTOCOL.json',read(HERE/'WORKFLOW_PROTOCOL.json')['test_protocol'])
 write(result_dir/'FINAL_OUTPUT_AUDIT.json',dict(status='PASS',seeds=metrics,aggregate=stat,count=5572,seed42_reused=True,ids_order_labels_equal=True,prediction_paths={str(s):str(BATCH/f'seed_{s}'/'test_predictions.csv') for s in SEEDS}))
 with (result_dir/'FINAL_TEST_AUDIT.md').open('x') as f:f.write('# Unified Test audit\n\nPASS. Seed42 predictions reused read-only; Seed123/3407 final500 evaluated only after both training completions. IDs/order/raw_pos/ground truth, finite records, uniqueness, checkpoint/prediction hashes and independently recomputed MAE/RMSE match. No Validation in Test workers.\n\n'+json.dumps({'metrics':metrics,'statistics':stat},indent=2))
 print('UNIFIED_TEST_AUDIT_PASS '+str(result_dir),flush=True)
def run_child(mode,seed,logs):
 env=dict(os.environ,RS_WORKFLOW_AUTHORIZED='1')
 log=logs/f'seed_{seed}.{mode}.console.log'
 with log.open('x',buffering=1) as f:
  p=subprocess.Popen([sys.executable,'-B',str(HERE/'workflow.py'),mode,'--seed',str(seed),'--authorized-by-workflow'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,text=True,env=env)
  for line in p.stdout:print(line,end='',flush=True);f.write(line)
  code=p.wait()
 require(code==0,f'STOP {mode} seed{seed} exit={code}; no retry; log={log}')
def plan():
 receipt=preflight();s=stamp();logs=BATCH/('continuation_'+s);result=BATCH/('unified_test_results_'+s)
 return receipt,logs,result
def main():
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('dry-run','run','train','test','aggregate'));parser.add_argument('--seed',type=int,choices=(123,3407));parser.add_argument('--authorized-by-workflow',action='store_true');parser.add_argument('--result-dir');a=parser.parse_args()
 if a.mode in ('dry-run','run'):
  receipt,logs,result=plan()
  print(json.dumps(dict(seed42=receipt,batch=str(BATCH),sequence=['TRAIN123','TRAIN3407','ALL_TRAINING_COMPLETE','REUSE_TEST42','TEST123','TEST3407','AUDIT_AGGREGATE'],new_logs=str(logs),result_dir=str(result)),indent=2),flush=True)
  if a.mode=='dry-run':print('DRY RUN: no mkdir, Torch, checkpoint load, GPU probe or child training');return
  require(sys.stdin.isatty(),'Interactive launcher required')
  require(input('Type RUN DR RADIALSHUFFLE FE: ')=='RUN DR RADIALSHUFFLE FE','Incorrect phrase')
  import fcntl
  with (BATCH/'.continuation_workflow.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight();require(not (BATCH/'CONTINUATION_ATTEMPT.json').exists(),'Prior continuation attempt; human review required')
   write(BATCH/'CONTINUATION_ATTEMPT.json',dict(status='STARTED_NO_AUTO_RETRY',logs=str(logs),result_dir=str(result),protocol_sha256=sha(HERE/'WORKFLOW_PROTOCOL.json')))
   logs.mkdir(exist_ok=False)
   for seed in (123,3407):run_child('train',seed,logs);training_complete(seed)
   write(BATCH/'TRAINING_PHASE_COMPLETE.json',dict(status='ALL_TRAINING_COMPLETE',seeds=list(SEEDS),checkpoint_sha256={str(s):sha(BATCH/f'seed_{s}'/'final_epoch500.pt') for s in SEEDS}))
   for seed in (123,3407):run_child('test',seed,logs)
   aggregate(result)
 elif a.mode=='train':training_worker(a)
 elif a.mode=='test':test_worker(a)
 else:worker_authorized(a);aggregate(a.result_dir)
if __name__=='__main__':main()
