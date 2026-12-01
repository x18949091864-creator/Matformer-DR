"""Metadata-first admission, controlled CPU identity checks and dry-run."""
import argparse,subprocess,shutil,gzip,zipfile
from common import *
def prepare():
 (CODE/'generated').mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
 batch=OUT/('batch_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));batch.mkdir(exist_ok=False);(batch/'logs').mkdir()
 frozen={};bindings={}
 def track(q):
  q=pathlib.Path(q);frozen[str(q)]=sha(q);return q
 # Foundation CMS records are inputs, never rewritten.
 cms=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'dr_cms_evidence_analysis/audit_20261103_152104_827755'))
 for n in ['MASTER_EXPERIMENT_LEDGER.csv','EXPERIMENT_IDENTITY_AUDIT.md','CHECKPOINT_SELECTION_FAIRNESS_AUDIT.md','SOURCE_HASH_MANIFEST.json']:track(cms/n)
 old=read(ROOT/'experiments/DR_InferenceTime_RadialShuffle_FE_v1/PROTOCOL.json')
 for q,h in old['source_sha256'].items():
  # Verify immutable model/data/evaluation sources required by this Test only.
  if q.endswith('.json.zip') or q.endswith('ids_train_val_test.json') or q.endswith('.py') and ('ppaic_' in q or 'matformer/' in q):
   need(sha(q)==h,'Historical source changed: '+q);track(q)
 for seed in SEEDS:
  d=RUNS[seed];cfg=read(track(d/'config.json'));pr=cfg['protocol'];complete=read(track(d/'completed.json'));latest=read(track(d/'latest.json'))
  cp=track(d/'epoch_500/state.pt');commit=read(track(d/'epoch_500/commit.json'))
  need(sha(cp)==latest['sha256']==commit['ephemeral']['state.pt'],'Final hash inconsistent')
  need(complete['epochs']==latest['epoch']==commit['epoch']==500 and complete['global_step']==348000,'Incomplete or zero-based epoch ambiguity')
  need(cfg['seed']==pr['seed']==seed and pr['arm'] in ['dr','A2-Dense-Radial-Control'] and cfg['epochs']==500,'Wrong DR identity')
  need(pr['original_baseline_config']['target']=='formation_energy_peratom' and cfg['parameters']['total']==3026881,'Wrong target or parameter count')
  # Reconstruct all500 log/commit links; archived Home paths are resolved by epoch suffix plus SHA.
  epoch_dirs={};ed=d/'epoch_500';expected_hash=None
  for epoch in range(500,0,-1):
   if not ed.exists():
    try:ed=R/ed.relative_to(P)
    except ValueError:pass
   need(ed.exists(),'Ancestry directory genuinely missing: '+str(ed))
   if expected_hash:need(sha(ed/'commit.json')==expected_hash,'Parent commit chain mismatch')
   c=read(track(ed/'commit.json'));m=read(track(ed/'metrics.json'))
   need(c['epoch']==m['epoch']==epoch and m['global_step']==696*epoch,'Training epoch/step gap')
   for name,h in c['permanent'].items():q=track(ed/name);need(sha(q)==h,'Permanent training record changed')
   epoch_dirs[str(epoch)]=str(ed)
   if epoch>1:
    need(c['parent'] is not None,'Missing parent');expected_hash=c['parent']['sha256'];ed=pathlib.Path(c['parent']['directory'])
   else:need(c['parent'] is None,'Unexpected first parent')
  # Existing reliable final500 predictions: require exact full-state hash, never names alone.
  found=[]
  for root in [R,P]:
   for run in root.iterdir():
    if not run.is_dir() or not any(x in run.name.lower() for x in ['eval','test','final500']):continue
    for report in [run/'evaluation_report.json',run/'test_report.json']:
     if not report.exists():continue
     r=read(report)
     if r.get('checkpoint_sha256')==sha(cp):
      pred=r.get('prediction_file',r.get('test_predictions'));h=r.get('prediction_sha256',r.get('test_predictions_sha256'))
      if pred and pathlib.Path(pred).exists() and h and sha(pred)==h:found.append(dict(report=str(track(report)),prediction=str(track(pred))))
  bindings[str(seed)]=dict(seed=seed,run=str(d),checkpoint=str(cp),checkpoint_sha256=sha(cp),protocol=pr,parameters=cfg['parameters'],epoch_directories=epoch_dirs,existing_final500_tests=found,best_reference=old['bindings'][str(seed)])
 # Frozen original split and shuffle cross-reference.
 split_path=ROOT/'ppaic_s1_full/original_protocol/data.py';track(split_path)
 cache=P/'prepared_original_dense_seed123_v1'
 print('CACHE_FILES', [q.name for q in cache.iterdir() if q.is_file()],flush=True)
 prepared=read(track(cache/'prepared.json'));split=read(track(cache/'split_manifest.json'));norm=bindings['42']['protocol']['normalization']
 for seed in SEEDS:need(bindings[str(seed)]['protocol']['split_sha256']==sha(cache/'split_manifest.json') and bindings[str(seed)]['protocol']['normalization']==norm,'Split/norm inconsistent')
 shuffle=P/'dr_radial_shuffle_fe_runs/batch_20261031_124144_403857'
 expected=[]
 for seed in SEEDS:
  sd=shuffle/('seed_'+str(seed));sm=read(track(sd/'test_metrics.json'));sc=read(track(sd/'config.json'))
  track(sd/'test_predictions.csv');track(sd/'final_epoch500.pt')
  need(sha(sd/'final_epoch500.pt')==sm['checkpoint_sha256'] and sha(sd/'test_predictions.csv')==sm['predictions_sha256'],'Shuffle final checksum mismatch')
  need(sc['normalization']==norm and sm['epoch']==500,'Shuffle protocol mismatch')
  with (sd/'test_predictions.csv').open() as f:rows=list(csv.DictReader(f))
  identity=[(int(r['raw_pos']),r['jid'],float(r['target'])) for r in rows];need(len(identity)==5572,'Shuffle incomplete')
  if expected:need(identity==expected,'Shuffle seed identities differ')
  expected=identity
 for seed in SEEDS:
  oldb=bindings[str(seed)]['best_reference'];track(oldb['prediction']);need(sha(oldb['prediction'])==oldb['prediction_sha256'],'Original Test source changed')
  original=[json.loads(x) for x in pathlib.Path(oldb['prediction']).read_text().splitlines() if x]
  need([(int(r['raw_pos']),r['jid'],float(r['target'])) for r in original]==expected,'Original/Shuffle Test identities differ')
 archive=track(pathlib.Path(split['archive_path']));need(sha(archive)==split['archive_sha256'],'Original frozen archive SHA mismatch')
 with zipfile.ZipFile(archive) as z:raw=json.loads(z.read(next(n for n in z.namelist() if n.endswith('.json'))))
 need(all(raw[pos]['jid']==jid and float(raw[pos]['formation_energy_peratom'])==y for pos,jid,y in expected),'Raw FE Test labels mismatch')
 for q in [R/'eval_dense490_console.py',ROOT/'ppaic_s1_full/multiseed/evaluate.py',ROOT/'experiments/DR_RadialShuffle_FE_JARVIS_v1/run.py']:track(q)
 p=dict(batch=str(batch),bindings=bindings,frozen_inputs=frozen,normalization=norm,expected_identity=expected,shuffle_batch=str(shuffle),code_hashes={},gpu_uuid=GPU,metric_policy={'42':'raw64 saved-array MAE/RMSE','123':'exact historical normalized float32 batch64 MAE and CUDA float64 sum RMSE','3407':'raw64 saved-array MAE/RMSE'},test_batch_size=64,num_workers='direct graph iterator; historical infer_stream, no DataLoader',historical_partial_batch=4,required_gpu_confirmation='RUN DR FE FINAL500 TEST')
 write(batch/'PROTOCOL.json',p)
 return batch
def cpu_accept(batch):
 p=read(batch/'PROTOCOL.json')
 # All three metadata/hash admissions above completed before the first torch load.
 T=setup(batch,'cpu_acceptance',cpu=True,codegen=True)
 from ppaic_s1_pilot.runtime import cpu_seed
 from torch_geometric.data import Data
 receipts=[]
 for seed in SEEDS:
  b=p['bindings'][str(seed)];state=checkpoint(b,T);model=create_model(seed,b['protocol']['original_baseline_config']['model'])
  need(sum(x.numel() for x in model.parameters())==3026881,'Wrong instantiated architecture count')
  model.load_state_dict(state['model'],strict=True);model.eval()
  need(all(h['record']==read(pathlib.Path(b['epoch_directories'][str(h['record']['epoch'])])/'metrics.json') for h in state['history']),'State full history differs')
  receipts.append(dict(seed=seed,checkpoint=b['checkpoint'],sha256=b['checkpoint_sha256'],completed_epoch=state['completed_epoch'],global_step=state['global_step'],strict_load=True,tensors_finite=True,parameters=3026881,epoch_semantics='one-based completed_epoch; all500 history records and348000 steps verified'))
  del state,model
 # Exercise the actual historical evaluator and64+4 tail using only synthetic CPU graphs.
 class Dummy(T.nn.Module):
  def forward(self,g):return T.full((g.num_graphs,),.25)
 g=Data(x=T.zeros(2,92),edge_index=T.tensor([[0,1],[1,0]]),edge_attr=T.tensor([[1.,0,0],[-1.,0,0]]),pilot_geo=T.zeros(2,1),pilot_gate=T.zeros(2),pilot_physical=T.ones(2,dtype=T.bool),shuffle_id=T.tensor([0]))
 fixture=[]
 for i in range(5572):
  h=g.clone();h.shuffle_id=T.tensor([i]);fixture.append((h,0.,'SYNTHETIC-'+str(i),p['normalization']['mean']))
 test=[]
 for seed in [123,42]:
  out=batch/('cpu_synthetic_'+str(seed)+'.jsonl');rows,m=evaluate(seed,T,Dummy().eval(),iter(fixture),p['normalization'],'cpu',out)
  expected=.25*p['normalization']['std']
  need(len(rows)==5572 and abs(m['mae']-expected)<1e-7 and abs(m['rmse']-expected)<1e-12,'CPU actual-evaluator synthetic acceptance failed')
  test.append(dict(seed_metric=seed,count=len(rows),actual=m,expected=expected,device_override='cuda:0 literal mapped to cpu ONLY in synthetic123 AST fixture; production AST unmodified'))
 write(batch/'CPU_ACCEPTANCE.json',dict(status='PASS_CPU_ONLY',checkpoint_identities=receipts,synthetic_evaluators=test,no_gpu_calls=True))
 p['code_hashes']=snapshot_code();write(batch/'FROZEN_PROTOCOL.json',p)
 for name,text in [
 ('CHECKPOINT_IDENTITY_AUDIT.md','# Checkpoint identity\n\nAll three true original DR FE final500 checkpoints were admitted by completion records, full500 commit/log links, SHA, CPU completed_epoch/global_step/history and strict model loading.300? No:500 completed epochs,348000 updates,696 steps per epoch. Last current weights selected, never best-model snapshots.\n\n'+json.dumps(receipts,indent=2)),
 ('ORIGINAL_DR_PROTOCOL_AUDIT.md','# Frozen Test protocol\n\nJARVIS dft_3d / formation_energy_peratom / eV/atom. Split seed123;5572 original ordered raw-position rows; graph cutoff8/max-neighbors12/cgcnn92/RBF128/five layers; batch64 plus final4, eval/no_grad. Frozen train mean/std used verbatim. No Validation, optimizer or model selection. Seed123 reuses the historical console evaluate AST, other seeds the historical infer_stream+metrics AST. Graph iterator reuses historical frozen test_stream. Only primary checkpoint selection changes to final500. Parameter count3026881.\n\nSelection alignment with Shuffle does not make RNG/optimization trajectories identical. Shuffle training has effective_workers0; stochastic permutation changes the optimization path. Formal123 float32 MAE is retained; common raw64 metrics are additional harmonized diagnostics for cross-model comparison.\n'),
 ('PREFLIGHT.md','# PREFLIGHT\n\nPASS_CPU_STATIC_AWAITING_MANUAL_CONFIRMATION\n\nAll three checkpoint metadata/history/SHA/internal identity/finite tensors/strict loads passed. Original complete Test identity and normalization verified against frozen prior DR and Shuffle. Actual historical evaluators passed synthetic64+4 CPU tests. Bash/Python/AST checks recorded separately. GPU UUID restriction is static; actual GPU availability/UUID/PID checks run only after terminal confirmation. No GPU or actual Test was run. No final scores or COMPLETE.json are generated. Model load uses current model, never best snapshot. See CPU_ACCEPTANCE.json and STATIC_ACCEPTANCE.json.\n')]:
  (batch/name).write_text(text)
 write(batch/'TEST_IDENTITY_AUDIT.json',dict(status='PASS_FROZEN_SAVED_IDENTITIES',count=5572,rows=p['expected_identity'],normalization=p['normalization'],actual_final500_test_executed=False))
 write(batch/'SOURCE_HASH_MANIFEST.json',dict(frozen_inputs=p['frozen_inputs'],code=p['code_hashes']))
 return p
def static(batch):
 checks=[]
 for q in CODE.rglob('*.py'):
  compile(q.read_text(),str(q),'exec');tree=ast.parse(q.read_text())
  for n in ast.walk(tree):
   if isinstance(n,ast.Call):
    f=n.func;name=f.attr if isinstance(f,ast.Attribute) else f.id if isinstance(f,ast.Name) else ''
    need(name not in ['backward','create_supervised_trainer','Adam','AdamW','SGD'],'Training/optimizer call forbidden')
  checks.append(str(q))
 subprocess.run(['bash','-n',str(CODE/'run_final500_gpu1.sh')],check=True)
 write(batch/'STATIC_ACCEPTANCE.json',dict(status='PASS',python_files=checks,bash=True,ast_no_training_optimizer_backward=True,default_mode='dry-run',GPU_calls_in_preflight=False))
def dry(batch):
 p=read(batch/'FROZEN_PROTOCOL.json');verify(p)
 lines=['DR FE FINAL500 TEST — DRY RUN ONLY','Batch: '+str(batch),'GPU required at manual run: '+GPU+' -> cuda:0','No GPU query/import/inference is executed by dry-run.','Seeds:42 ->123 ->3407;5572 rows each;batch64+4','Selection: current epoch500 state.model, NEVER best_model','Mean/std: '+json.dumps(p['normalization'])]
 for seed in SEEDS:
  b=p['bindings'][str(seed)];lines+=['Seed'+str(seed)+' checkpoint: '+b['checkpoint'],'SHA256: '+b['checkpoint_sha256'],'Seed output: '+str(batch/('seed_'+str(seed))),'Existing verified Final500 tests: '+str(b['existing_final500_tests'])]
 lines+=['Summary: '+str(batch/'DR_VS_SHUFFLE_FINAL500.csv'),'Confirmation: RUN DR FE FINAL500 TEST','All static+CPU checks passed; formal GPU Test awaits terminal confirmation.']
 text='\n'.join(lines)+'\n';print(text,flush=True)
 if not(batch/'DRY_RUN.txt').exists():(batch/'DRY_RUN.txt').write_text(text)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--batch');a=ap.parse_args()
 if a.prepare:
  b=None
  try:
   b=prepare();static(b);cpu_accept(b);dry(b)
  except BaseException as error:
   if b is None:b=max(OUT.glob('batch_*'),key=lambda q:q.stat().st_mtime)
   write(b/'STOP_REPORT.json',dict(status='DR_FE_FINAL500_CHECKPOINT_INCOMPLETE_OR_PREFLIGHT_FAILED',error=repr(error)));raise
  print('READY_BATCH='+str(b))
 else:dry(pathlib.Path(a.batch))
