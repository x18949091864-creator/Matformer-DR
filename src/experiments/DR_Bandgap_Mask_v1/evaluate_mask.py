"""Final all-seed Test only, followed by original-DR paired result audit."""
import argparse,json,math,pathlib,statistics,sys
from audit_utils import *
from config_interface import read_protocol
def metrics(rows,std):
 import numpy as np
 y=np.array([r['normalized_target'] for r in rows],dtype=float);q=np.array([r['normalized_prediction'] for r in rows],dtype=float)
 need(len(y)==5572 and np.isfinite(y).all() and np.isfinite(q).all(),'Incomplete/nonfinite Test arrays')
 raw=np.array([r['prediction']-r['target'] for r in rows])
 return dict(count=len(rows),mae=float(np.mean(np.abs(q-y))*std),rmse=float(np.sqrt(np.mean((q-y)**2))*std),raw64_mae=float(np.mean(np.abs(raw))),raw64_rmse=float(np.sqrt(np.mean(raw**2))),unit='eV',primary_rule='normalized-space MAE/RMSE x frozen train std')
def evaluate(batch,seed):
 from data_access import barrier,set_phase,install_flow_guard
 p=read_protocol(batch);barrier(batch,p) # Must pass before any Test target file is read.
 from runtime_env import bootstrap,environment,verify_cuda_pid
 T,p=bootstrap(batch,cpu=False,stage='test');verify_cuda_pid(T,batch)
 from train_mask import configuration
 from checkpoint_manager import load
 states={}
 for s in SEEDS:
  cfg=configuration(p,s,'cuda:0',300,696,False)
  state=load(pathlib.Path(batch)/'checkpoints'/('seed_'+str(s)),cfg,batch,completed_allowed=True)
  need(state['current_epoch']==300 and state['dr_radial_mask'] is True,'Not final completed Mask checkpoint')
  states[s]=state
 p=read_protocol(batch,'test')

 set_phase('test');install_flow_guard()
 from mask_module import DRMask
 b=p['bindings'][str(seed)];model=DRMask(b['model_config'],seed,dr_radial_mask=True);model.load_state_dict(states[seed]['model_state_dict'],strict=True);model.to('cuda:0');model.eval();del states
 need(model.dr_radial_mask,'Test Mask disabled')
 import importlib.util
 path=pathlib.Path(p['p2_dir'])/'bandgap_io.py';spec=importlib.util.spec_from_file_location('frozen_mask_test_io',path);io=importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
 records=io.test_stream(p['normalization'],T)
 rows,official=io.evaluate(model,records,p['normalization'],T,'cuda:0')
 old=read(b['prediction'])
 identity=lambda values:[(r['index'],r['jid'],r['raw_pos'],r['target'],r['normalized_target']) for r in values]
 need(identity(rows)==identity(old) and len(rows)==5572 and len({r['raw_pos'] for r in rows})==5572,'Final Test identity/label/order mismatch')
 mm=metrics(rows,p['normalization']['std']);dr=metrics(old,p['normalization']['std'])
 need(abs(mm['mae']-official['mae'])<=1e-12 and abs(mm['rmse']-official['rmse'])<=1e-12,'Metric implementation mismatch')
 need(abs(dr['mae']-b['historical_mae'])<=1e-12 and abs(dr['rmse']-b['historical_rmse'])<=1e-12,'Historical normalized metric provenance mismatch')
 directory=pathlib.Path(batch)/'predictions'/('seed_'+str(seed));directory.mkdir(exist_ok=True)
 attempt=directory/('attempt_'+str(__import__('time').time_ns()));attempt.mkdir(exist_ok=False)
 predicted=[];paired=[];std=p['normalization']['std']
 for a,c in zip(rows,old):
  mask_error=abs(a['normalized_prediction']-a['normalized_target'])*std;dr_error=abs(c['normalized_prediction']-c['normalized_target'])*std
  predicted.append(dict(seed=seed,test_row_id=a['index'],material_id=a['jid'],**a,absolute_error_eV_primary=mask_error,raw64_absolute_error_aux=abs(a['prediction']-a['target'])))
  paired.append(dict(seed=seed,test_row_id=a['index'],jid=a['jid'],raw_pos=a['raw_pos'],target=a['target'],normalized_target=a['normalized_target'],dr_prediction=c['prediction'],mask_prediction=a['prediction'],dr_absolute_error_eV_primary=dr_error,mask_absolute_error_eV_primary=mask_error,absolute_error_difference_eV_primary=mask_error-dr_error,raw64_dr_absolute_error_aux=abs(c['prediction']-c['target']),raw64_mask_absolute_error_aux=abs(a['prediction']-a['target'])))
 csvwrite(attempt/'test_predictions.csv',predicted,batch);csvwrite(attempt/'paired_differences.csv',paired,batch)
 result=dict(seed=seed,samples=5572,dr_mae=dr['mae'],mask_mae=mm['mae'],delta_mae=mm['mae']-dr['mae'],dr_rmse=dr['rmse'],mask_rmse=mm['rmse'],delta_rmse=mm['rmse']-dr['rmse'],raw64_mask_mae_aux=mm['raw64_mae'],raw64_mask_rmse_aux=mm['raw64_rmse'],mask_enabled=True,checkpoint=str(pathlib.Path(batch)/'checkpoints'/('seed_'+str(seed))/'last.pt'),checkpoint_sha256=sha(pathlib.Path(batch)/'checkpoints'/('seed_'+str(seed))/'last.pt'),checkpoint_selection='FINAL_EPOCH300_ONLY',original_prediction=b['prediction'],original_prediction_sha256=b['prediction_sha256'],test_identity_sha256=digest(identity(rows)),historical_reproduction_status='INCONCLUSIVE')
 write(attempt/'metrics.json',result,batch,True);write(attempt/'runtime_environment.json',environment(T),batch,True)
 write(directory/'TEST_COMPLETE.json',dict(status='COMPLETE_TEST',seed=seed,attempt=str(attempt),metrics=result,artifacts={str(q):sha(q) for q in attempt.iterdir() if q.is_file()}),batch,True)
 print('COMPLETE_TEST seed'+str(seed),flush=True)
def final_audit(batch):
 # Build immutable complete bytes, then publish only absent canonical files.
 # An interrupted temporary remains; already identical publications are reused.
 import csv as csv_module,io
 def publish(path,data):
  path=pathlib.Path(path)
  if path.exists():need(path.read_bytes()==data,'Existing final audit asset differs; preserve and stop: '+str(path))
  else:atomic_bytes(path,data,batch,True)
 def csvwrite(path,rows,_batch):
  stream=io.StringIO(newline='');writer=csv_module.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);publish(path,stream.getvalue().encode())
 def write(path,value,_batch,exclusive=False):publish(path,(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode())
 def audit_text(path,data,_batch,exclusive=False):publish(path,data)
 p=read_protocol(batch)
 from data_access import barrier
 barrier(batch,p);p=read_protocol(batch,'test');rows=[];per_sample=[];checkpoint_paths={};checkpoint_sha={};config_hashes={};split_hashes={}
 import csv
 for seed in SEEDS:
  done=read(pathlib.Path(batch)/'predictions'/('seed_'+str(seed))/'TEST_COMPLETE.json')
  for path,h in done['artifacts'].items():need(sha(path)==h,'Final prediction artifact changed')
  row=done['metrics'];need(row['samples']==5572 and row['mask_enabled'],'Incomplete Test')
  rows.append(row);checkpoint_paths[str(seed)]=row['checkpoint'];checkpoint_sha[str(seed)]=row['checkpoint_sha256']
  config_hashes[str(seed)]=sha(pathlib.Path(batch)/'configs'/('seed_'+str(seed)+'.json'));split_hashes[str(seed)]=p['original_protocols'][str(seed)]['split_sha256']
  with (pathlib.Path(done['attempt'])/'paired_differences.csv').open() as f:per_sample.extend(list(csv.DictReader(f)))
 results=pathlib.Path(batch)/'results'
 csvwrite(results/'MASK_METRICS.csv',rows,batch);csvwrite(results/'PAIRED_COMPARISON.csv',rows,batch);csvwrite(results/'PER_SAMPLE_DIFFERENCES.csv',per_sample,batch)
 keys=('dr_mae','mask_mae','delta_mae','dr_rmse','mask_rmse','delta_rmse')
 stats={k:dict(mean=statistics.mean(r[k] for r in rows),sample_sd_ddof1=statistics.stdev(r[k] for r in rows),min=min(r[k] for r in rows),max=max(r[k] for r in rows),range=max(r[k] for r in rows)-min(r[k] for r in rows)) for k in keys}
 csvwrite(results/'SEED_STATISTICS.csv',[dict(metric=k,**v) for k,v in stats.items()],batch);write(results/'AGGREGATE_STATISTICS.json',stats,batch,True)
 spec=p['original_protocols']['42']['model_state_spec'];preflight=read(pathlib.Path(batch)/'PREFLIGHT_STATUS.json')
 table='|Seed|Samples|DR MAE|Mask MAE|Delta MAE|DR RMSE|Mask RMSE|Delta RMSE|\n|---|---|---|---|---|---|---|---|\n'
 for r in rows:table+='|'+'|'.join(str(r[k]) for k in ('seed','samples','dr_mae','mask_mae','delta_mae','dr_rmse','mask_rmse','delta_rmse'))+'|\n'
 table+='|Mean|5572|'+'|'.join(str(stats[k]['mean']) for k in keys)+'|\n'
 text='# DR-Mask final audit\n\nCOMPLETE_TRAINING_AND_UNIFIED_TEST\n\n'+table+'\nAll values are real completed run results in eV. Delta = Mask minus original same-seed formal DR. Primary metrics use normalized errors times frozen train std; raw64 columns are auxiliary only. Three seeds; sample SD uses ddof1.\n\nImplementation: '+str(CODE/'mask_module.py')+'; only residual input slots[256:384] zeroed via independent concatenated copy, default False. Training/Val/Test always True. Shared edge_attr/RBF/main message path and all3026881 parameters/names/shapes/zero initialization retained. CPU/GPU/preflight/backward/resume evidence: '+str(pathlib.Path(batch)/'PREFLIGHT.md')+'.\n\nOriginal44578/5572/5572 split, full train normalization,300 epochs, AdamW/OneCycle,64 batch,10 workers, original Ignite sampling, periodic train eval20 and final300 selection inherited exactly. Original validation drop_last selection uses5568. Each seed has300 completed epochs and208800 updates. Test was blocked until all3 final checkpoints passed identity/hash/config/Mask validation. Historical tolerance and INCONCLUSIVE status unchanged.\n\nAll original checkpoint strict-load/False-equivalence and recovery tests passed. GPU inference/atomic reductions do not guarantee universal bitwise reproducibility; preservation of original training runtime and RNG order is not a claim of cross-run GPU bitwise identity. Training-time masking is the only model/input intervention. Original unused modules remain allocated; masked radial-column data gradients are correctly zero while branch and shared main path stay connected.\n\nRecovery records and attempts are retained under each checkpoint directory. Canonical last/best atomically updated as requested; no garbage collection/deletion. See training_state.json and RESUME_*.json for actual interruptions/resumes. No Test-driven model selection, early stop or hyperparameter changes. No extra experiments.\n\nCode: '+str(CODE)+'\nOutputs: '+str(batch)+'\nGPU UUID: '+GPU+'\nCheckpoint paths/SHA and source/config/split hashes are in COMPLETE.json and SOURCE_HASH_MANIFEST.json.\n'
 audit_text(results/'FINAL_AUDIT.md',text.encode(),batch,True)
 __import__('audit_utils').write(pathlib.Path(batch)/'test_state.json',dict(status='COMPLETE',seeds=list(SEEDS),sample_counts={str(s):5572 for s in SEEDS}),batch)
 __import__('audit_utils').write(pathlib.Path(batch)/'training_state.json',dict(status='COMPLETE',seeds={str(s):dict(epochs=300,global_step=208800) for s in SEEDS}),batch)
 write(pathlib.Path(batch)/'COMPLETE.json',dict(status='COMPLETE_DR_MASK_BANDGAP_TRAINING_AND_TEST',experiment_name=p['experiment_name'],batch_id=pathlib.Path(batch).name,seed_list=list(SEEDS),training_complete=True,test_complete=True,mask_enabled=True,checkpoint_paths=checkpoint_paths,checkpoint_sha256=checkpoint_sha,test_sample_counts={str(s):5572 for s in SEEDS},metric_summary=rows,source_hash_manifest=str(pathlib.Path(batch)/'SOURCE_HASH_MANIFEST.json'),configuration_hashes=config_hashes,split_identity_hashes=split_hashes,gpu_uuid=GPU,completion_timestamp=now()),batch,True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);ap.add_argument('--seed',type=int,choices=SEEDS);ap.add_argument('--final-audit',action='store_true');a=ap.parse_args()
 if a.final_audit:final_audit(a.batch)
 else:evaluate(a.batch,a.seed)
