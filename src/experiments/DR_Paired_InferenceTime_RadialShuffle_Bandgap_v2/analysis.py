"""Independent CPU metric/identity/paired analysis. Never compare Shuffle with historical NORMAL."""
import csv,hashlib,json,math,pathlib,statistics
import numpy as np
from common import *
def recalc(rows,std):
 y=np.asarray([r['normalized_target'] for r in rows],dtype=np.float64);q=np.asarray([r['normalized_prediction'] for r in rows],dtype=np.float64)
 raw=np.asarray([float(r['prediction'])-float(r['target']) for r in rows],dtype=np.float64)
 need(y.shape==q.shape and len(rows)>0 and np.isfinite(y).all() and np.isfinite(q).all() and np.isfinite(raw).all(),'Invalid metric arrays')
 return dict(count=len(rows),mae=float(np.mean(np.abs(q-y))*std),rmse=float(np.sqrt(np.mean((q-y)**2))*std),raw64_mae=float(np.mean(np.abs(raw))),raw64_rmse=float(np.sqrt(np.mean(raw**2))),metric_rule='original normalized-space MAE/RMSE x frozen train std',unit='eV')
def load_rows(path):
 with open(path) as f:rows=list(csv.DictReader(f))
 for r in rows:
  for k in ('seed','replicate','test_row_id','index','raw_pos'):r[k]=int(r[k])
  for k in ('target','normalized_target','prediction','normalized_prediction','absolute_error'):r[k]=float(r[k])
 return rows
def stats(values):
 values=list(values);return dict(n=len(values),mean=statistics.mean(values),sample_sd_ddof1=statistics.stdev(values) if len(values)>1 else None,min=min(values),max=max(values),range=max(values)-min(values))
def paired(normal,shuffle,std):
 need(identity(normal)==identity(shuffle),'DATA_ALIGNMENT_MISMATCH')
 nm=recalc(normal,std);sm=recalc(shuffle,std)
 return dict(paired_normal_mae=nm['mae'],paired_normal_rmse=nm['rmse'],shuffle_mae=sm['mae'],shuffle_rmse=sm['rmse'],delta_mae=sm['mae']-nm['mae'],delta_rmse=sm['rmse']-nm['rmse'],baseline_kind='CURRENT_RUN_SAME_SEED_SAME_PROCESS_NORMAL'),[dict(test_row_id=n.get('test_row_id',n['index']),jid=n['jid'],raw_pos=n['raw_pos'],target=n['target'],normalized_target=n['normalized_target'],normal_prediction=n['prediction'],shuffle_prediction=s['prediction'],prediction_difference=s['prediction']-n['prediction'],normal_absolute_error=abs(n['prediction']-n['target']),shuffle_absolute_error=abs(s['prediction']-s['target']),absolute_error_difference=abs(s['prediction']-s['target'])-abs(n['prediction']-n['target']),squared_error_difference=(s['prediction']-s['target'])**2-(n['prediction']-n['target'])**2) for n,s in zip(normal,shuffle)]
def compare_history(rows,old,nm,binding):
 need(identity(rows)==identity(old),'Historical ID/label/order mismatch; not a numerical reproduction issue')
 d=np.asarray([abs(a['prediction']-b['prediction']) for a,b in zip(rows,old)])
 return dict(status='INCONCLUSIVE',numeric_reproduction_is_not_gate=True,historical_prediction_sha256=binding['prediction_sha256'],historical_mae_reference=binding['historical_mae'],historical_rmse_reference=binding['historical_rmse'],current_normal_mae=nm['mae'],current_normal_rmse=nm['rmse'],max_abs_prediction_difference=float(d.max()),mean_abs_prediction_difference=float(d.mean()),mae_difference=nm['mae']-binding['historical_mae'],rmse_difference=nm['rmse']-binding['historical_rmse'])
def audit_count(rows,rep,seed):
 need(len(rows)==5572 and len({r['raw_pos'] for r in rows})==5572,'Incomplete/duplicate actual prediction array')
 need([r['test_row_id'] for r in rows]==list(range(5572)) and all(r['index']==r['test_row_id'] and r['material_id']==r['jid'] and r['replicate']==rep and r['seed']==seed for r in rows),'Prediction metadata/order/seed mismatch')
def summarize(batch,p,fixture=False):
 batch=pathlib.Path(batch);summary=[];normals=[];seedstats=[];identity_audits=[];pairrows=[];environments={}
 for seed in SEEDS:
  out=batch/f'seed_{seed}';done=read(out/'COMPLETE.json');need(done['status']=='COMPLETE_PAIRED_NORMAL_AND_FIVE_SHUFFLES','Incomplete seed')
  for name,h in done['outputs'].items():need(pathlib.Path(name).name==name and sha(out/name)==h,'Seed output hash mismatch')
  binding=p['bindings'][str(seed)];std=binding['normalization']['std'];normal=load_rows(out/'normal_predictions.csv');nm=recalc(normal,std)
  if not fixture:audit_count(normal,0,seed)
  saved=read(out/'normal_metrics.json')
  for key in ('mae','rmse','raw64_mae','raw64_rmse'):need(abs(nm[key]-saved[key])<=1e-12,'Saved NORMAL metric differs from full CSV recomputation')
  need(saved['historical_reproduction_status']=='INCONCLUSIVE','Historical reproduction falsely marked PASS')
  normals.append(dict(seed=seed,**nm,historical_mae_reference=binding['historical_mae'],historical_rmse_reference=binding['historical_rmse'],historical_reproduction_status='INCONCLUSIVE'))
  seedsummary=[]
  for rep in REPS:
   sh=load_rows(out/f'shuffle_rep{rep:02d}_predictions.csv')
   if not fixture:audit_count(sh,rep,seed)
   stat,diff=paired(normal,sh,std);row=dict(seed=seed,replicate=rep,**stat,historical_normal_mae_reference=binding['historical_mae'],historical_normal_rmse_reference=binding['historical_rmse'],historical_reproduction_status='INCONCLUSIVE')
   saved_sh=read(out/'shuffle_metrics.json')[rep-1]
   for k in ('shuffle_mae','shuffle_rmse','delta_mae','delta_rmse'):need(abs(row[k]-saved_sh[k])<=1e-12,'Shuffle metrics differ from independent CSV recalculation')
   summary.append(row);seedsummary.append(row);pairrows.extend(dict(seed=seed,replicate=rep,**v) for v in diff)
  seedstats.append(dict(seed=seed,paired_normal_mae=nm['mae'],paired_normal_rmse=nm['rmse'],**{k:stats(r[k] for r in seedsummary) for k in ('shuffle_mae','shuffle_rmse','delta_mae','delta_rmse')}))
  identity_audits.append(dict(seed=seed,rows=len(normal),normal_to_all_five_shuffle_identity='EXACT_MATCH',ordered_identity_sha256=hashlib.sha256(json.dumps(identity(normal),separators=(',',':')).encode()).hexdigest(),checkpoint_sha256=binding['checkpoint_sha256']))
  environments[str(seed)]=read(out/'RUNTIME_ENVIRONMENT.json')
 need(len({environments[str(s)]['pid'] for s in SEEDS})==3,'Seeds not independent processes')
 need(all(environments[str(s)]['normal_and_shuffle_same_process'] for s in SEEDS),'NORMAL/Shuffle process pairing lost')
 for key in ('gpu_query','pytorch','cuda_build','versions','tf32','cudnn','deterministic_algorithms','environment'):
  need(all(environments[str(s)][key]==environments['42'][key] for s in SEEDS),'Environment changed across seeds: '+key)
 csvwrite(batch/'NORMAL_METRICS.csv',normals);csvwrite(batch/'PAIRED_SHUFFLE_SUMMARY.csv',summary);csvwrite(batch/'PER_SAMPLE_PAIRED_DIFFERENCES.csv',pairrows)
 csvwrite(batch/'SEED_STATISTICS.csv',[dict(seed=s['seed'],paired_normal_mae=s['paired_normal_mae'],paired_normal_rmse=s['paired_normal_rmse'],**{k+'_'+v:x for k in ('shuffle_mae','shuffle_rmse','delta_mae','delta_rmse') for v,x in s[k].items()}) for s in seedstats])
 overall=dict(normal_across_training_seeds={k:stats(n[k] for n in normals) for k in ('mae','rmse')},per_seed=seedstats,across_training_seed_replicate_means={k:stats(s[k]['mean'] for s in seedstats) for k in ('shuffle_mae','shuffle_rmse','delta_mae','delta_rmse')},per_replicate_across_training_seeds={str(rep):{k:stats(r[k] for r in summary if r['replicate']==rep) for k in ('shuffle_mae','shuffle_rmse','delta_mae','delta_rmse')} for rep in REPS},interpretation='Five independently keyed permutations are conditional repeats within each trained model. Only3 training seeds; do not treat15 seed/replicate rows as15 independent training models.',historical_reproduction_status='INCONCLUSIVE')
 write(batch/'AGGREGATE_STATISTICS.json',overall);write(batch/'TEST_IDENTITY_AUDIT.json',identity_audits);write(batch/'RUNTIME_ENVIRONMENT.json',environments)
 write(batch/'HISTORICAL_REFERENCE.json',dict(status='INCONCLUSIVE',frozen_original_tolerance=p['original_tolerance'],original_failed_record=read(p['historical_failure']),failure_source_path=p['historical_failure'],failure_source_sha256=sha(p['historical_failure']),new_pairing_policy=p['history_policy'],warning='Historical metrics are references only; no delta uses historical NORMAL.'))
 with (batch/'FINAL_PAIRED_AUDIT.md').open('x') as f:f.write('# Paired inference-time RadialShuffle v2\n\n'+('CPU_SYNTHETIC_FIXTURE_ONLY\n\n' if fixture else '')+'NORMAL and5 Shuffle evaluations per seed share one loaded model, process and frozen Test identity. All primary metrics independently recalculated from complete saved arrays; delta always Shuffle minus this same-run NORMAL. Full sample differences and two-level seed/replicate summaries are provided. Original historical reproduction remains INCONCLUSIVE; original failure and thresholds preserved. No formal historical PASS is claimed.\n\nThis measures inference sensitivity of fixed trained models, not retraining causality. GPU numerical repeatability is not assumed; small deltas should be interpreted in light of the existing NORMAL noise baseline. No tolerance is changed. No Scatter Diagnostic or network intermediate tensor archive is used.\n')
 write(batch/'SOURCE_HASH_MANIFEST.json',dict(frozen_sources=p['source_sha256'],protocol_sha256=sha(HERE/'PROTOCOL.json'),outputs={str(q):sha(q) for q in batch.rglob('*') if q.is_file()}))
 write(batch/'COMPLETE.json',dict(status='COMPLETE_PAIRED_RADIALSHUFFLE_V2' if not fixture else 'COMPLETE_CPU_SYNTHETIC_FIXTURE_ONLY',seeds=list(SEEDS),replicates=list(REPS),historical_reproduction_status='INCONCLUSIVE',outputs={str(q.relative_to(batch)):sha(q) for q in batch.rglob('*') if q.is_file()}))
