"""CPU-only independent audit of completed Test CSVs. Never infers or trains."""
import csv,json,math,pathlib,statistics
from audit_utils import *
from config_interface import read_protocol
def run():
 p=read_protocol(B:=OUT/'batch_20261102_190048_513116','test')
 a=sorted((B/'test_restart_attempts').iterdir())[-1];pre=read(a/'PREFLIGHT.json')
 for q,h in pre['training_assets'].items():need(sha(q)==h,'Frozen training asset changed: '+q)
 need(sha(B/'logs/seed_42/test.log')==pre['old_failed_test_log_sha256'],'Old failed log changed')
 need(sha(CODE/'test_only_restart_v1.py')==pre['restart_source_sha256'],'Test restart source changed')
 complete=read(B/'COMPLETE.json');need(complete['training_complete'] and complete['test_complete'],'Incomplete pipeline')
 split=read(p['split_manifest']);result=[];all_pairs=[]
 for seed in SEEDS:
  done=read(B/'predictions'/('seed_'+str(seed))/'TEST_COMPLETE.json')
  for q,h in done['artifacts'].items():need(sha(q)==h,'Test artifact SHA mismatch')
  old=read(p['bindings'][str(seed)]['prediction'])
  with (pathlib.Path(done['attempt'])/'test_predictions.csv').open() as f:rows=list(csv.DictReader(f))
  with (pathlib.Path(done['attempt'])/'paired_differences.csv').open() as f:pairs=list(csv.DictReader(f))
  need(len(rows)==len(old)==len(pairs)==5572,'Wrong Test count')
  ae=[];sq=[];de=[];ds=[]
  for i,(r,o,z) in enumerate(zip(rows,old,pairs)):
   need(int(r['test_row_id'])==int(r['index'])==o['index']==i,'Test row ordering')
   need(r['material_id']==r['jid']==o['jid']==split['test_jids'][i],'Material identity')
   need(int(r['raw_pos'])==o['raw_pos']==split['test_raw_positions'][i],'Raw position')
   for k in ['target','normalized_target']:need(float(r[k])==o[k],'Target differs')
   nums=[float(r[k]) for k in ['prediction','target','normalized_prediction','normalized_target']]
   need(all(math.isfinite(x) for x in nums),'Nonfinite prediction/target')
   e=nums[2]-nums[3];d=o['normalized_prediction']-o['normalized_target'];std=p['normalization']['std']
   ae.append(abs(e)*std);sq.append(e*e*std*std);de.append(abs(d)*std);ds.append(d*d*std*std)
   need(abs(float(r['absolute_error_eV_primary'])-abs(e)*std)<1e-12,'Primary error differs')
   need(z['jid']==r['jid'] and int(z['test_row_id'])==i and int(z['raw_pos'])==int(r['raw_pos']),'Paired identity differs')
   need(abs(float(z['absolute_error_difference_eV_primary'])-(abs(e)-abs(d))*std)<1e-12,'Paired delta differs')
  m=dict(seed=seed,samples=5572,dr_mae=statistics.mean(de),mask_mae=statistics.mean(ae),dr_rmse=math.sqrt(statistics.mean(ds)),mask_rmse=math.sqrt(statistics.mean(sq)))
  m.update(delta_mae=m['mask_mae']-m['dr_mae'],delta_rmse=m['mask_rmse']-m['dr_rmse'])
  for k in ['dr_mae','mask_mae','dr_rmse','mask_rmse','delta_mae','delta_rmse']:need(abs(m[k]-done['metrics'][k])<1e-12,'Independent metric mismatch')
  need(done['metrics']['checkpoint_sha256']==sha(B/'checkpoints'/('seed_'+str(seed))/'last.pt'),'Checkpoint mismatch')
  result.append(m);all_pairs.extend(pairs)
 with (B/'results/MASK_METRICS.csv').open() as f:table=list(csv.DictReader(f))
 with (B/'results/PAIRED_COMPARISON.csv').open() as f:paired_table=list(csv.DictReader(f))
 need(table==paired_table and len(table)==3,'Summary tables differ')
 for r,m in zip(table,result):
  need(int(r['seed'])==m['seed'],'Summary seed order')
  for k in ['dr_mae','mask_mae','dr_rmse','mask_rmse','delta_mae','delta_rmse']:need(abs(float(r[k])-m[k])<1e-12,'CSV summary differs')
 with (B/'results/PER_SAMPLE_DIFFERENCES.csv').open() as f:need(list(csv.DictReader(f))==all_pairs,'Combined paired rows differ')
 agg=read(B/'results/AGGREGATE_STATISTICS.json')
 for k,v in agg.items():
  values=[r[k] for r in result]
  expected=dict(mean=statistics.mean(values),sample_sd_ddof1=statistics.stdev(values),min=min(values),max=max(values),range=max(values)-min(values))
  for name,x in expected.items():need(abs(v[name]-x)<1e-12,'Seed statistic differs')
 need((a/'COMPLETE_TEST_ONLY.json').exists() and (a/'TRAINING_ASSETS_UNCHANGED.json').exists(),'Test-only controller not finished')
 audit=dict(status='PASS_INDEPENDENT_CPU_TEST_AUDIT',rows=16716,seeds=result,training_assets_unchanged=True,old_failed_test_log_preserved=True,all_test_ids_order_labels_equal=True,independent_primary_metrics=True,unit='eV',delta_definition='DR-Mask minus original DR',attempt=str(a),timestamp=now())
 write(B/'results/INDEPENDENT_TEST_AUDIT.json',audit,B,True)
 write(B/'results/TEST_RESTART_SOURCE_MANIFEST.json',dict(frozen_training_and_model_source_manifest=str(B/'SOURCE_HASH_MANIFEST.json'),new_test_only_sources={str(q):sha(q) for q in [CODE/'test_only_restart_v1.py',pathlib.Path(__file__)]},test_attempt=str(a),checkpoint_sha256={str(s):sha(B/'checkpoints'/('seed_'+str(s))/'last.pt') for s in SEEDS},output_sha256={str(q):sha(q) for q in (B/'results').iterdir() if q.is_file()}),B,True)
 print(json.dumps(audit,indent=2))
if __name__=='__main__':run()
