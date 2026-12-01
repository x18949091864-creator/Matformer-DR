"""Frozen adapter synthetic checks plus production-config and paired-report CPU tests."""
import contextlib,copy,datetime,io,json,os,pathlib,subprocess,sys
from common import *
def run():
 p=verify();code_paths(p);os.environ['CUDA_VISIBLE_DEVICES']=''
 preflight=pathlib.Path(p['preflight_report']).parent;cache=preflight/('cpu_cache_'+datetime.datetime.now().strftime('%H%M%S_%f'));cache.mkdir(exist_ok=False)
 for key in ('MPLCONFIGDIR','XDG_CACHE_HOME','TORCH_HOME'):
  directory=cache/key.lower();directory.mkdir();os.environ[key]=str(directory)
 # Execute the unchanged SHA-pinned v1 CPU acceptance against our exact adapter alias.
 from ppaic_s1_pilot.runtime import bootstrap
 bootstrap(cpu_only=True)
 import adapter
 need(adapter.Adapter is adapter.frozen.Adapter,'New adapter is not exactly frozen v1 class')
 original_cpu=pathlib.Path(p['p2_dir'])/'cpu_checks.py';stdout=io.StringIO()
 with contextlib.redirect_stdout(stdout):exec(compile(original_cpu.read_text(),str(original_cpu),'exec'),{'__file__':str(original_cpu),'__name__':'frozen_v1_cpu_acceptance'})
 receipt=json.loads(stdout.getvalue());need(receipt['status']=='PASS_SYNTHETIC_CPU_ONLY' and len(receipt['results'])==3,'Original adapter synthetic acceptance failed')
 import torch as T
 from analysis import paired,recalc,stats,summarize,load_rows,compare_history,audit_count
 full=read(p['bindings']['42']['prediction']);metadata=[dict(r,seed=42,replicate=0,test_row_id=r['index'],material_id=r['jid']) for r in full];audit_count(metadata,0,42)
 corrupt=copy.deepcopy(metadata);corrupt[0]['seed']=123
 try:audit_count(corrupt,0,42);raise AssertionError('Wrong model seed accepted')
 except RuntimeError as e:need('seed mismatch' in str(e),'Wrong seed rejection')
 fixture=preflight/('CPU_SYNTHETIC_PAIRED_FIXTURE_'+datetime.datetime.now().strftime('%H%M%S_%f'));fixture.mkdir(exist_ok=False)
 (fixture/'SYNTHETIC_ONLY.md').write_text('Synthetic CPU predictions only. Not official Test results.\n')
 for seed in SEEDS:
  out=fixture/f'seed_{seed}';out.mkdir();norm=p['bindings'][str(seed)]['normalization'];std=norm['std'];mean=norm['mean'];normal=[]
  for i in range(3):
   target=mean+std*i;pred=i+0.1*(i+1);physical=mean+std*pred
   normal.append(dict(index=i,jid='SYNTHETIC-'+str(i),raw_pos=100+i,target=target,normalized_target=float(i),prediction=physical,normalized_prediction=pred,absolute_error=abs(physical-target)))
  nm=recalc(normal,std);save_predictions(out/'normal_predictions.csv',normal,seed,0);write(out/'normal_metrics.json',dict(nm,historical_reproduction_status='INCONCLUSIVE'))
  results=[]
  for rep in REPS:
   sh=copy.deepcopy(normal)
   for row in sh:row['normalized_prediction']+=rep*.01;row['prediction']=mean+std*row['normalized_prediction'];row['absolute_error']=abs(row['prediction']-row['target'])
   metric,diff=paired(normal,sh,std);need(abs(metric['delta_mae']-rep*.01*std)<1e-12,'Paired baseline used wrong NORMAL')
   save_predictions(out/f'shuffle_rep{rep:02d}_predictions.csv',sh,seed,rep);results.append(dict(seed=seed,replicate=rep,**metric))
   broken=copy.deepcopy(sh);broken[0]['raw_pos']+=1
   try:paired(normal,broken,std);raise AssertionError('ID mismatch accepted')
   except RuntimeError as e:need('DATA_ALIGNMENT_MISMATCH' in str(e),'Wrong mismatch rejection')
  # Huge numeric historical differences must remain report-only, with identical IDs.
  historical=copy.deepcopy(normal)
  for row in historical:row['prediction']+=1000
  history=compare_history(normal,historical,nm,p['bindings'][str(seed)])
  need(history['status']=='INCONCLUSIVE' and history['numeric_reproduction_is_not_gate'] and history['max_abs_prediction_difference']>p['original_tolerance']['max_prediction'],'Historical numeric gate was retained incorrectly')
  write(out/'shuffle_metrics.json',results)
  env={key:'CPU_SYNTHETIC_ONLY' for key in ('gpu_query','pytorch','cuda_build','versions','tf32','cudnn','deterministic_algorithms','environment')};env.update(pid=seed,normal_and_shuffle_same_process=True)
  write(out/'RUNTIME_ENVIRONMENT.json',env);write(out/'COMPLETE.json',dict(status='COMPLETE_PAIRED_NORMAL_AND_FIVE_SHUFFLES',outputs={q.name:sha(q) for q in out.iterdir() if q.is_file()}))
 summarize(fixture,p,fixture=True)
 with (fixture/'PAIRED_SHUFFLE_SUMMARY.csv').open() as f:summary=list(csv.DictReader(f))
 need(len(summary)==15 and all(r['historical_reproduction_status']=='INCONCLUSIVE' and r['baseline_kind']=='CURRENT_RUN_SAME_SEED_SAME_PROCESS_NORMAL' for r in summary),'Paired summary/status wrong')
 for row in summary:need(abs(float(row['delta_mae'])-int(row['replicate'])*.01*p['bindings'][row['seed']]['normalization']['std'])<1e-12,'Saved paired summary delta wrong')
 need(abs(stats([1,2,3])['sample_sd_ddof1']-1)<1e-12,'ddof1 statistics wrong')
 from entry import command
 batch=OUT/'batch_20991231_235959_999999';need(not batch.exists(),'Mock batch path exists');mocks=[]
 for seed in SEEDS:
  result=subprocess.run(command(seed,batch,mock=True),cwd='/tmp',capture_output=True,text=True,env=dict(os.environ,TMPDIR='/tmp',TEMP='/tmp',TMP='/tmp',PYTHONDONTWRITEBYTECODE='1'))
  need(result.returncode==0,result.stderr);j=json.loads(result.stdout);need(not j['torch_imported'] and j['protocol_sha256']==sha(HERE/'PROTOCOL.json') and j['plan']['seed']==seed,'Formal config/worker mock failed');mocks.append(j)
 need(len({r['pid'] for r in mocks})==3 and not batch.exists(),'Mock independence/no batch creation failed')
 return dict(status='PASS_CPU_SYNTHETIC_ONLY',protocol_sha256=sha(HERE/'PROTOCOL.json'),frozen_adapter_cpu_source_sha256=sha(original_cpu),frozen_adapter_results=receipt,adapter_class_object_identical=True,current_normal_only_deltas_verified=True,historical_large_numeric_difference_report_only=True,identity_mismatch_rejected=True,sample_sd_ddof1_verified=True,full_paired_csv_json_report_pipeline='PASS',synthetic_fixture=str(fixture),mock_receipts=mocks,real_checkpoint_loaded=False,official_test_inference=False,gpu_called=False,network_intermediate_tensors_saved=False,scatter_diagnostic_executed=False,scope='CPU random-weight model/synthetic predictions only; no formal GPU results')
if __name__=='__main__':print(json.dumps(run(),indent=2))
