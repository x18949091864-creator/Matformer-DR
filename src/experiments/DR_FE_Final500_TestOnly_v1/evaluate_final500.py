"""Manual-authorized serial final500 Test. Default is dry-run."""
import argparse,fcntl,subprocess,secrets,statistics,time
from common import *
def gpu_free():
 need(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU,'Fixed GPU UUID required')
 s=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=index,uuid','--format=csv,noheader'],text=True)
 need([x.strip() for x in s.strip().split(',')]==['1',GPU],'GPU1 identity changed')
 busy=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();need(not busy,'GPU1 occupied: '+busy)
def worker(batch,seed):
 need(os.environ.get('DR_FE_FINAL500_MANUAL_TOKEN')==read(batch/'MANUAL_AUTHORIZATION.json')['token'],'Manual authorization missing')
 p=read(batch/'FROZEN_PROTOCOL.json');verify(p);gpu_free()
 d=batch/('seed_'+str(seed));d.mkdir(exist_ok=False);write(d/'ATTEMPT.json',dict(seed=seed,started=now(),checkpoint=p['bindings'][str(seed)]['checkpoint'],checkpoint_sha256=p['bindings'][str(seed)]['checkpoint_sha256']))
 T=setup(batch,'seed_'+str(seed),cpu=False)
 need(T.cuda.is_available() and T.cuda.device_count()==1,'Exactly one visible GPU')
 token=T.ones(1,device='cuda:0');T.cuda.synchronize()
 query=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
 need(str(os.getpid()) in query.split(),'Actual CUDA process is not on GPU1');del token
 b=p['bindings'][str(seed)];state=checkpoint(b,T);m=create_model(seed,b['protocol']['original_baseline_config']['model']);m.load_state_dict(state['model'],strict=True);del state;m.to('cuda:0');m.eval()
 def digest_model():
  h=hashlib.sha256()
  for n,t in m.state_dict().items():h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
  return h.hexdigest()
 before=digest_model();rows,metric=evaluate(seed,T,m,frozen_io().test_stream(p['normalization'],T),p['normalization'],'cuda:0',d/'test_predictions.jsonl')
 need([(r['raw_pos'],r['jid'],r['target']) for r in rows]==[tuple(x) for x in p['expected_identity']],'Frozen Test identity differs')
 need(len({r['raw_pos'] for r in rows})==5572,'Duplicate/missing samples')
 errors=[r['prediction']-r['target'] for r in rows];need(all(math.isfinite(e) for e in errors),'Nonfinite output')
 raw=dict(mae=math.fsum(abs(e) for e in errors)/5572,rmse=math.sqrt(math.fsum(e*e for e in errors)/5572))
 if seed!=123:need(abs(metric['mae']-raw['mae'])<1e-12,'Independent raw MAE differs')
 need(abs(metric['rmse']-raw['rmse'])<1e-12,'Independent RMSE differs')
 if seed==123:
  # Saved raw64 output inverts exactly to the original float32 normalized prediction.
  yp=T.tensor([(r['prediction']-p['normalization']['mean'])/p['normalization']['std'] for r in rows],dtype=T.float32)
  yt=(T.tensor([r['target'] for r in rows],dtype=T.float32)-p['normalization']['mean'])/p['normalization']['std']
  independent=float((yp-yt).abs().double().mean())*p['normalization']['std']
  need(abs(independent-metric['mae'])<1e-7,'Saved-array normalized MAE inconsistent; CPU vs GPU reduction precision noted')
  metric['independent_normalized_saved_array_mae']=independent
 csvout(d/'predictions.csv',[dict(r,absolute_error=abs(r['prediction']-r['target'])) for r in rows])
 after=digest_model();need(before==after,'Model/buffers changed')
 metric.update(raw64_mae_aux=raw['mae'],raw64_rmse_aux=raw['rmse'],seed=seed,checkpoint=b['checkpoint'],checkpoint_sha256=b['checkpoint_sha256'],checkpoint_selection='FINAL500_CURRENT_MODEL',test_identity='EXACT5572_ORDERED_MATCH',no_validation=True,no_training=True)
 write(d/'metrics.json',metric);write(d/'MODEL_STATE_AUDIT.json',dict(status='PASS',before=before,after=after,strict_load=True,unchanged=True))
 import importlib.metadata
 write(d/'RUNTIME_ENVIRONMENT.json',dict(uuid=GPU,mapped_device='cuda:0',pid=os.getpid(),pytorch=T.__version__,cuda=T.version.cuda,torch_scatter=importlib.metadata.version('torch-scatter'),device=str(T.cuda.get_device_properties(0)),cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),tf32_matmul=T.backends.cuda.matmul.allow_tf32,cudnn_deterministic=T.backends.cudnn.deterministic,deterministic=T.are_deterministic_algorithms_enabled()))
 verify(p);write(d/'COMPLETE.json',dict(status='COMPLETE_FINAL500_TEST',seed=seed,metrics=metric,files={str(q):sha(q) for q in d.iterdir() if q.is_file()}))
def summarize(batch):
 p=read(batch/'FROZEN_PROTOCOL.json');verify(p);metrics=[];paired=[];summary=[]
 for seed in SEEDS:
  d=batch/('seed_'+str(seed));done=read(d/'COMPLETE.json')
  for q,h in done['files'].items():need(sha(q)==h,'Output changed')
  metric=done['metrics'];metrics.append(metric);dr=[json.loads(s) for s in (d/'test_predictions.jsonl').read_text().splitlines()]
  sd=pathlib.Path(p['shuffle_batch'])/('seed_'+str(seed))
  with (sd/'test_predictions.csv').open() as f:sh=list(csv.DictReader(f))
  need([(r['raw_pos'],r['jid'],r['target']) for r in dr]==[(int(r['raw_pos']),r['jid'],float(r['target'])) for r in sh],'Shuffle pairing mismatch')
  de=[r['prediction']-r['target'] for r in dr];se=[float(r['prediction'])-float(r['target']) for r in sh]
  mae=lambda e:math.fsum(abs(x) for x in e)/len(e)
  rmse=lambda e:math.sqrt(math.fsum(x*x for x in e)/len(e))
  summary.append(dict(seed=seed,DR_final500_mae_raw64=mae(de),Shuffle_final500_mae_raw64=mae(se),Delta_MAE=mae(se)-mae(de),DR_RMSE=rmse(de),Shuffle_RMSE=rmse(se),Delta_RMSE=rmse(se)-rmse(de),DR_formal_MAE_original_rule=metric['mae'],count=5572,unit='eV/atom',comparison_rule='common saved raw64 space; legacy123 formal float32 MAE kept separate'))
  for a,b,e,f in zip(dr,sh,de,se):paired.append(dict(seed=seed,jid=a['jid'],raw_pos=a['raw_pos'],target=a['target'],DR_prediction=a['prediction'],Shuffle_prediction=float(b['prediction']),delta_abs_error=abs(f)-abs(e),error_space='harmonized raw64 eV/atom'))
 csvout(batch/'FINAL500_TEST_METRICS.csv',metrics);csvout(batch/'DR_VS_SHUFFLE_FINAL500.csv',summary);csvout(batch/'PER_SAMPLE_PAIRED_DIFFERENCES.csv',paired)
 stats={k:dict(mean=statistics.mean(r[k] for r in summary),sample_sd_ddof1=statistics.stdev(r[k] for r in summary)) for k in ['Delta_MAE','Delta_RMSE','DR_final500_mae_raw64','Shuffle_final500_mae_raw64']}
 write(batch/'AGGREGATE_STATISTICS.json',stats)
 (batch/'FINAL_AUDIT.md').write_text('# Final500 audit\n\nAll three genuine final500 current models tested serially;5572 exact paired rows per seed. No training, Validation, optimizer, backward or input intervention was executed. Independent saved-array metrics passed. Original formal123 normalized-float32 MAE is preserved; common raw64 comparison is explicitly additional. Identical selection is not proof of identical RNG or optimization trajectory; Shuffle effective workers0 and permutation remain disclosed. Historical Best results remain separate.\n\n'+json.dumps(summary,indent=2))
 write(batch/'COMPLETE.json',dict(status='COMPLETE_DR_FE_FINAL500_TEST_AND_PAIRED_AUDIT',seeds=list(SEEDS),count_each=5572,summary=summary,completed=now()))
def controller(batch):
 need(os.environ.get('DR_FE_FINAL500_MANUAL_TOKEN')==read(batch/'MANUAL_AUTHORIZATION.json')['token'],'Authorization missing')
 with (batch/'run.lock').open('a+') as own,open(LOCK,'r') as shared:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   subprocess.run(['nvidia-smi','-L'],check=True);subprocess.run(['nvidia-smi'],check=True)
   for seed in SEEDS:
    gpu_free()
    with (batch/'logs'/('seed_'+str(seed)+'.log')).open('x') as log:r=subprocess.run([PY,'-B',__file__,'--worker',str(seed),'--batch',str(batch)],env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    need(r.returncode==0,'Seed failed, no retry: '+str(seed));gpu_free()
   summarize(batch)
  except BaseException as e:write(batch/'STOP_REPORT.json',dict(status='STOPPED_NO_AUTO_RETRY',error=repr(e),timestamp=now()));raise
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dry-run',action='store_true');ap.add_argument('--run',action='store_true');ap.add_argument('--controller',action='store_true');ap.add_argument('--worker',type=int,choices=SEEDS);ap.add_argument('--batch');a=ap.parse_args()
 batch=pathlib.Path(a.batch) if a.batch else None
 if batch is None:
  eligible=[b for b in OUT.glob('batch_*') if (b/'FROZEN_PROTOCOL.json').exists() and (b/'CPU_ACCEPTANCE.json').exists() and not(b/'MANUAL_AUTHORIZATION.json').exists()]
  need(len(eligible)==1,'Specify --batch: no/ambiguous admitted preflight');batch=eligible[0]
 if a.worker:return worker(batch,a.worker)
 if a.controller:return controller(batch)
 from protocol_validator import dry
 dry(batch)
 if not a.run:return
 need(sys.stdin.isatty(),'Manual Ubuntu terminal required; no automatic Codex launch')
 need(input('Type RUN DR FE FINAL500 TEST: ')=='RUN DR FE FINAL500 TEST','Confirmation rejected')
 p=read(batch/'FROZEN_PROTOCOL.json');verify(p)
 need(not any(b['existing_final500_tests'] for b in p['bindings'].values()),'Existing Final500 Test found: audit/reuse first, do not rerun')
 need(not(batch/'MANUAL_AUTHORIZATION.json').exists(),'Already launched; stop rather than retry')
 token=secrets.token_hex(24);write(batch/'MANUAL_AUTHORIZATION.json',dict(token=token,confirmed_at=now(),manual_terminal=True))
 env=dict(os.environ,DR_FE_FINAL500_MANUAL_TOKEN=token)
 with (batch/'logs/batch.log').open('x') as log:proc=subprocess.Popen([PY,'-B',__file__,'--controller','--batch',str(batch)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
 write(batch/'RUNNING_OWNER.json',dict(pid=proc.pid,started=now(),independent_of_ssh=True))
 print('MANUALLY_AUTHORIZED_PIPELINE_PID='+str(proc.pid))
if __name__=='__main__':main()
