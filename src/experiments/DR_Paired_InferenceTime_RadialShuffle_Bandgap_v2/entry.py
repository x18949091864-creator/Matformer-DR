"""Same-seed/process paired NORMAL +5 Shuffle; manual GPU launch only."""
import argparse,datetime,json,os,pathlib,shutil,subprocess,sys,traceback
from zoneinfo import ZoneInfo
from common import *

def command(seed,batch,lock_fd=None,mock=False):
 result=[sys.executable,'-B',str(HERE/'entry.py'),'--mock-seed' if mock else '--worker',str(seed),'--batch',str(batch)]
 if not mock:result+=['--lock-fd',str(lock_fd),'--parent-pid',str(os.getpid())]
 return result
def check_tmp():
 import tempfile,multiprocessing
 need(all(os.environ.get(k)=='/tmp' for k in ('TMPDIR','TEMP','TMP')) and tempfile.gettempdir()=='/tmp','Set short TMPDIR/TEMP/TMP before Python starts')
 cached=multiprocessing.current_process()._config.get('tempdir');need(cached is None or pathlib.Path(cached).parent==pathlib.Path('/tmp'),'Stale multiprocessing temp directory')
def gpu_check():
 need(os.environ.get('CUDA_VISIBLE_DEVICES')=='1' and os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','GPU1 visibility mapping required')
 line=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-gpu=index,uuid,name,driver_version,pci.bus_id','--format=csv,noheader'],text=True).strip()
 need([x.strip() for x in line.split(',')][:2]==['1',UUID],'GPU1 UUID/index mismatch')
 busy=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();need(not busy,'GPU1 occupied: stop immediately without retry')
 return line
def state_hash(model):
 h=hashlib.sha256()
 for name,t in model.state_dict().items():
  t=t.detach().cpu().contiguous();h.update(json.dumps([name,str(t.dtype),list(t.shape)],separators=(',',':')).encode());h.update(t.numpy().tobytes())
 return h.hexdigest()
def flags(T):
 return dict(tf32_matmul=T.backends.cuda.matmul.allow_tf32,tf32_cudnn=T.backends.cudnn.allow_tf32,precision=T.get_float32_matmul_precision(),cudnn_enabled=T.backends.cudnn.enabled,cudnn_deterministic=T.backends.cudnn.deterministic,cudnn_benchmark=T.backends.cudnn.benchmark,deterministic_algorithms=T.are_deterministic_algorithms_enabled(),warn_only=T.is_deterministic_algorithms_warn_only_enabled())
def runtime(T,p,mapping,seed):
 prior=load_module('paired_v2_frozen_environment',pathlib.Path(p['normal_code_dir'])/'entry.py');e=prior.runtime_environment(T,mapping)
 e.update(seed=seed,pid=os.getpid(),normal_and_shuffle_same_process=True,checkpoint_sha256=p['bindings'][str(seed)]['checkpoint_sha256'],data_sha256={q:sha(q) for q in p['data_files']},protocol_sha256=sha(HERE/'PROTOCOL.json'))
 return e
def check_environment(e,p):
 expected=p['expected_environment']
 for key in ('gpu_query','pytorch','cuda_build','cudnn_version','versions','tf32','cudnn','deterministic_algorithms','environment','cpu_threads'):need(e[key]==expected[key],'Unapproved environment change from frozen P2/NORMAL: '+key)
def verify_complete(out):
 c=read(pathlib.Path(out)/'COMPLETE.json');need(c['status']=='COMPLETE_PAIRED_NORMAL_AND_FIVE_SHUFFLES','Seed incomplete')
 for name,h in c['outputs'].items():need(pathlib.Path(name).name==name and sha(pathlib.Path(out)/name)==h,'Completed output changed: '+name)

def worker(a):
 need(os.environ.get('PAIRED_BANDGAP_V2_AUTHORIZED')=='1' and os.getppid()==a.parent_pid,'Confirmed parent controller required')
 check_tmp();p=verify();code_paths(p);out=safe(plan(p,a.batch,a.worker)['output']);out.mkdir(exist_ok=False)
 try:
  import fcntl
  need(os.fstat(a.lock_fd).st_ino==os.stat(p['shared_lock']).st_ino,'Missing inherited GPU1 shared lock');fcntl.flock(a.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  mapping=gpu_check();b=p['bindings'][str(a.worker)]
  io=load_module('paired_v2_frozen_bandgap_io',pathlib.Path(p['p2_dir'])/'bandgap_io.py')
  for key,value in io.runtime_paths(out).items():
   if key in ('TMPDIR','TEMP','TMP'):os.environ[key]='/tmp'
   else:safe(value).mkdir(parents=True,exist_ok=True);os.environ[key]=value
  os.chdir(out);check_tmp()
  from ppaic_s1_pilot.runtime import bootstrap,cpu_seed
  T=bootstrap(cpu_only=False);need(T.cuda.is_available() and T.cuda.device_count()==1,'Only mapped cuda:0 permitted')
  env=runtime(T,p,mapping,a.worker);write(out/'RUNTIME_ENVIRONMENT_BEGIN.json',env);check_environment(env,p)
  state=T.load(b['checkpoint'],map_location='cpu');pr=state['protocol']
  need(state['completed_epoch']==300 and state['global_step']==208800 and pr['arm']=='dr' and pr['training_seed']==a.worker and pr['split_seed']==123 and pr['formal_Test_checkpoint']=='FINAL_EPOCH300_ONLY','Wrong original Seed DR Epoch300 state')
  need(pr['normalization']==b['normalization'] and pr['original_baseline_config']['model']==b['model_config'],'Checkpoint model/normalization mismatch')
  from adapter import Adapter
  cpu_seed(a.worker);model=Adapter(b['model_config'],a.worker);model.load_state_dict(state['model'],strict=True);model.mode(0);model.to('cuda:0');del state
  before=state_hash(model);initial_flags=flags(T);historical=read(b['prediction']);records=io.test_stream(b['normalization'],T)
  need(len(records)==5572,'Frozen full Test count differs')
  from bgopt3 import flow
  original_loader=flow.loader;observations=[]
  def observed_loader(items,partition):
   result=original_loader(items,partition);info=dict(partition=partition,batch_size=result.batch_size,num_workers=result.num_workers,sampler=type(result.sampler).__name__,drop_last=result.drop_last)
   need(info==dict(partition='test',batch_size=1,num_workers=10,sampler='SequentialSampler',drop_last=False),'Actual loader protocol changed');observations.append(info);return result
  flow.loader=observed_loader
  from analysis import recalc,paired,compare_history,load_rows,audit_count
  per_rep=[];identities=[];paired_files=[];normal=None;normal_metric=None
  try:
   for rep in (0,*REPS):
    model.mode(rep);model.audit_rows=[]
    need(not model.training and model.shuffle_enabled==(rep!=0),'Unexpected NORMAL/Shuffle eval mode')
    rows,official=io.evaluate(model,records,b['normalization'],T,'cuda:0');metric=recalc(rows,b['normalization']['std'])
    need(len(rows)==5572 and identity(rows)==identity(historical),'Test identity/label/order mismatch')
    for key in ('mae','rmse'):need(abs(metric[key]-official[key])<=1e-12,'Independent metric recalculation differs')
    need(state_hash(model)==before and flags(T)==initial_flags,'Weights/buffers or execution flags changed')
    name='normal_predictions.csv' if rep==0 else f'shuffle_rep{rep:02d}_predictions.csv'
    save_predictions(out/name,rows,a.worker,rep);saved=load_rows(out/name);audit_count(saved,rep,a.worker)
    for key in ('mae','rmse','raw64_mae','raw64_rmse'):need(abs(recalc(saved,b['normalization']['std'])[key]-metric[key])<=1e-12,'CSV roundtrip metric mismatch')
    identities.append(dict(replicate=rep,count=5572,ordered_identity_sha256=hashlib.sha256(json.dumps(identity(rows),separators=(',',':')).encode()).hexdigest(),prediction_sha256=sha(out/name)))
    if rep==0:
     normal=rows;normal_metric=metric;history=compare_history(rows,historical,metric,b)
     write(out/'normal_metrics.json',dict(metric,historical_reproduction_status='INCONCLUSIVE',historical_reference=history,baseline_kind='CURRENT_RUN_SAME_SEED_SAME_PROCESS_NORMAL'))
    else:
     stat,differences=paired(normal,rows,b['normalization']['std']);audits=list(model.audit_rows)
     need(len(audits)==5572 and [r['raw_pos'] for r in audits]==[r['raw_pos'] for r in rows] and all(r['replicate']==rep for r in audits),'Shuffle permutation audit incomplete or misaligned')
     need(all(r['actual_changed_radial_vectors']==2*r['actual_mismatched_pairs'] and 0<=r['actual_mismatched_pairs']<=r['moved_index_pairs']<=r['eligible_pairs'] for r in audits),'Invalid radial mismatch audit')
     write(out/f'shuffle_rep{rep:02d}_audit.json',audits)
     csvwrite(out/f'shuffle_rep{rep:02d}_paired_differences.csv',[dict(seed=a.worker,replicate=rep,**r) for r in differences]);paired_files.append(f'shuffle_rep{rep:02d}_paired_differences.csv')
     per_rep.append(dict(seed=a.worker,replicate=rep,**stat,eligible_pairs=sum(r['eligible_pairs'] for r in audits),moved_index_pairs=sum(r['moved_index_pairs'] for r in audits),actual_mismatched_pairs=sum(r['actual_mismatched_pairs'] for r in audits),actual_changed_radial_vectors=sum(r['actual_changed_radial_vectors'] for r in audits),audit_sha256=sha(out/f'shuffle_rep{rep:02d}_audit.json')))
    print('COMPLETE paired seed'+str(a.worker)+' '+('NORMAL' if rep==0 else 'Shuffle'+str(rep)),flush=True)
  finally:flow.loader=original_loader
  write(out/'shuffle_metrics.json',per_rep);write(out/'TEST_IDENTITY_AUDIT.json',dict(passes=identities,all_ids_labels_and_order_equal=True,normal_and_shuffle_same_model_process=True))
  env.update(model_state_before_after_sha256=before,weights_and_buffers_unchanged=True,actual_data_loader=observations,normal_and_shuffle_same_record_list=True,network_intermediate_tensors_saved=False)
  write(out/'RUNTIME_ENVIRONMENT.json',env)
  write(out/'COMPLETE.json',dict(status='COMPLETE_PAIRED_NORMAL_AND_FIVE_SHUFFLES',seed=a.worker,historical_reproduction_status='INCONCLUSIVE',checkpoint=b['checkpoint'],checkpoint_sha256=b['checkpoint_sha256'],outputs={q.name:sha(q) for q in out.iterdir() if q.is_file()}))
 except Exception as error:
  write(out/'STOP_REPORT.json',dict(status='STOP_NO_RETRY',seed=a.worker,error=repr(error),traceback=traceback.format_exc(),historical_reproduction_status='INCONCLUSIVE'));raise

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true');ap.add_argument('--worker',type=int,choices=SEEDS);ap.add_argument('--mock-seed',type=int,choices=SEEDS);ap.add_argument('--batch');ap.add_argument('--lock-fd',type=int);ap.add_argument('--parent-pid',type=int);a=ap.parse_args()
 need(sum(bool(v) for v in (a.run,a.worker,a.mock_seed))<=1,'Exclusive entry modes required')
 if a.worker:return worker(a)
 p=verify();code_paths(p)
 if a.mock_seed:
  need(not pathlib.Path(a.batch).exists(),'Mock path exists');print(json.dumps(dict(mode='CONFIG_MOCK',pid=os.getpid(),protocol_sha256=sha(HERE/'PROTOCOL.json'),plan=plan(p,a.batch,a.mock_seed),torch_imported='torch' in sys.modules)));return
 check_tmp();batch=safe(OUT/('batch_'+datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')))
 print(json.dumps(dict(protocol='v2 SAME-RUN PAIRED NORMAL, historical status INCONCLUSIVE',batch=str(batch),seed_plans=[plan(p,batch,s) for s in SEEDS],storage_estimate=p['storage_estimate'],required_free_bytes=bytes_needed(p),available_free_bytes=shutil.disk_usage(OUT).free,gpu_uuid=UUID),indent=2),flush=True)
 if not a.run:print('DRY RUN: no batch creation, Torch import, checkpoint load, GPU query or inference');return
 need(sys.stdin.isatty(),'Interactive manual launch required');need(input('Type '+PHRASE+': ')==PHRASE,'Confirmation cancelled')
 import fcntl
 with open(p['shared_lock'],'r') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);gpu_check();need(shutil.disk_usage(OUT).free>=bytes_needed(p),'Insufficient space for measured v2 output estimate plus margin')
  batch.mkdir(exist_ok=False);shutil.copyfile(p['preflight_report'],batch/'IMPLEMENTATION_REPORT.md');write(batch/'PROTOCOL.json',p)
  try:
   with (batch/'batch.console.log').open('x',buffering=1) as total:
    for completed,seed in enumerate(SEEDS):
     gpu_check();need(shutil.disk_usage(OUT).free>=bytes_needed(p,3-completed),'Remaining output estimate exceeds free space')
     with (batch/f'seed_{seed}.console.log').open('x',buffering=1) as log:
      env=dict(os.environ,PAIRED_BANDGAP_V2_AUTHORIZED='1');child=subprocess.Popen(command(seed,batch,lock.fileno()),env=env,pass_fds=(lock.fileno(),),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
      for line in child.stdout:print(line,end='',flush=True);total.write(line);log.write(line)
      need(child.wait()==0,'Seed'+str(seed)+' failed; stop without next seed/retry')
     verify_complete(batch/f'seed_{seed}');gpu_check()
   from analysis import summarize
   summarize(batch,p)
  except Exception as error:
   write(batch/'STOP_REPORT.json',dict(status='STOP_NO_RETRY',error=repr(error),traceback=traceback.format_exc(),historical_reproduction_status='INCONCLUSIVE',partial_seed_reports={str(s):read(batch/f'seed_{s}/STOP_REPORT.json') for s in SEEDS if (batch/f'seed_{s}/STOP_REPORT.json').exists()}));raise
 print('COMPLETE_PAIRED_RADIALSHUFFLE_V2 '+str(batch),flush=True)
if __name__=='__main__':main()
