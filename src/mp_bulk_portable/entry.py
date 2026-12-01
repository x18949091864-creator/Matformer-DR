"""Manual entry: exactly one arm/seed, no queue or successor. --check never imports torch."""
import argparse,os,sys,subprocess,signal,shutil,fcntl,traceback
from pathlib import Path
from .common import *
def main():
 p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True)
 for flag in ['check','train','resume']:m.add_argument('--'+flag,action='store_true')
 p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--gpu-index',type=int);p.add_argument('--gpu-uuid')
 p.add_argument('--approve');p.add_argument('--run-dir');p.add_argument('--resume-from');a=p.parse_args()
 plan=load_plan();cache=verify_plan(plan)
 acceptance=read(plan['acceptance']);require(sha(plan['acceptance'])==plan['acceptance_SHA256'] and acceptance['status']=='READY_FOR_MANUAL_LAUNCH','Prelaunch evidence absent/stale')
 if a.check:
  for arm in ARMS:
   for seed in SEEDS:configuration(plan,arm,seed,cache)
  print(__import__('json').dumps(dict(status='CPU_PRELAUNCH_CHECK_PASS',counts=COUNTS,seeds=SEEDS,arms=ARMS,normalization=cache['normalization'],all5450_graphs_audited=True,training_started=False,GPU_queried=False,CUDA_initialized=False)));return
 require(a.arm in ARMS and a.seed in SEEDS,'Exactly one explicit model/seed required')
 require(a.gpu_index is not None and bool(a.gpu_uuid),'User must explicitly specify physical index AND UUID')
 approval='TRAIN_MP_BULK_PORTABLE' if a.train else 'RESUME_MP_BULK_PORTABLE'
 require(a.approve==approval,'Separate explicit action approval required')
 require(shutil.disk_usage(ROOT).free>=2*1024**3+400*1024**2,'Insufficient disk for rolling checkpoints and safety reserve')
 lockdir=ROOT/'task_locks';lockdir.mkdir(exist_ok=True)
 with (lockdir/(a.arm+'_seed'+str(a.seed)+'.lock')).open('a+') as task_lock:
  fcntl.flock(task_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  from .gpu import selected_device
  with selected_device(a.gpu_index,a.gpu_uuid) as health:
   if a.train:
    require(not a.run_dir and not a.resume_from,'New training never loads a checkpoint')
    existing=list((ROOT/'runs').glob(a.arm+'_seed'+str(a.seed)+'_*')) if (ROOT/'runs').exists() else []
    require(not existing,'Existing task evidence: use explicit validated resume, never restart automatically')
    run=ROOT/'runs'/(a.arm+'_seed'+str(a.seed)+'_'+now());run.mkdir(parents=True)
    cfg=configuration(plan,a.arm,a.seed,cache)
    write(run/'RUN_IDENTITY.json',dict(kind='FORMAL_MP_BULK_PORTABLE_TRAINING',arm=a.arm,seed=a.seed,config_SHA256=stable(cfg),config=cfg,plan_SHA256=sha(str(ROOT/'LAUNCH_PLAN.json')),explicit_GPU_index=a.gpu_index,explicit_GPU_UUID=a.gpu_uuid))
    write(run/'config.json',cfg)
   else:
    require(a.run_dir,'Explicit existing formal run required');run=within(a.run_dir);require(run.parent==ROOT/'runs','Expected independent formal run');identity=read(run/'RUN_IDENTITY.json')
    require(identity['kind']=='FORMAL_MP_BULK_PORTABLE_TRAINING' and identity['arm']==a.arm and identity['seed']==a.seed,'Wrong run identity')
    require(a.resume_from,'Explicit own-run resume checkpoint required')
    require(not a.resume or not (run/'STOP').exists(),'STOP request remains: explicitly archive it before approved resume')
    require(not (run/'TRAINING_COMPLETE.json').exists(),'Completed run cannot resume')
   short=make_temp()
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu_uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TMPDIR=str(short),TMP=str(short),TEMP=str(short))
   for key in ['MPLCONFIGDIR','XDG_CACHE_HOME','TORCH_HOME','CUDA_CACHE_PATH','PYTORCH_KERNEL_CACHE_PATH','TRITON_CACHE_DIR','NUMBA_CACHE_DIR']:
    q=run/'runtime'/key;q.mkdir(parents=True,exist_ok=True);env[key]=str(q)
   env['BULK_GUARD_PARENT_PID']=str(os.getpid());env['BULK_EXPLICIT_APPROVAL']=a.approve
   module='worker'
   cmd=[plan['python'],'-u','-B','-m',__package__+'.'+module,'--plan',str(ROOT/'LAUNCH_PLAN.json'),'--run-dir',str(run),'--gpu-uuid',a.gpu_uuid]
   cmd+=['--arm',a.arm,'--seed',str(a.seed)]
   if a.resume:cmd+=['--resume-from',str(Path(a.resume_from).resolve())]
   launch=run/'launches'/now();launch.mkdir(parents=True)
   write(launch/'GPU_PRELAUNCH.json',health)
   with (launch/'train.log').open('x') as log:
    child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    write(launch/'PROCESS.json',dict(command=cmd,PID=child.pid,parent_PID=os.getpid(),action=module,one_task_only=True))
    def stop(*_):
     if child.poll() is None:child.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    print(__import__('json').dumps(dict(status='SINGLE_TASK_PROCESS_STARTED',run=str(run),PID=child.pid,log=str(log.name),no_successor=True)),flush=True)
    code=child.wait()
   if code:
    write(launch/'FAILURE.json',dict(status='FAILED_NO_RETRY',exit_code=code));raise SystemExit(code)
   completion=run/'TRAINING_COMPLETE.json'
   write(launch/'PROCESS_EXIT.json',dict(exit_code=0,completed=completion.exists(),no_successor_started=True))
   print('PROCESS_EXIT_NO_NEXT_TASK',flush=True)
if __name__=='__main__':main()
