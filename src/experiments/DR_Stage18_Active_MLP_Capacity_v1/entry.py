"""One manual Stage18 seed only. --check never imports torch or queries GPU."""
import argparse,os,sys,json,datetime,fcntl,subprocess,traceback
from pathlib import Path
from .common import *
def gpu_guard():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU1 and os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','GPU UUID visibility mismatch')
    text=subprocess.check_output(['nvidia-smi','-i',GPU1,'--query-gpu=index,uuid','--format=csv,noheader'],text=True,timeout=15).strip()
    require([x.strip() for x in text.split(',')]==['1',GPU1],'Not physical GPU1')
    busy=subprocess.check_output(['nvidia-smi','-i',GPU1,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    require(not busy,'GPU1 occupied; no retry')
def dry(seed,report):
    verify_sources();inspect_cache();validate_full_cpu_report(report)
    c=read_json(HERE/'configs'/('seed_'+str(seed)+'.json'))
    require(c['parameters']==3026942 and c['widths']==[230,230,230,230,229],'Wrong model')
    print(json.dumps(dict(status='CPU_DRY_RUN_PASS',seed=seed,config=c,output_root=str(HOME/'runs'),new_attempt='ActiveMLP_seed'+str(seed)+'_<uniqueUTC>',checkpoint='epoch_500/state.pt',test='separate --test only after verified Final500',shared_lock=str(LOCK),shared_lock_exists=LOCK.is_file(),space=require_space(),GPU_queried=False,formal_run_directory_created=False),indent=2))
def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true');mode.add_argument('--train',action='store_true');mode.add_argument('--test',action='store_true')
    p.add_argument('--seed',type=int,choices=(123,42,3407),required=True);p.add_argument('--cpu-report',required=True)
    p.add_argument('--resume-from');p.add_argument('--run-dir');p.add_argument('--approve-stage18',action='store_true');p.add_argument('--acknowledge-runtime-workers-0',action='store_true')
    a=p.parse_args();dry(a.seed,a.cpu_report)
    if a.check:return
    require(a.approve_stage18 and a.acknowledge_runtime_workers_0,'Researcher approval and actual workers0 acknowledgement required')
    require(LOCK.is_file(),'Shared historical GPU lock missing; do not create alternative')
    with LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);gpu_guard()
        if a.test:
            from .evaluate_final import run_test
            require(a.run_dir and not a.resume_from,'Explicit completed run-dir required')
            return run_test(a)
        require(not a.run_dir,'Training creates a fresh attempt')
        runs=HOME/'runs';runs.mkdir(exist_ok=True)
        for q in runs.glob('ActiveMLP_seed'+str(a.seed)+'_*'):
            if (q/'completed.json').exists():raise RuntimeError('Seed already complete; audit before repeating')
        out=runs/('ActiveMLP_seed'+str(a.seed)+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir()
        write_json(out/'RUN_OWNER.json',dict(pid=os.getpid(),seed=a.seed,model='Standard_Matformer_Active_MLP',shared_lock=str(LOCK)))
        install_output_guard(out)
        with (out/'train.log').open('x',buffering=1) as log:
            from contextlib import redirect_stdout,redirect_stderr
            with redirect_stdout(log),redirect_stderr(log):
                try:
                    T=setup(out,cpu=False);require(T.cuda.is_available() and T.cuda.device_count()==1,'One visible GPU required')
                    b=binding();a.arm='active_mlp';a.training_seed=a.seed;a.user_authorized_training=True;a.user_authorized_gpu=True
                    a.device='cuda:0';a.epochs=500;a.pause_after_epoch=None;a.prepared_dir=b['cache'];a.prepared_audit=str(Path(b['cache'])/'audit/full_cache_audit.json')
                    a.cpu_acceptance=False
                    write_json(out/'source_record.json',verify_sources())
                    from .training import train
                    train(a,out)
                except BaseException:
                    write_json(out/'FAILURE.json',dict(status='FAILED_NO_RETRY',traceback=traceback.format_exc()));raise
        print('ATTEMPT_FINISHED '+str(out))
if __name__=='__main__':main()
