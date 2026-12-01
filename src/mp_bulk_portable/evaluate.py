"""Portable single-model Final500 Test with explicit authorization."""
import argparse, fcntl, os, sys
from pathlib import Path
from .common import *

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--gpu-index',type=int,required=True);p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--authorize',required=True)
    args=p.parse_args()
    require(args.authorize=='TEST_PORTABLE_FINAL500','Explicit Test approval required')
    key=f'{args.arm}_seed{args.seed}'
    from .gpu import selected_device
    import subprocess
    with (ROOT/'task_locks'/(key+'.lock')).open('rb') as task_lock:
        fcntl.flock(task_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with selected_device(args.gpu_index,args.gpu_uuid) as gpu:
            temp=make_temp()
            env=dict(os.environ,TMPDIR=str(temp),TEMP=str(temp),TMP=str(temp),CUDA_VISIBLE_DEVICES=args.gpu_uuid,PORTABLE_TEST_APPROVAL=args.authorize,PORTABLE_TEST_PARENT=str(os.getpid()))
            return subprocess.call([sys.executable,'-B','-m',__package__+'.test_worker',args.arm,str(args.seed),args.gpu_uuid],env=env)

if __name__=='__main__':sys.exit(main())
