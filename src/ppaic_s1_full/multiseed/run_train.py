"""Explicit launch of exactly one paired group; no GPU work before all CPU guards."""
import argparse,subprocess,traceback
from contextlib import redirect_stdout,redirect_stderr
from .runtime import *

def checkpoint_identity(path,arm,seed,formal=True):
    from . import rolling as rs
    g=group_id(arm,seed);cp=rs.inside_run(path,expected_group=g);s=rs.safe_load(cp);p=s['protocol']
    require(p['arm']==arm and p['training_seed']==seed and p['seed']==seed and p['group_id']==g,'Wrong checkpoint arm/seed/group')
    require(p['split_seed']==123 and p['cache_sha256']==frozen_protocol()['cache_sha256'] and p['split_sha256']==frozen_protocol()['split_sha256'],'Foreign checkpoint data')
    if formal:
        require(p['scope']=='MULTISEED_ORIGINAL_500' and p['epochs']==500 and p['total_steps']==348000
                and p['device']=='cuda:0' and p['cuda_visible_devices']==GPU1,'Not a formal GPU1 checkpoint')
    require(p['full_sources']==verify_sources()['full_sources'],'Checkpoint source differs')
    rs.verify_chain(cp,s);rs.validate_projections(cp.parent.parent,s)
    return cp,s

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=('dr','mask'),required=True)
    p.add_argument('--training-seed',type=int,choices=(42,3407),required=True)
    for n in ('cpu-report','output-dir'):p.add_argument('--'+n,required=True)
    p.add_argument('--resume-from')
    for n in ('user-authorized-training','user-authorized-gpu','authorize-long-run'):p.add_argument('--'+n,action='store_true')
    a=p.parse_args();a.prepared_dir=str(CACHE);a.prepared_audit=str(CACHE/'audit/full_cache_audit.json')
    a.device='cuda:0';a.epochs=500;a.pause_after_epoch=None
    require(a.user_authorized_training and a.user_authorized_gpu and a.authorize_long_run,'Explicit human training/GPU/long-run authorization required')
    validate_gpu_selection();record=verify_sources();validate_full_cpu_report(a.cpu_report);verify_cache()
    g=group_id(a.arm,a.training_seed);require_space(g)
    require(Path(a.output_dir).name.startswith('multiseed_'+g+'_'),'Wrong group output prefix')
    if a.resume_from:checkpoint_identity(a.resume_from,a.arm,a.training_seed)
    mapping=subprocess.run(['nvidia-smi','-i',GPU1,'--query-gpu=index,uuid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    require(mapping.split(',')[0].strip()=='1' and GPU1 in mapping,'Physical GPU1 mapping changed')
    busy=subprocess.run(['nvidia-smi','-i',GPU1,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    require(not busy,'GPU1 already has a compute process; run groups serially')
    out=new_output(a.output_dir);install_io_guard(out);write_json(out/'source_record.json',record)
    with (out/'run.log').open('x',buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):
            try:
                T=bootstrap(cpu_only=False);require(T.cuda.is_available() and T.cuda.device_count()==1,'Exactly one visible physical GPU1 required')
                from .training import train
                train(a,out)
            except BaseException:write_json(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    print('COMPLETE '+g+' '+str(out))

if __name__=='__main__':main()
