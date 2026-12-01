"""Explicit EP-only GPU1 launch/resume. No GPU action without authorization."""
import argparse,traceback
from contextlib import redirect_stdout,redirect_stderr
from .runtime import *

def checkpoint_identity(path,seed,formal=True):
    from . import rolling as rs
    g=group_id(ARM,seed);cp=rs.inside_run(path,expected_group=g);s=rs.safe_load(cp);p=s['protocol']
    require(p['arm']==ARM and p['training_seed']==seed and p['seed']==seed and p['group_id']==g,'Foreign EP arm/seed/group')
    require(p['control_id']==CONTROL_ID and p['input_transform']=='h_i_times_h_j_no_direct_z_v1','Foreign model input transform')
    f=frozen_protocol();require(p['cache_sha256']==f['cache_sha256'] and p['split_sha256']==f['split_sha256'] and p['split_seed']==123,'Foreign EP data')
    require(p['full_sources']==verify_sources()['full_sources'],'EP checkpoint source differs')
    if formal:require(p['scope']=='EP_CONTROL_ORIGINAL_500' and p['epochs']==500 and p['total_steps']==348000 and p['device']=='cuda:0' and p['cuda_visible_devices']==GPU1,'Not full GPU1 EP checkpoint')
    rs.verify_chain(cp,s);rs.validate_projections(cp.parent.parent,s)
    return cp,s

def main():
    p=argparse.ArgumentParser(description='EP-Control only; explicit GPU1 authorization required')
    p.add_argument('--training-seed',type=int,choices=(123,42,3407),required=True)
    p.add_argument('--output-dir',required=True);p.add_argument('--resume-from')
    for k in ('user-authorized-training','user-authorized-gpu','authorize-long-run'):p.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    require(a.user_authorized_training and a.user_authorized_gpu and a.authorize_long_run,'Explicit training/GPU/long-run authorization required')
    validate_gpu_selection();record=verify_sources();validate_full_cpu_report(PREP/'EP_CONTROL_CPU_ACCEPTANCE.json');verify_cache()
    g=group_id(ARM,a.training_seed)
    require(Path(a.output_dir).name.startswith(g+'_'),'Wrong seed output prefix')
    a.arm=ARM;a.device='cuda:0';a.epochs=500;a.cpu_report=str(PREP/'EP_CONTROL_CPU_ACCEPTANCE.json')
    a.prepared_dir=str(CACHE);a.prepared_audit=str(CACHE/'audit/full_cache_audit.json');a.pause_after_epoch=None
    with exclusive_lock():
        require_space(g)
        if a.resume_from:checkpoint_identity(a.resume_from,a.training_seed)
        mapping=probe_gpu1()
        out=new_output(a.output_dir);install_io_guard(out);write_json(out/'source_record.json',record)
        write_json(out/'GPU_MAPPING.json',dict(mapping=mapping,lock=str(LOCK),physical_uuid=GPU1))
        with (out/'run.log').open('x') as log:
            with redirect_stdout(log),redirect_stderr(log):
                try:
                    T=bootstrap(cpu_only=False);require(T.cuda.is_available() and T.cuda.device_count()==1,'Exactly physical GPU1 must be visible')
                    from .training import train
                    train(a,out)
                except BaseException:write_json(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    print('COMPLETE EP '+str(out))
if __name__=='__main__':main()
