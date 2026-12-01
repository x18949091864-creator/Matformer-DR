"""Explicit GPU1-only formal launch; foreign checkpoints rejected before CUDA."""
import argparse,os,shutil,subprocess,traceback
from pathlib import Path
from contextlib import redirect_stdout,redirect_stderr
from .runtime import *
GPU1=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()

def validate_gpu_selection(env=None):
    env=os.environ if env is None else env
    require(env.get('CUDA_VISIBLE_DEVICES')==GPU1 and env.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','Only physical GPU1 UUID with PCI_BUS_ID is permitted')

def require_space(free_bytes=None):
    free=shutil.disk_usage(HOME).free if free_bytes is None else free_bytes
    require(free>=3*1024**3,'Need 2 GiB reserve plus 1 GiB formal-run budget')

def checkpoint_identity(path):
    from . import rolling as rs
    cp=rs.inside_run(path);state=rs.safe_load(cp);pr=state['protocol']
    require(state['schema']==SCHEMA and pr['arm']==ARM and pr['input_mask']=='residual_direct_z_256_384_zero_v1','Foreign arm/schema/mask')
    require(pr['scope']=='ORIGINAL_POSITIONAL_DIRECT_RADIAL_MASK_500' and pr['epochs']==500
            and pr['total_steps']==348000 and pr['device']=='cuda:0'
            and pr['cuda_visible_devices']==GPU1,'Not the formal GPU1 ablation protocol')
    return cp,state

def main():
    p=argparse.ArgumentParser()
    for n in ('prepared-dir','cpu-report','output-dir'):p.add_argument('--'+n,required=True)
    p.add_argument('--resume-from')
    for n in ('user-authorized-training','user-authorized-gpu','authorize-long-run'):p.add_argument('--'+n,action='store_true')
    a=p.parse_args();a.arm=ARM;a.device='cuda:0';a.epochs=500;a.pause_after_epoch=None
    require(a.user_authorized_training and a.user_authorized_gpu and a.authorize_long_run,'Explicit training/GPU/long-run authorization required')
    validate_gpu_selection();record=verify_sources();validate_full_cpu_report(a.cpu_report);require_space()
    # Cache release stays bound to ORIGINAL sources, not rewritten as ablation evidence.
    from ppaic_s1_full.original_protocol.runtime import verify_sources as verify_original,validate_full_cpu_report as validate_original_cpu
    from ppaic_s1_full.original_protocol.data import inspect
    cache=Path(a.prepared_dir).resolve();release=read_json(cache/'release_protocol.json')
    require(cache==HOME/'prepared_original_dense_seed123_v1','Only the original full cache is allowed')
    require(release['status']=='ORIGINAL_PROTOCOL_CACHE_READY' and release['source_record']==verify_original(),'Original release provenance differs')
    validate_original_cpu(release['cpu_report'])
    require(digest(release['cpu_report'])==release['cpu_report_sha256'],'Original builder CPU receipt changed')
    require(release['start_epoch']==1 and release['train']==44578 and release['validation']==5572,'Original counts changed')
    a.prepared_audit=str(cache/'audit/full_cache_audit.json')
    require(digest(a.prepared_audit)==release['prepared_audit_sha256'],'Cache audit changed')
    meta,split=inspect(cache,a.prepared_audit)
    if a.resume_from:
        cp,state=checkpoint_identity(a.resume_from)
        require(state['protocol']['full_sources']==record['full_sources'] and state['protocol']['cache_sha256']==meta['graph_cache_sha256']
                and state['protocol']['split_sha256']==meta['split_sha256'],'Resume source/data differs')
        from . import rolling as rs
        rs.verify_chain(cp,state)  # Refuses complete runs, corrupt logs/ancestry.
        rs.validate_projections(cp.parent.parent,state)
    require(Path(a.output_dir).name.startswith('full_original_direct_radial_mask_'),'Independent new ablation output required')
    # Read-only mapping query occurs ONLY when a human executes this launch entry.
    mapping=subprocess.run(['nvidia-smi','-i',GPU1,'--query-gpu=index,uuid','--format=csv,noheader'],capture_output=True,text=True,timeout=15,check=True).stdout.strip()
    require(mapping.split(',')[0].strip()=='1' and GPU1 in mapping,'Physical GPU1 mapping changed')
    out=new_output(a.output_dir);install_io_guard(out);write_json(out/'source_record.json',record)
    with (out/'run.log').open('x',buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):
            try:
                T=bootstrap(cpu_only=False)
                require(T.cuda.is_available() and T.cuda.device_count()==1,'Exactly one visible GPU1 required')
                from .training import train
                train(a,out)
            except BaseException:write_json(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    print('COMPLETE DIRECT-RADIAL MASK '+str(out))

if __name__=='__main__':main()
