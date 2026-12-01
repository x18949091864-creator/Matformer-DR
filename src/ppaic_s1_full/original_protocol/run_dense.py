"""Dense-only original protocol. Fresh epoch1 unless explicitly resuming this schema."""
import argparse,os,shutil,traceback,subprocess
from pathlib import Path
from contextlib import redirect_stdout,redirect_stderr
from .runtime import *
GPU1=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()

def validate_gpu_selection():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU1,'Only physical GPU1 UUID is permitted')

def main():
    p=argparse.ArgumentParser()
    for n in ('prepared-dir','cpu-report','output-dir'):p.add_argument('--'+n,required=True)
    p.add_argument('--resume-from');p.add_argument('--user-authorized-training',action='store_true')
    p.add_argument('--user-authorized-gpu',action='store_true');p.add_argument('--authorize-long-run',action='store_true')
    a=p.parse_args();a.arm='A2-Dense-Radial-Control';a.device='cuda:0';a.epochs=500;a.pause_after_epoch=None
    require(a.user_authorized_training and a.user_authorized_gpu and a.authorize_long_run,'Explicit human GPU/long-run authorization required')
    validate_gpu_selection();record=verify_sources();validate_full_cpu_report(a.cpu_report)
    mapping=subprocess.run(['nvidia-smi','-i',GPU1,'--query-gpu=index,uuid','--format=csv,noheader'],
                           capture_output=True,text=True,timeout=15,check=True).stdout.strip()
    require(mapping.split(',')[0].strip()=='1' and GPU1 in mapping,'GPU1 mapping changed; stop')
    cache=Path(a.prepared_dir).resolve();v=read_json(cache/'release_protocol.json')
    require(v['status']=='ORIGINAL_PROTOCOL_CACHE_READY' and v['source_record']==record,'Original release/source mismatch')
    require(v['start_epoch']==1 and v['train']==44578 and v['validation']==5572,'Original release protocol mismatch')
    require(digest(a.cpu_report)==v['cpu_report_sha256'],'CPU report changed')
    a.prepared_audit=str(cache/'audit/full_cache_audit.json')
    require(digest(a.prepared_audit)==v['prepared_audit_sha256'],'Original cache audit changed')
    from .data import inspect
    inspect(cache,a.prepared_audit)
    if a.resume_from:
        from . import rolling as rs
        cp=rs.inside_run(a.resume_from) # Reject old/dedup states BEFORE CUDA init.
        state=rs.safe_load(cp)
        require(state['schema']==rs.SCHEMA and state['protocol'].get('data_policy')=='original_matformer_positional_rows_seed123_v1','Foreign checkpoint')
    require(shutil.disk_usage(HOME).free>=3*1024**3,'Need 2 GiB reserve plus 1 GiB training budget')
    require(Path(a.output_dir).name.startswith('full_original_dense_'),'Independent original Dense output required')
    out=new_output(a.output_dir);install_io_guard(out);write_json(out/'source_record.json',record)
    with (out/'run.log').open('x',buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):
            try:
                bootstrap(cpu_only=False)
                from .training import train
                train(a,out)
            except BaseException:write_json(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    print('COMPLETE ORIGINAL DENSE '+str(out))
if __name__=='__main__':main()
