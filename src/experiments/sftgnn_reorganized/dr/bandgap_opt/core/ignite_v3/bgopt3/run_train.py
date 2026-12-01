"""First-stage manual entry: DR seed123 only; original OPT300, no old500 recovery."""
import argparse,traceback
from contextlib import redirect_stdout,redirect_stderr
from .runtime import *
def checkpoint_identity(path,arm,seed,formal=True,allow_previous=False):
    from . import rolling as rs
    # Metadata/path/schema rejection happens before loading any checkpoint.
    g=group_id(arm,seed);cp=rs.inside_run(path,expected_group=g)
    chosen,selection=rs.select_recovery(cp.parent.parent,allow_previous=allow_previous)
    require(chosen==cp,'Resume must name the selected verified latest/explicit fallback state')
    state=rs.safe_load(cp);pr=state['protocol'];meta,split=verify_cache()
    require(pr['target']==TARGET and pr['units']=='eV' and pr['arm']==arm and pr['training_seed']==seed and pr['split_seed']==123 and pr['group_id']==g,'Foreign property/model/seed')
    require(pr['task_labels_sha256']==meta['labels_sha256'] and pr['task_data_sha256']==digest(PREP/'TASK_DATA.json'),'Wrong labels')
    require(pr['original_OPT_protocol_sha256']==digest(SPEC) and pr['cache_sha256']==meta['graph_cache_sha256'] and pr['split_sha256']==meta['split_sha256'],'Wrong OPT300 data/protocol')
    require(pr['full_sources']==verify_sources()['full_sources'],'Source mismatch')
    if formal:
        require(pr['scope']=='BANDGAP_OPT_IGNITE_300' and pr['epochs']==300 and pr['learning_rate']==.0008 and pr['total_steps']==208800 and pr['batch_size']==64,'Not original OPT300 schedule')
        require(pr['device']=='cuda:0' and pr['cuda_visible_devices']==GPU1,'Not physical GPU1 run')
    rs.verify_chain(cp,state,allow_newer=allow_previous);rs.validate_projections(cp.parent.parent,state,allow_tail=allow_previous)
    return cp,state
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=('dr','a0'),required=True);p.add_argument('--training-seed',type=int,choices=(123,42,3407),required=True)
    p.add_argument('--output-dir',required=True);p.add_argument('--resume-from');p.add_argument('--recover-previous',action='store_true')
    for k in ('user-authorized-training','user-authorized-gpu','authorize-long-run'):p.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    require(a.user_authorized_training and a.user_authorized_gpu and a.authorize_long_run,'Explicit manual training/GPU authorization required')
    validate_gpu_selection();source=verify_sources();validate_full_cpu_report(PREP/'CPU_ACCEPTANCE.json');meta,split=verify_cache()
    require(meta['config']['epochs']==300 and meta['config']['learning_rate']==.0008 and meta['config']['batch_size']==64,'Wrong original OPT protocol')
    g=group_id(a.arm,a.training_seed);require(Path(a.output_dir).name.startswith(g+'_'),'Wrong run prefix')
    a.prepared_dir=str(PREP);a.prepared_audit=str(PREP/'BANDGAP_DATA_AUDIT.json');a.cpu_report=str(PREP/'CPU_ACCEPTANCE.json')
    a.device='cuda:0';a.epochs=300;a.pause_after_epoch=None
    with exclusive_lock():
        require_space(g)
        if a.resume_from:checkpoint_identity(a.resume_from,a.arm,a.training_seed,allow_previous=a.recover_previous)
        else:require(not a.recover_previous,'Fallback requires explicit resume checkpoint')
        mapping=probe_gpu1()
        out=new_output(a.output_dir);install_io_guard(out);os.chdir(out);track_generated_cache()
        write_json(out/'source_record.json',source);write_json(out/'GPU_MAPPING.json',dict(mapping=mapping,lock=str(LOCK),physical_uuid=GPU1))
        with (out/'run.log').open('x',buffering=1) as log:
            with redirect_stdout(log),redirect_stderr(log):
                try:
                    T=bootstrap(cpu_only=False);require(T.cuda.is_available() and T.cuda.device_count()==1,'Only physical GPU1 visible')
                    from .model import Pilot
                    write_json(out/'IMPORT_PATHS_AT_START.json',import_paths())
                    from .training import train
                    train(a,out);write_json(out/'IMPORT_PATHS.json',import_paths())
                except BaseException:
                    write_json(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    print('COMPLETE '+g+' '+str(out))
if __name__=='__main__':main()
