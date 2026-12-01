"""CPU-only21-epoch actual Ignite recovery; temporary files belong only to this test."""
from pathlib import Path
import os,sys,time,json,copy,gzip,hashlib,shutil,gc,ast
from types import SimpleNamespace
from contextlib import redirect_stdout
from .runtime import *

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1' and sys.dont_write_bytecode,'CPU -B only')
    require(not(PREP/'CPU_ACCEPTANCE.json').exists(),'No overwrite of evidence')
    require(shutil.disk_usage(HOME).free>=RESERVE+300*1024**2,'Need reserve plus bounded300MiB temporary CPU space')
    source=verify_sources();meta,split=verify_cache()
    before={str(p):digest(p) for p in CODE.rglob('*') if p.is_file()}
    install_io_guard(PREP);os.chdir(PREP);track_generated_cache();T=bootstrap(cpu_only=True)
    def no_old_binary(event,args):
        if event=='open' and not isinstance(args[0],int):
            p=Path(os.fsdecode(args[0])).resolve()
            require(p!=Path(meta['archive_path']).resolve(),'Raw/Test archive read forbidden')
            if p.suffix in ('.pt','.pth','.ckpt'):require(PREP in p.parents,'Historical checkpoint binary read forbidden')
    sys.addaudithook(no_old_binary)
    # Reuse the exact installed old CPU metric,21epoch index and initialization
    # oracle prefix. Only relative imports resolve to this v3 package.
    old=CODE.parent/'ignite_v2/bgopt2/cpu_acceptance.py'
    tree=ast.parse(old.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    nodes=[n for n in fn.body if n.lineno>=20 and n.lineno<105]
    env=dict(globals(),T=T)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(old),'exec'),env)
    data,meta,norm=env['data'],env['meta'],env['norm']
    train=env['train'];rs=env['rs'];select_final=env['select_final'];init=env['init']
    init_meta={k:{q:v for q,v in row.items() if q not in ('state','rng')} for k,row in init.items()}
    del env['init'];del init;gc.collect()
    import numpy as np
    def fingerprint(v):
        h=hashlib.sha256()
        def walk(x):
            if isinstance(x,T.Tensor):
                z=x.detach().cpu().contiguous();h.update(b'T'+str(z.dtype).encode()+str(list(z.shape)).encode()+z.numpy().tobytes())
            elif isinstance(x,np.ndarray):h.update(b'N'+str(x.dtype).encode()+x.tobytes())
            elif isinstance(x,dict):
                h.update(b'D')
                for k in sorted(x,key=lambda a:(str(type(a)),str(a))):walk(k);walk(x[k])
            elif isinstance(x,(tuple,list)):
                h.update(str(type(x)).encode())
                for z in x:walk(z)
            else:h.update((str(type(x))+repr(x)).encode())
        walk(v);return h.hexdigest()
    root=PREP/'temporary_checkpoint_tests';root.mkdir()
    marker=dict(purpose='new disposable CPU checkpoints only; never formal outputs',pid=os.getpid(),schema=SCHEMA)
    write_json(root/'TEMPORARY_OWNER.json',marker)
    evidence=PREP/'permanent_cpu_evidence';evidence.mkdir()
    sizes=[];peak=0;count_compared=0
    def sample_space():
        nonlocal peak
        used=sum(p.stat().st_blocks*512 for p in root.rglob('*') if p.is_file())
        peak=max(peak,used);require(shutil.disk_usage(HOME).free>=RESERVE,'Protected reserve crossed')
    def dispose(run):
        # CPU fixture cleanup is explicit and limited to THIS task's marked temp tree.
        require(root.resolve()==root and root.parent==PREP and read_json(root/'TEMPORARY_OWNER.json')==marker,'Temporary owner changed')
        require(run.parent==root and not run.is_symlink() and not any(p.is_symlink() for p in run.rglob('*')),'Unsafe temp cleanup')
        dst=evidence/run.name;dst.mkdir()
        binary=[]
        for p in run.rglob('*'):
            if not p.is_file():continue
            rel=p.relative_to(run)
            if p.suffix in ('.pt','.pth','.ckpt'):
                binary.append(dict(path=str(rel),bytes=p.stat().st_size,sha256=digest(p)))
            else:
                q=dst/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes())
        write_json(dst/'TEMPORARY_BINARY_RECEIPT.json',dict(files=binary,disposition='After successful assertions, only this new temporary run was removed; light records retained'))
        shutil.rmtree(run)
    results={};refs={};failures=[]
    for arm in ('a0','dr'):
        refs.clear();observed=[]
        def observe(epoch,path):
            nonlocal count_compared
            state=rs.safe_load(path);rs.validate_state(state)
            fields={k:fingerprint(state[k]) for k in ('protocol','model','optimizer','scheduler','engine','engine_seed','rng','global_step','best','best_model_state','best_model_sha256')}
            record={k:v for k,v in state['current_metrics'].items() if k!='seconds'}
            row=dict(fields=fields,record=record,validation_digest=state['history'][-1]['predictions_sha256'],
                     order_sha256=digest(path.parent/'order.json.gz'),lr_sha256=digest(path.parent/'lr.json.gz'))
            if epoch in refs:
                require(refs[epoch]==row,'Continuous/resume first difference '+str((arm,epoch,[k for k in row if row[k]!=refs[epoch][k]])))
                count_compared+=len(fields);observed.append(epoch)
            else:refs[epoch]=row
            require(len(list(path.parent.parent.glob('epoch_*/state.pt')))==min(epoch,2) if path.parent.parent.name.endswith('continuous') or path.parent.parent.name.endswith('paused') else len(list(path.parent.parent.glob('epoch_*/state.pt')))<=2,'Rolling count')
            require(not list(path.parent.parent.glob('epoch_*/validation.json.gz')),'Per-epoch predictions were saved')
            sizes.append(dict(arm=arm,epoch=epoch,state_bytes=path.stat().st_size,best_bytes=(path.parent.parent/'best_model.pt').stat().st_size))
            sample_space()
        def execute(tag,pause=None,resume=None):
            run=root/(arm+'_'+tag);run.mkdir();write_json(run/'source_record.json',source)
            args=SimpleNamespace(user_authorized_training=True,user_authorized_gpu=False,device='cpu',arm=arm,training_seed=123,
                  epochs=21,cpu_acceptance=True,acceptance_data=(data,meta,norm),cpu_report=str(PREP/'BANDGAP_DATA_AUDIT.json'),
                  pause_after_epoch=pause,resume_from=str(resume) if resume else None,recover_previous=False,observer=observe)
            with (PREP/(arm+'_'+tag+'.log')).open('x') as log:
                with redirect_stdout(log):train(args,run)
            gc.collect();sample_space();return run
        continuous=execute('continuous')
        require(len(refs)==21 and refs[20]['record']['periodic_train_evaluation'] is not None and refs[19]['record']['periodic_train_evaluation'] is None,'Period20 event missing')
        final_cp,final=select_final(continuous,cpu_fixture=True)
        require(final['global_step']==21 and final['scheduler']['last_epoch']==21 and final['engine']['iteration']==21,'21epoch final count')
        # Keep all hashes/light records but free only our disposable first branch,
        # making the full two-model test fit without reducing the2GiB reserve.
        dispose(continuous)
        paused=execute('paused',pause=19);cp=paused/'epoch_019/state.pt'
        parent={str(p):digest(p) for p in paused.rglob('*') if p.is_file()}
        resumed=execute('resumed',resume=cp)
        require(observed==list(range(1,22)),'CPU resume duplicated/skipped an epoch')
        require(all(digest(p)==h for p,h in parent.items()),'Read-only resume parent changed')
        selected,state=select_final(resumed,cpu_fixture=True)
        require(selected==resumed/'epoch_021/state.pt' and state['completed_epoch']==21 and state['global_step']==21,'Final selector not final')
        # Formal evaluation must reject the entire CPU21 identity even with final weights.
        try:select_final(resumed)
        except RuntimeError:pass
        else:raise RuntimeError('CPU21 accepted as formal Epoch300')
        s19=rs.safe_load(cp)
        for key,value in [('arm','foreign'),('training_seed',42),('epochs',500),('batch_size',32),('learning_rate',.001),('workers',0),('task_labels_sha256','foreign'),('checkpoint_storage','v2'),('formal_Test_checkpoint','BEST_VALIDATION')]:
            wanted=copy.deepcopy(s19['protocol']);wanted[key]=value
            try:rs.check_protocol(s19,wanted)
            except RuntimeError:pass
            else:raise RuntimeError('Foreign protocol accepted '+key)
        results[arm]=dict(status='PASS',continuous_epochs=21,pause_after=19,resume_epochs=[20,21],periodic_train_evaluation=[20],
             total_optimizer_steps=42,global_step=21,scheduler_step=21,full_plan_from_start=True,fields_compared=list(refs[21]['fields']),
             max_abs_difference=0.,trace=copy.deepcopy(refs),initialization=init_meta[arm],new_temp_checkpoints_removed_after_assertions=True)
        dispose(paused);dispose(resumed);del final,state,s19;gc.collect()
        print('PASS '+arm+' actual Ignite21 versus19+2,period20,states/RNG/validation exact',flush=True)
    require([results['a0']['trace'][e]['record']['shuffle_order_sha256'] for e in range(1,22)]==[results['dr']['trace'][e]['record']['shuffle_order_sha256'] for e in range(1,22)],'DR/A0 paired order differs')
    # Small primitive state fixtures exercise crashes/corruption, without rerunning a model.
    unit=root/'unit_faults';unit.mkdir();rs.create_run(unit,group_id('dr',123));history=[];parent=None;best_models={}
    def unit_state(epoch,score):
        nonlocal history
        order=[epoch];lr=[[.0008]];preds=[dict(raw_pos=epoch,prediction=float(epoch),target=0.)]
        rec=dict(epoch=epoch,validation={'mae_eV':score},shuffle_order_sha256=hashlib.sha256(rs.json_bytes(order)).hexdigest(),lr_schedule_sha256=hashlib.sha256(rs.json_bytes(lr)).hexdigest())
        history=history+[dict(record=rec,commit_dir=str(unit/('epoch_%03d'%epoch)),predictions_sha256=hashlib.sha256(rs.json_bytes(preds)).hexdigest())]
        best=rs.best_from_history(history);best_models[epoch]={'w':T.tensor([float(epoch)])};bm=best_models[best['epoch']]
        proto=dict(seed=123,training_seed=123,split_seed=123,group_id=group_id('dr',123),arm='dr',steps_per_epoch=1,total_steps=4,epochs=4,engine_seed=10,
                   model_state_spec={'w':[[1],'torch.float32']},checkpoint_storage='rolling_best_snapshot_no_val_predictions_v3',formal_Test_checkpoint='FINAL_EPOCH300_ONLY',scope='CPU_STORAGE_FAULT_FIXTURE')
        st=dict(schema=rs.SCHEMA,model=best_models[epoch],optimizer={'state':{}},scheduler={'last_epoch':epoch,'total_steps':4},protocol=proto,
                completed_epoch=epoch,global_step=epoch,history=copy.deepcopy(history),best=best,current_metrics=rec,best_model_state=bm,best_model_sha256=rs.model_digest(bm),
                rng=rs.capture_rng(T.Generator().manual_seed(123),T.device('cpu')),engine={'iteration':epoch,'epoch_length':1,'max_epochs':4},engine_seed=10)
        return st,preds,order,lr
    for epoch,score in [(1,.1),(2,.3),(3,.4)]:
        st,pred,order,lr=unit_state(epoch,score)
        try:parent=rs.commit_epoch(unit,st,pred,order,parent,lr=lr,gc_fault=epoch==3)
        except RuntimeError as exc:
            require(epoch==3 and 'Injected GC' in str(exc),'Unexpected GC fixture error')
            require((unit/'epoch_001/state.pt').exists(),'Deleted old state before GC verification')
            rs.collect(unit,st);parent=dict(directory=str(unit/'epoch_003'),sha256=digest(unit/'epoch_003/commit.json'))
    require(not(unit/'epoch_001/state.pt').exists() and (unit/'best_model.pt').exists(),'Old-best retention failed')
    st4,pred4,order4,lr4=unit_state(4,.01)
    for kind in ('write_failure','Ctrl_C'):
        def fault(epoch,f):
            f.write(b'partial')
            if kind=='Ctrl_C':raise KeyboardInterrupt('Injected Ctrl+C')
            raise OSError('Injected interrupted write')
        try:rs.commit_epoch(unit,st4,pred4,order4,parent,fault=fault,lr=lr4)
        except (OSError,KeyboardInterrupt):pass
        else:raise RuntimeError('Fault not exercised')
        require(not(unit/'epoch_004').exists() and rs.select_recovery(unit)[0]==unit/'epoch_003/state.pt','Unfinished epoch committed')
    pending=unit/'.epoch_004.pending.simulated_kill';pending.mkdir();(pending/'partial').write_bytes(b'x')
    cp3,selection=rs.select_recovery(unit);require(selection['pending_ignored_not_deleted'] and pending.exists(),'Pending crash handling')
    original=rs.atomic_projection
    def pointer_fault(path,data):
        if Path(path).name=='latest.json':raise OSError('Injected latest pointer failure')
        return original(path,data)
    rs.atomic_projection=pointer_fault
    try:
        try:rs.commit_epoch(unit,st4,pred4,order4,parent,lr=lr4)
        except OSError:pass
        else:raise RuntimeError('Pointer fault missing')
    finally:rs.atomic_projection=original
    cp4,chosen=rs.select_recovery(unit);require(cp4==unit/'epoch_004/state.pt' and (unit/'epoch_002/state.pt').exists(),'GC ran before latest projection')
    projection=rs.validate_projections(unit,st4);require(projection['issues'],'Stale latest not reported')
    rs.project(unit,st4,cp4);rs.collect(unit,st4)
    original_bytes=cp4.read_bytes();cp4.write_bytes(b'damaged CPU fixture only')
    try:rs.select_recovery(unit)
    except RuntimeError:pass
    else:raise RuntimeError('Corrupt latest silently accepted')
    previous,why=rs.select_recovery(unit,allow_previous=True);require(previous==cp3 and why['rejected_newer'],'Explicit previous fallback failed')
    recovered=root/'recovered_best';recovered.mkdir();rs.create_run(recovered,group_id('dr',123));rs.project(recovered,rs.safe_load(cp3),cp3)
    require(rs.safe_load(recovered/'best_model.pt')['epoch']==1,'Previous best not reconstructed from full snapshot')
    cp4.write_bytes(original_bytes);rs.project(unit,st4,cp4)
    write_json(unit/'completed.json',dict(status='COMPLETE_CPU_ACCEPTANCE',epochs=4,global_step=4,formal_Test_checkpoint=str(cp4),formal_Test_weights='final_epoch_model'))
    require(select_final(unit,cpu_fixture=True)[0]==cp4,'Final fixture selection failed')
    try:rs.select_recovery(unit)
    except RuntimeError:pass
    else:raise RuntimeError('Completed run resumed')
    # Old source/500/v2 owners rejected before any old binary read.
    from .run_train import checkpoint_identity
    for old in CFG['incompatible_checkpoint_examples']:
        try:checkpoint_identity(old,'dr',123)
        except (RuntimeError,FileNotFoundError):pass
        else:raise RuntimeError('Old checkpoint accepted')
    with exclusive_lock(PREP/'lock_fixture'):
        try:
            with exclusive_lock(PREP/'lock_fixture'):pass
        except RuntimeError:pass
        else:raise RuntimeError('Lock not exclusive')
    validate_gpu_selection({'CUDA_VISIBLE_DEVICES':GPU1,'CUDA_DEVICE_ORDER':'PCI_BUS_ID'})
    try:require_space(free_bytes=RESERVE)
    except RuntimeError:pass
    else:raise RuntimeError('Space protection removed')
    dispose(unit);dispose(recovered);sample_space()
    imports=import_paths();require(source==verify_sources(),'Source changed')
    require(before=={str(p):digest(p) for p in CODE.rglob('*') if p.is_file()},'Media code changed during CPU')
    keys=('sources_data','original_metric_flow','paired_models','continuous21_resume','period20','state_fields','rolling2_best_final','fault_recovery','foreign_identity','output_and_lock')
    report=dict(status='PASS_OPT300_IGNITE_STORAGE_V3_CPU',cpu_only=True,checks={k:True for k in keys},source_record=source,software_versions=software_versions(),
        continuity=results,initialization=init_meta,metric_tests=env['metrics_test'],schedule_total_steps=208800,CPU_state_hash_groups_compared=count_compared,
        max_abs_difference=0.,checkpoint_sizes=sizes,peak_new_temporary_allocated_bytes=peak,minimum_reserve_bytes=RESERVE,
        fault_checks=['partial write','Ctrl+C','SIGKILL-style pending directory','latest projection failure','GC pre-delete interruption','corrupt latest explicit previous fallback','previous Best reconstructed','completed resume refused'],
        formal_Test_binding='Epoch300 full state reused; CPU21/Best identities rejected; no formal Test executed',
        project_import_paths=imports,temporary_cleanup_scope=str(root),temporary_cleanup='Only newly created disposable model checkpoints removed after assertions; light traces and SHA receipts retained',
        GPU_probes=0,GPU_initializations=0,real_Test_inference=0,new_graph_constructions=0,
        limitations=['CPU64/68 fixture21epochs uses full unchanged DR/A0 networks, not full44578/5572 training','Scalar index oracle uses128rows/2steps; model replay64rows/1step','Fault scenarios use separate small primitive state fixtures, not formal model checkpoints','CPU equality does not prove GPU bitwise equivalence','Formal space readiness reported separately'])
    write_json(PREP/'CPU_ACCEPTANCE.json',report);print('PASS STORAGE_V3 all CPU checks; no GPU or formal Test',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        write_json(PREP/('CPU_FAILURE_'+str(time.time_ns())+'.json'),dict(traceback=traceback.format_exc()));raise
