"""Minimal original-protocol CPU acceptance; no full preparation, graph building or GPU."""
import argparse,ast,json,zipfile,gzip,os,random,shutil,math
from pathlib import Path
from .runtime import *
def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU visibility required')
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',required=True);a=parser.parse_args()
    record=verify_sources();out=new_output(a.output_dir);install_io_guard(out)
    torch=bootstrap(cpu_only=True)
    import numpy as np
    from .data import selection,ARCHIVE,ARCHIVE_SHA,inspect
    require(digest(ARCHIVE)==ARCHIVE_SHA,'Raw archive identity differs')
    with zipfile.ZipFile(ARCHIVE) as z:
        names=[n for n in z.namelist() if n.endswith('.json')]
        with z.open(names[0]) as f:rows=json.load(f)
    reference=read_json(BASE/'ids_train_val_test.json');cfg=read_json(BASE/'config.json')
    require(cfg['train_ratio']==.8 and cfg['val_ratio']==.1 and cfg['test_ratio']==.1 and cfg['random_seed']==123
            and all(cfg[k] is None for k in ('n_train','n_val','n_test')) and not cfg['keep_data_order'],'Historical split configuration changed')
    original=ast.parse((ROOT/'matformer/data.py').read_text())
    fn=next(x for x in original.body if isinstance(x,ast.FunctionDef) and x.name=='get_id_train_val_test')
    ns={'np':np,'random':random};exec(compile(ast.Module(body=[fn],type_ignores=[]),'actual_data_get_id','exec'),ns)
    rng=random.getstate()
    original_positions=ns['get_id_train_val_test'](total_size=55723,split_seed=123,train_ratio=.8,val_ratio=.1,test_ratio=.1)
    random.setstate(rng)
    class IdentifierOnly(dict):
        def get(self,key,*default):
            require(key=='jid','Selection accessed a nonidentifier field');return super().get(key,*default)
        def __getitem__(self,key):
            require(key=='jid','Selection accessed labels/structures');return super().__getitem__(key)
    chosen,split=selection([IdentifierOnly(jid=x['jid']) for x in rows],reference)
    require([chosen[k] for k in ('train','validation','test')]==[[int(i) for i in ids] for ids in original_positions],'Actual original split function mismatch')
    require([len(chosen[k]) for k in ('train','validation','test')]==[44578,5572,5572],'Original counts differ')
    # Access only selected TRAIN labels. Positions, not JID, determine records.
    labels=np.asarray([rows[i]['formation_energy_peratom'] for i in chosen['train']],dtype=float)
    require(np.isfinite(labels).all(),'Invalid training labels; no replacement allowed')
    norm=dict(mean=float(labels.mean()),std=float(labels.std(ddof=0)),ddof=0)
    duplicate_train=[i for i in chosen['train'] if rows[i]['jid']=='JVASP-97311']
    require(len(duplicate_train)==3 and len(set(duplicate_train))==3,'Duplicate raw records removed/collapsed')
    for i in duplicate_train:
        pos=chosen['train'].index(i)
        require(labels[pos]==rows[i]['formation_energy_peratom'],'Duplicate label changed')
    # Wrong protocol cache and old state must fail BEFORE GPU initialization.
    old=HOME/'prepared_full_rolling_20261022_1743'
    try:inspect(old)
    except RuntimeError:pass
    else:raise AssertionError('Deduplicated cache accepted')
    from . import rolling as rs
    try:rs.inside_run(HOME/'full_Dense_seed123_timing_20261022_1810/epoch_002/state.pt')
    except RuntimeError:pass
    else:raise AssertionError('Old deduplicated checkpoint accepted')
    from .run_dense import validate_gpu_selection,GPU1
    previous=os.environ['CUDA_VISIBLE_DEVICES']
    try:
        os.environ['CUDA_VISIBLE_DEVICES']='0'
        try:validate_gpu_selection()
        except RuntimeError:pass
        else:raise AssertionError('GPU0 accepted')
        os.environ['CUDA_VISIBLE_DEVICES']=GPU1;validate_gpu_selection()
    finally:os.environ['CUDA_VISIBLE_DEVICES']=previous
    # Existing cached graphs only; recompute labels using ORIGINAL full-train statistics.
    from torch_geometric.data import Data,Batch
    from .model import Pilot,parameter_report
    with gzip.open(old/'graphs.jsonl.gz','rt') as f:sample=[json.loads(next(f)) for _ in range(2)]
    graphs=[];targets=[]
    for v in sample:
        require(v['partition']=='train' and v['raw_pos'] in set(chosen['train']),'Smoke graph not original training row')
        require(v['raw_label']==rows[v['raw_pos']]['formation_energy_peratom'],'Cached raw label mismatch')
        e=len(v['edge_attr']);origin=torch.tensor(v['origin'])
        graphs.append(Data(x=torch.tensor(v['x'],dtype=torch.float32),edge_index=torch.tensor(v['edge_index'],dtype=torch.long),
            edge_attr=torch.tensor(v['edge_attr'],dtype=torch.float32),pilot_geo=torch.zeros((e,1)),
            pilot_gate=torch.zeros(e),pilot_physical=origin==1))
        targets.append(float((torch.tensor(v['raw_label'],dtype=torch.float32)-norm['mean'])/norm['std']))
    cpu_seed(123);model=Pilot('A2-Dense-Radial-Control',cfg['model']).train()
    pred=model(Batch.from_data_list(graphs)).reshape(-1);loss=(pred-torch.tensor(targets)).square().mean()
    require(torch.isfinite(loss).item(),'Nonfinite Dense forward');loss.backward()
    require(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()),'Dense backward inactive')
    require(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),'Nonfinite Dense gradient')
    free=shutil.disk_usage(HOME).free;require(free>=2*1024**3+1024**3,'Insufficient 2 GiB reserve plus 1 GiB original-only budget')
    require(record==verify_sources(),'Source changed during CPU test')
    write_json(out/'cpu_report.json',dict(status='PASS_ORIGINAL_PROTOCOL_MIN_CPU',cpu_only=True,source_record=record,software_versions=software_versions(),
        checks=['actual_original_split_function_full_order_match','44578_5572_5572_plus1','identifier_only_selection',
                'duplicate_JID_raw_position_and_label_preserved','dedup_cache_rejected','old_dedup_checkpoint_rejected',
                'GPU1_UUID_config_guard_GPU0_rejected_without_CUDA','two_cached_graph_Dense_forward_backward_finite',
                '2GiB_reserve_plus_1GiB_projected_incremental_budget'],
        train=44578,validation=5572,test_identifiers=5572,unassigned=split['unassigned_raw_position'],
        normalization=norm,parameters=parameter_report(model),loss=float(loss.detach()),free_bytes=free,
        duplicate_train_JVASP97311_positions=duplicate_train,full_cache_production_executed=False,
        gpu_used=False,original_cache_full_runtime_audit='PENDING_USER_PRODUCTION',
        remaining_comparability_differences=['private shuffle Generator/workers0 versus original DataLoader/Ignite workers10 and evaluation iteration RNG',
            'original normalized float32 validation MAE reproduced mathematically; reduction/engine floating details not proven bitwise',
            'historical train/test share two JIDs by original protocol; deliberately preserved; test labels not read']))
    print('PASS '+str(out/'cpu_report.json'))
if __name__=='__main__':main()
