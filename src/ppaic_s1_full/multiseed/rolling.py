"""Formal-only rolling states: immutable epoch records, two resumable states, one best model."""
from pathlib import Path
import os,re,uuid,json,gzip
from .runtime import require,digest,read_json,write_json,HOME,GROUPS,group_id
from ppaic_s1_pilot.resume_state import (json_bytes,fsync_dir,durable_write,atomic_projection,
    capture_rng,restore_rng,pack_scheduler,restore_scheduler,safe_load)
SCHEMA='ppaic_multiseed_paired_rolling_v1'

def create_run(out,group):
    write_json(Path(out)/'OWNER.json',dict(schema=SCHEMA,group_id=group,run_id=uuid.uuid4().hex,retention=2))

def inside_run(path,expected_group=None):
    p=Path(path)
    require(p.is_absolute() and not p.is_symlink(),'Absolute nonsymlink state required')
    p=p.resolve();require(HOME in p.parents and p.name=='state.pt' and re.fullmatch(r'epoch_[0-9]{3}',p.parent.name),'Not a formal committed state')
    owner=read_json(p.parent.parent/'OWNER.json')
    require(owner['schema']==SCHEMA and owner.get('group_id') in GROUPS,'Not a multi-seed formal run')
    require(expected_group is None or owner['group_id']==expected_group,'Cross-group checkpoint forbidden')
    return p

def best_from_history(history):
    e=min(history,key=lambda x:(x['record']['validation']['mae_eV_per_atom'],x['record']['epoch']))
    return dict(epoch=e['record']['epoch'],validation=e['record']['validation'],
        checkpoint=str(Path(e['commit_dir'])/'best_model.pt'),predictions=str(Path(e['commit_dir'])/'validation.json.gz'))

def validate_state(state):
    import torch
    require(all(torch.isfinite(t).all().item() for t in state['model'].values()),'Nonfinite serialized model')
    require(all(torch.isfinite(t).all().item() for v in state['optimizer']['state'].values() for t in v.values() if isinstance(t,torch.Tensor)),'Nonfinite serialized optimizer')
    require(state['schema']==SCHEMA and state['completed_epoch']==len(state['history']),'State history/schema mismatch')
    require(state['protocol']['seed']==state['protocol']['training_seed'] and state['protocol']['split_seed']==123
            and state['protocol']['group_id']==group_id(state['protocol']['arm'],state['protocol']['training_seed']),'Invalid seed/group protocol')
    require(state['global_step']==state['completed_epoch']*state['protocol']['steps_per_epoch'],'State step mismatch')
    require(state['scheduler']['last_epoch']==state['global_step'] and state['scheduler']['total_steps']==state['protocol']['total_steps'],'Scheduler incomplete')
    require(state['best']==best_from_history(state['history']) and state['current_metrics']==state['history'][-1]['record'],'State metrics/best mismatch')
    require({n:[list(t.shape),str(t.dtype)] for n,t in state['model'].items()}==state['protocol']['model_state_spec'],'State model structure mismatch')
    for v in state['optimizer']['state'].values():
        if 'step' in v:require(int(v['step'].item())==state['global_step'],'Optimizer counter mismatch')
    require(set(state['rng'])=={'python','numpy','torch_cpu','shuffle','cuda'},'RNG state incomplete')

def project(out,state,checkpoint):
    atomic_projection(Path(out)/'metrics.jsonl',''.join(json.dumps(x['record'],allow_nan=False)+'\n' for x in state['history']).encode())
    atomic_projection(Path(out)/'best.json',json_bytes(state['best']))
    atomic_projection(Path(out)/'latest.json',json_bytes(dict(epoch=state['completed_epoch'],checkpoint=str(checkpoint),sha256=digest(checkpoint))))

def retired(run,rel,sha):
    owner=read_json(run/'OWNER.json')
    for p in run.glob('gc_after_*.json'):
        v=read_json(p)
        if v['schema']==SCHEMA and v['owner']==owner and any(x['path']==rel and x['sha256']==sha for x in v['retired']):
            return True
    return False

def verify_chain(path,state,allow_completed=False):
    path=inside_run(path,expected_group=state['protocol']['group_id']);run=path.parent.parent
    require(allow_completed or not(run/'completed.json').exists(),'Completed run cannot resume')
    epochs=[int(x.name[6:]) for x in run.glob('epoch_*') if re.fullmatch(r'epoch_[0-9]{3}',x.name)]
    require(epochs and max(epochs)==state['completed_epoch'],'Only latest complete epoch can resume')
    current=path.parent;expected_hash=None;head=None
    require([x['record']['epoch'] for x in state['history']]==list(range(1,state['completed_epoch']+1)),'History gaps/duplicates')
    for entry in reversed(state['history']):
        require(str(current)==entry['commit_dir'],'Ancestry path mismatch')
        commit=read_json(current/'commit.json')
        if expected_hash:require(digest(current/'commit.json')==expected_hash,'Parent commit SHA differs')
        require(commit['schema']==SCHEMA and commit['epoch']==entry['record']['epoch'],'Epoch commit identity mismatch')
        require(set(commit['permanent'])=={'metrics.json','validation.json.gz','order.json.gz'},'Permanent inventory differs')
        for n,sha in commit['permanent'].items():require(digest(current/n)==sha,'Permanent epoch artifact changed')
        require(read_json(current/'metrics.json')==entry['record'],'Checkpoint/log metrics mismatch')
        import hashlib
        require(hashlib.sha256(gzip.decompress((current/'validation.json.gz').read_bytes())).hexdigest()==entry['predictions_sha256'],'Prediction history digest mismatch')
        require(hashlib.sha256(gzip.decompress((current/'order.json.gz').read_bytes())).hexdigest()==entry['record']['shuffle_order_sha256'],'Shuffle history digest mismatch')
        for n,sha in commit['ephemeral'].items():
            f=current/n
            if f.exists():require(not f.is_symlink() and digest(f)==sha,'Retained checkpoint changed')
            else:require(retired(current.parent,str(f.relative_to(current.parent)),sha),'Missing checkpoint without durable authorized GC plan')
        if head is None:head=dict(directory=str(current),sha256=digest(current/'commit.json'))
        parent=commit['parent']
        if parent is None:require(commit['epoch']==1,'Missing parent commit')
        else:current=inside_run(Path(parent['directory'])/'state.pt',expected_group=state['protocol']['group_id']).parent;expected_hash=parent['sha256']
    for e in state['history'][-2:]:
        f=Path(e['commit_dir'])/'state.pt'
        require(f.is_file() and digest(f)==read_json(f.parent/'commit.json')['ephemeral']['state.pt'],'Last two verified recovery states missing')
    best=Path(state['best']['checkpoint'])
    require(best.is_file() and digest(best)==read_json(best.parent/'commit.json')['ephemeral']['best_model.pt'],'Current best model missing/changed')
    validate_state(state)
    return head

def validate_projections(run,state):
    canonical=[x['record'] for x in state['history']]
    p=Path(run)/'metrics.jsonl';found=[json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    require(found==canonical[:len(found)] and len(found)<=len(canonical),'Metrics projection diverges')
    latest=Path(run)/'latest.json'
    if latest.exists():
        v=read_json(latest);n=v['epoch'];require(1<=n<=len(canonical),'Latest epoch invalid')
        require(v['checkpoint']==str(Path(state['history'][n-1]['commit_dir'])/'state.pt') and digest(v['checkpoint'])==v['sha256'],'Latest projection diverges')
    bp=Path(run)/'best.json'
    if bp.exists():require(any(read_json(bp)==best_from_history(state['history'][:n]) for n in range(1,len(canonical)+1)),'Best projection diverges')
    return dict(prefix_rows=len(found),committed_rows=len(canonical),reconstruct_in_new_output_only=True)

def collect(out,state,fail_before_delete=False):
    """GC is scoped to this NEW owner's directory. No parent/pilot path can be deleted."""
    out=Path(out).resolve();owner=read_json(out/'OWNER.json')
    require(owner['schema']==SCHEMA and owner['retention']==2 and owner['group_id']==state['protocol']['group_id'],'GC owner invalid')
    keep={str((Path(e['commit_dir'])/'state.pt').resolve()) for e in state['history'][-2:]}
    keep.add(str(Path(state['best']['checkpoint']).resolve()))
    # Validate every protected artifact before publishing deletion intent.
    for name in keep:
        f=Path(name);c=read_json(f.parent/'commit.json');require(f.is_file() and digest(f)==c['ephemeral'][f.name],'Retained recovery/best not validated')
    deletion=[]
    for d in sorted(out.glob('epoch_*')):
        if not re.fullmatch(r'epoch_[0-9]{3}',d.name):continue
        require(d.resolve().parent==out and not d.is_symlink(),'GC redirected epoch')
        c=read_json(d/'commit.json')
        for n,sha in c['ephemeral'].items():
            f=d/n
            if str(f.resolve()) in keep or not f.exists():continue
            require(n in ('state.pt','best_model.pt') and f.resolve().parent==d and not f.is_symlink() and digest(f)==sha,'GC artifact identity mismatch')
            deletion.append(dict(path=str(f.relative_to(out)),sha256=sha))
    plan=out/('gc_after_%03d.json'%state['completed_epoch'])
    write_json(plan,dict(schema=SCHEMA,owner=owner,verified_epoch=state['completed_epoch'],retained=sorted(keep),retired=deletion))
    with plan.open('rb') as f:os.fsync(f.fileno())
    fsync_dir(out)
    if fail_before_delete:raise RuntimeError('Injected GC interruption before deletion')
    for item in deletion:
        f=out/item['path'];require(f.resolve().parent.parent==out and digest(f)==item['sha256'],'GC target changed')
        f.unlink()
        fsync_dir(f.parent)

def commit_epoch(out,state,predictions,order,parent,fault=None,gc_fault=False):
    import torch
    out=Path(out);epoch=state['completed_epoch'];final=out/('epoch_%03d'%epoch)
    require(not final.exists(),'Refuse epoch overwrite')
    if parent is not None:
        require(digest(Path(parent['directory'])/'commit.json')==parent['sha256'],'Parent commit changed before publication')
        require(state['history'][-2]['commit_dir']==parent['directory'],'Parent/history alignment differs')
    tmp=out/('.epoch_%03d.pending.'%epoch+uuid.uuid4().hex);tmp.mkdir()
    durable_write(tmp/'metrics.json',json_bytes(state['current_metrics']))
    durable_write(tmp/'validation.json.gz',gzip.compress(json_bytes(predictions),compresslevel=3,mtime=0))
    durable_write(tmp/'order.json.gz',gzip.compress(json_bytes(order),compresslevel=3,mtime=0))
    with (tmp/'state.pt').open('xb') as f:
        if fault:fault(epoch,f)
        torch.save(state,f,_use_new_zipfile_serialization=False);f.flush();os.fsync(f.fileno())
    # Safe CPU read-back validates a fully serialized state BEFORE atomic publication.
    loaded=safe_load(tmp/'state.pt');validate_state(loaded)
    require(loaded['protocol']==state['protocol'],'State protocol did not round-trip')
    ephemeral={'state.pt':digest(tmp/'state.pt')}
    if state['best']['epoch']==epoch:
        with (tmp/'best_model.pt').open('xb') as f:
            torch.save(dict(schema=SCHEMA,model=state['model'],protocol=state['protocol'],epoch=epoch,validation=state['best']['validation']),f,_use_new_zipfile_serialization=False)
            f.flush();os.fsync(f.fileno())
        require(safe_load(tmp/'best_model.pt')['epoch']==epoch,'Best state did not round-trip')
        ephemeral['best_model.pt']=digest(tmp/'best_model.pt')
    commit=dict(schema=SCHEMA,epoch=epoch,parent=parent,permanent={n:digest(tmp/n) for n in ('metrics.json','validation.json.gz','order.json.gz')},ephemeral=ephemeral)
    durable_write(tmp/'commit.json',json_bytes(commit));fsync_dir(tmp)
    os.replace(tmp,final);fsync_dir(out)
    # Verify published bytes before any cleanup.
    for n,sha in {**commit['permanent'],**commit['ephemeral']}.items():require(digest(final/n)==sha,'Published artifact failed hash verification')
    project(out,state,final/'state.pt')
    collect(out,state,fail_before_delete=gc_fault)
    return dict(directory=str(final),sha256=digest(final/'commit.json'))

def check_protocol(state, expected):
    require(state.get('schema') == SCHEMA, 'Not a complete versioned resume checkpoint')
    require(state.get('protocol') == expected, 'Strict resume protocol mismatch (arm/data/config/source/groups/device)')
    epoch = state['completed_epoch']
    require(isinstance(epoch, int) and 0 < epoch < expected['epochs'], 'Run already complete or invalid epoch')
    require(state['global_step'] == epoch * expected['steps_per_epoch'], 'Global optimizer step mismatch')
    require(state['scheduler']['total_steps'] == expected['total_steps']
            and state['scheduler']['last_epoch'] == state['global_step'], 'OneCycle state mismatch')
    require(len(state['history']) == epoch, 'Checkpoint metric history is incomplete')
    require(state['current_metrics'] == state['history'][-1]['record'], 'Current epoch metrics differ')
    require({n: [list(t.shape), str(t.dtype)] for n, t in state['model'].items()}
            == expected['model_state_spec'], 'Stored model structure differs')
    groups = state['optimizer']['param_groups']
    require(len(groups) == len(expected['optimizer_initial_groups']), 'Optimizer group count differs')
    for saved, initial, lr in zip(groups, expected['optimizer_initial_groups'], state['scheduler']['_last_lr']):
        # Only OneCycle-managed lr and beta1 may evolve; every other optimizer
        # option and ordered parameter identity must be unchanged.
        require({k: v for k, v in saved.items() if k not in ('lr', 'betas')}
                == {k: v for k, v in initial.items() if k not in ('lr', 'betas')}, 'Optimizer parameter grouping/options differ')
        require(saved['lr'] == lr and saved['betas'][1] == initial['betas'][1], 'Optimizer/scheduler dynamic options differ')
    initial_schedule = expected['scheduler_initial_state']
    evolving = {'last_epoch', '_step_count', '_last_lr'}
    require({k: v for k, v in state['scheduler'].items() if k not in evolving}
            == {k: v for k, v in initial_schedule.items() if k not in evolving}, 'OneCycle configuration changed')

