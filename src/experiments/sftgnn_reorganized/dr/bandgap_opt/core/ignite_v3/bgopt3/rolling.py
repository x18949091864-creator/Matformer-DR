"""Storage-only v3: two full states, durable best snapshot, no per-epoch Val predictions."""
from pathlib import Path
import os,re,uuid,json,gzip,hashlib,shutil
from .runtime import require,digest,read_json,write_json,HOME,GROUPS,group_id
from ppaic_s1_pilot.resume_state import json_bytes,fsync_dir,durable_write,atomic_projection,capture_rng,restore_rng,pack_scheduler,restore_scheduler,safe_load
SCHEMA='bandgap_OPT300_Ignite_final_epoch_storage_v3'

def model_digest(model):
    h=hashlib.sha256()
    for n,t in sorted(model.items()):
        v=t.detach().cpu().contiguous()
        h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(list(v.shape)).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()

def create_run(out,group):
    write_json(Path(out)/'OWNER.json',dict(schema=SCHEMA,group_id=group,run_id=uuid.uuid4().hex,retention=2))

def inside_run(path,expected_group=None):
    p=Path(path)
    require(p.is_absolute() and p.resolve()==p and not p.is_symlink(),'Absolute nonredirected state required')
    require(HOME in p.parents and p.name=='state.pt' and re.fullmatch('epoch_[0-9]{3}',p.parent.name),'Not a committed Home epoch state')
    o=read_json(p.parent.parent/'OWNER.json')
    require(o['schema']==SCHEMA and o['group_id'] in GROUPS and o['retention']==2,'Foreign storage/run identity')
    require(expected_group is None or o['group_id']==expected_group,'Cross-group checkpoint')
    return p

def best_from_history(history):
    e=min(history,key=lambda x:(x['record']['validation']['mae_eV'],x['record']['epoch']))
    return dict(epoch=e['record']['epoch'],validation=e['record']['validation'],checkpoint='best_model.pt')

def validate_state(state):
    _validate_base(state)
    import torch
    best=state['best_model_state']
    require(set(best)==set(state['model']),'Best model field inventory differs')
    require(all(t.shape==state['model'][n].shape and t.dtype==state['model'][n].dtype and torch.isfinite(t).all().item() for n,t in best.items()),'Invalid best snapshot')
    require(model_digest(best)==state['best_model_sha256'],'Best snapshot SHA differs')
    require(state['protocol']['checkpoint_storage']=='rolling_best_snapshot_no_val_predictions_v3','Storage protocol mismatch')

def retired(run,rel,h):
    owner=read_json(run/'OWNER.json')
    for p in run.glob('gc_after_*.json'):
        v=read_json(p)
        if v['schema']==SCHEMA and v['owner']==owner and any(x['path']==rel and x['sha256']==h for x in v['retired']):return True
    return False

def verify_chain(path,state,allow_completed=False,allow_newer=False):
    path=inside_run(path,state['protocol']['group_id']);run=path.parent.parent
    require(allow_completed or not(run/'completed.json').exists(),'Completed run cannot resume')
    epochs=[int(p.name[6:]) for p in run.glob('epoch_*') if re.fullmatch('epoch_[0-9]{3}',p.name)]
    require(epochs and (allow_newer or max(epochs)==state['completed_epoch']),'Not latest committed epoch; explicit verified fallback required')
    require([e['record']['epoch'] for e in state['history']]==list(range(1,state['completed_epoch']+1)),'History gaps/duplicates')
    current=path.parent;expected=None;head=None
    for e in reversed(state['history']):
        require(str(current)==e['commit_dir'] and current.resolve()==current,'History path differs')
        c=read_json(current/'commit.json')
        if expected:require(digest(current/'commit.json')==expected,'Parent commit SHA differs')
        require(c['schema']==SCHEMA and c['epoch']==e['record']['epoch'],'Commit identity differs')
        require(set(c['permanent'])=={'metrics.json','order.json.gz','lr.json.gz'} and set(c['ephemeral'])=={'state.pt'},'Commit inventory differs')
        for n,h in c['permanent'].items():require(digest(current/n)==h,'Permanent artifact changed: '+str(current/n))
        require(read_json(current/'metrics.json')==e['record'],'Metrics differ')
        require(c['validation_digest']==e['predictions_sha256'],'Validation digest identity differs')
        for name,key in [('order.json.gz','shuffle_order_sha256'),('lr.json.gz','lr_schedule_sha256')]:
            require(hashlib.sha256(gzip.decompress((current/name).read_bytes())).hexdigest()==e['record'][key],'Order/LR digest differs')
        f=current/'state.pt'
        if current==path.parent:
            require(f.is_file() and digest(f)==c['ephemeral']['state.pt'],'Chosen recovery state damaged')
        elif not f.exists():
            require(retired(current.parent,str(f.relative_to(current.parent)),c['ephemeral']['state.pt']),'Missing state without GC authorization')
        # Nonselected retained state is checked by recovery selection/GC. It is
        # not authoritative for restoring this selected complete state.
        if head is None:head=dict(directory=str(current),sha256=digest(current/'commit.json'))
        p=c['parent']
        if p is None:require(c['epoch']==1,'Missing ancestry')
        else:
            current=inside_run(Path(p['directory'])/'state.pt',state['protocol']['group_id']).parent;expected=p['sha256']
    validate_state(state)
    return head

def validate_projections(run,state,allow_tail=False):
    run=Path(run);canonical=[e['record'] for e in state['history']];issues=[]
    if (run/'metrics.jsonl').exists():
        found=[json.loads(l) for l in (run/'metrics.jsonl').read_text().splitlines()]
        shared=min(len(found),len(canonical))
        require(found[:shared]==canonical[:shared],'Divergent committed metrics; stop')
        require(len(found)<=len(canonical) or allow_tail,'Unexpected later metric rows')
        if found!=canonical:issues.append('metrics prefix/tail reconstructed only in new output')
    else:issues.append('missing metrics projection')
    for name in ('latest.json','best.json'):
        try:
            v=read_json(run/name)
            if name=='latest.json':
                ok=(v['epoch']==state['completed_epoch'] and v['checkpoint']==str(run/('epoch_%03d/state.pt'%v['epoch'])) and v['sha256']==digest(v['checkpoint']))
            else:ok=v==dict(state['best'],checkpoint=str(run/'best_model.pt'),model_sha256=state['best_model_sha256'])
            if not ok:issues.append('stale '+name)
        except (OSError,ValueError,KeyError,TypeError):issues.append('missing/damaged '+name)
    return dict(issues=issues,repair='Only regenerate projections in a NEW output; source remains read-only')

def project(out,state,checkpoint):
    import torch
    out=Path(out);dest=out/'best_model.pt'
    expected=dict(schema=SCHEMA,epoch=state['best']['epoch'],validation=state['best']['validation'],
                  protocol=state['protocol'],model_sha256=state['best_model_sha256'])
    keep=False
    if dest.exists():
        require(not dest.is_symlink(),'Redirected best file')
        try:
            b=safe_load(dest);keep=all(b.get(k)==v for k,v in expected.items()) and model_digest(b['model'])==state['best_model_sha256']
        except Exception:keep=False
    if not keep:
        temp=out/('.best_model.'+uuid.uuid4().hex+'.tmp')
        try:
            with temp.open('xb') as f:
                torch.save(dict(expected,model=state['best_model_state']),f,_use_new_zipfile_serialization=False);f.flush();os.fsync(f.fileno())
            b=safe_load(temp);require(all(b[k]==v for k,v in expected.items()) and model_digest(b['model'])==state['best_model_sha256'],'Best round-trip differs')
            os.replace(temp,dest);fsync_dir(out)
        finally:
            if temp.exists():temp.unlink()
    atomic_projection(out/'metrics.jsonl',''.join(json.dumps(e['record'],allow_nan=False)+'\n' for e in state['history']).encode())
    atomic_projection(out/'best.json',json_bytes(dict(state['best'],checkpoint=str(dest),model_sha256=state['best_model_sha256'])))
    # latest is published only after the full state and best projection verify.
    atomic_projection(out/'latest.json',json_bytes(dict(epoch=state['completed_epoch'],checkpoint=str(checkpoint),sha256=digest(checkpoint))))

def select_recovery(run,allow_previous=False):
    run=Path(run);require(run.resolve()==run and HOME in run.parents,'Foreign recovery run')
    require(not(run/'completed.json').exists(),'Completed run cannot resume')
    dirs=sorted([p for p in run.glob('epoch_*') if re.fullmatch('epoch_[0-9]{3}',p.name)],reverse=True)
    require(dirs,'No committed epoch')
    rejected=[];pending=[p.name for p in run.glob('.epoch_*.pending.*')]
    for d in dirs[:2]:
        try:
            cp=inside_run(d/'state.pt')
            c=read_json(d/'commit.json');require(c['schema']==SCHEMA and digest(cp)==c['ephemeral']['state.pt'],'State SHA mismatch')
            state=safe_load(cp);verify_chain(cp,state,allow_newer=allow_previous)
            return cp,dict(selected_epoch=state['completed_epoch'],selected_checkpoint=str(cp),selected_sha256=digest(cp),rejected_newer=rejected,
                           pending_ignored_not_deleted=pending,explicit_fallback=allow_previous,source_read_only=True)
        except (OSError,ValueError,RuntimeError,KeyError,EOFError) as exc:
            rejected.append(dict(epoch=d.name,error=str(exc)))
            require(allow_previous,'Latest checkpoint invalid; retry with explicit previous-epoch recovery; '+str(exc))
    raise RuntimeError('No valid retained complete checkpoint: '+str(rejected))

def collect(out,state,fail_before_delete=False):
    out=Path(out).resolve();owner=read_json(out/'OWNER.json')
    require(owner['schema']==SCHEMA and owner['retention']==2 and owner['group_id']==state['protocol']['group_id'],'GC owner differs')
    keep=set()
    for e in state['history'][-2:]:
        p=Path(e['commit_dir'])/'state.pt';c=read_json(p.parent/'commit.json')
        require(p.is_file() and not p.is_symlink() and digest(p)==c['ephemeral']['state.pt'],'Two recovery states not valid; no GC')
        validate_state(safe_load(p));keep.add(str(p))
    b=safe_load(out/'best_model.pt')
    require(b['epoch']==state['best']['epoch'] and b['model_sha256']==state['best_model_sha256'] and model_digest(b['model'])==state['best_model_sha256'],'Current best not valid; no GC')
    require(read_json(out/'latest.json')['sha256']==digest(out/('epoch_%03d/state.pt'%state['completed_epoch'])),'Latest pointer not committed; no GC')
    deletion=[]
    for d in sorted(out.glob('epoch_*')):
        if not re.fullmatch('epoch_[0-9]{3}',d.name):continue
        require(d.resolve().parent==out and not d.is_symlink(),'Redirected GC directory')
        c=read_json(d/'commit.json');f=d/'state.pt'
        if str(f) in keep or not f.exists():continue
        require(c['schema']==SCHEMA and not f.is_symlink() and f.stat().st_nlink==1 and digest(f)==c['ephemeral']['state.pt'],'Unsafe GC target')
        deletion.append(dict(path=str(f.relative_to(out)),sha256=c['ephemeral']['state.pt']))
    plan=out/('gc_after_%03d.json'%state['completed_epoch'])
    doc=dict(schema=SCHEMA,owner=owner,verified_epoch=state['completed_epoch'],retained=sorted(keep),retired=deletion)
    if plan.exists():
        previous=read_json(plan)
        require(all(previous[k]==doc[k] for k in ('schema','owner','verified_epoch','retained')) and all(x in previous['retired'] for x in deletion),'GC retry identity differs')
    else:durable_write(plan,json_bytes(doc))
    fsync_dir(out)
    if fail_before_delete:raise RuntimeError('Injected GC interruption before deletion')
    for v in deletion:
        f=out/v['path'];require(f.resolve().parent.parent==out and digest(f)==v['sha256'],'GC target changed');f.unlink();fsync_dir(f.parent)

def commit_epoch(out,state,predictions,order,parent,fault=None,gc_fault=False,lr=None):
    import torch
    out=Path(out);epoch=state['completed_epoch'];final=out/('epoch_%03d'%epoch)
    require(out.resolve()==out and HOME in out.parents and not final.exists(),'Unsafe or existing epoch')
    if parent:
        require(digest(Path(parent['directory'])/'commit.json')==parent['sha256'] and state['history'][-2]['commit_dir']==parent['directory'],'Parent changed')
    lr=[] if lr is None else lr
    require(hashlib.sha256(json_bytes(predictions)).hexdigest()==state['history'][-1]['predictions_sha256'],'Validation digest mismatch')
    require(hashlib.sha256(json_bytes(order)).hexdigest()==state['current_metrics']['shuffle_order_sha256'],'Order differs')
    require(hashlib.sha256(json_bytes(lr)).hexdigest()==state['current_metrics']['lr_schedule_sha256'],'LR differs')
    tmp=out/('.epoch_%03d.pending.'%epoch+uuid.uuid4().hex);tmp.mkdir()
    try:
        durable_write(tmp/'metrics.json',json_bytes(state['current_metrics']))
        durable_write(tmp/'order.json.gz',gzip.compress(json_bytes(order),compresslevel=3,mtime=0))
        durable_write(tmp/'lr.json.gz',gzip.compress(json_bytes(lr),compresslevel=3,mtime=0))
        with (tmp/'state.pt').open('xb') as f:
            if fault:fault(epoch,f)
            torch.save(state,f,_use_new_zipfile_serialization=False);f.flush();os.fsync(f.fileno())
        loaded=safe_load(tmp/'state.pt');validate_state(loaded);require(loaded['protocol']==state['protocol'],'State identity round trip')
        c=dict(schema=SCHEMA,epoch=epoch,parent=parent,permanent={n:digest(tmp/n) for n in ('metrics.json','order.json.gz','lr.json.gz')},
               ephemeral={'state.pt':digest(tmp/'state.pt')},validation_digest=state['history'][-1]['predictions_sha256'])
        durable_write(tmp/'commit.json',json_bytes(c));fsync_dir(tmp);os.replace(tmp,final);fsync_dir(out)
        for n,h in {**c['permanent'],**c['ephemeral']}.items():require(digest(final/n)==h,'Published checksum failure')
        project(out,state,final/'state.pt');collect(out,state,fail_before_delete=gc_fault)
        return dict(directory=str(final),sha256=digest(final/'commit.json'))
    except BaseException:
        # Only this call's NEW uncommitted temporary directory; never a final epoch.
        if tmp.exists():
            require(tmp.parent==out and not tmp.is_symlink(),'Unsafe temporary cleanup');shutil.rmtree(tmp)
        raise

def _validate_base(state):
    import torch
    require(all((torch.isfinite(t).all().item() for t in state['model'].values())), 'Nonfinite serialized model')
    require(all((torch.isfinite(t).all().item() for v in state['optimizer']['state'].values() for t in v.values() if isinstance(t, torch.Tensor))), 'Nonfinite serialized optimizer')
    require(state['schema'] == SCHEMA and state['completed_epoch'] == len(state['history']), 'State history/schema mismatch')
    require(state['protocol']['seed'] == state['protocol']['training_seed'] and state['protocol']['split_seed'] == 123 and (state['protocol']['group_id'] == group_id(state['protocol']['arm'], state['protocol']['training_seed'])), 'Invalid seed/group protocol')
    require(state['global_step'] == state['completed_epoch'] * state['protocol']['steps_per_epoch'], 'State step mismatch')
    require(state['scheduler']['last_epoch'] == state['global_step'] and state['scheduler']['total_steps'] == state['protocol']['total_steps'], 'Scheduler incomplete')
    require(state['best'] == best_from_history(state['history']) and state['current_metrics'] == state['history'][-1]['record'], 'State metrics/best mismatch')
    require({n: [list(t.shape), str(t.dtype)] for (n, t) in state['model'].items()} == state['protocol']['model_state_spec'], 'State model structure mismatch')
    for v in state['optimizer']['state'].values():
        if 'step' in v:
            require(int(v['step'].item()) == state['global_step'], 'Optimizer counter mismatch')
    require(set(state['rng']) == {'python', 'numpy', 'torch_cpu', 'shuffle', 'cuda'}, 'RNG state incomplete')
    require(state['engine']['iteration']==state['global_step'] and state['engine']['epoch_length']==state['protocol']['steps_per_epoch'] and state['engine']['max_epochs']==state['protocol']['epochs'], 'Ignite progress mismatch')
    require(state['engine_seed']==state['protocol']['engine_seed'], 'Ignite seed offset mismatch')


def check_protocol(state, expected):
    require(state.get('schema') == SCHEMA, 'Not a complete versioned resume checkpoint')
    require(state.get('protocol') == expected, 'Strict resume protocol mismatch (arm/data/config/source/groups/device)')
    epoch = state['completed_epoch']
    require(isinstance(epoch, int) and 0 < epoch < expected['epochs'], 'Run already complete or invalid epoch')
    require(state['global_step'] == epoch * expected['steps_per_epoch'], 'Global optimizer step mismatch')
    require(state['scheduler']['total_steps'] == expected['total_steps'] and state['scheduler']['last_epoch'] == state['global_step'], 'OneCycle state mismatch')
    require(len(state['history']) == epoch, 'Checkpoint metric history is incomplete')
    require(state['current_metrics'] == state['history'][-1]['record'], 'Current epoch metrics differ')
    require({n: [list(t.shape), str(t.dtype)] for (n, t) in state['model'].items()} == expected['model_state_spec'], 'Stored model structure differs')
    groups = state['optimizer']['param_groups']
    require(len(groups) == len(expected['optimizer_initial_groups']), 'Optimizer group count differs')
    for (saved, initial, lr) in zip(groups, expected['optimizer_initial_groups'], state['scheduler']['_last_lr']):
        require({k: v for (k, v) in saved.items() if k not in ('lr', 'betas')} == {k: v for (k, v) in initial.items() if k not in ('lr', 'betas')}, 'Optimizer parameter grouping/options differ')
        require(saved['lr'] == lr and saved['betas'][1] == initial['betas'][1], 'Optimizer/scheduler dynamic options differ')
    initial_schedule = expected['scheduler_initial_state']
    evolving = {'last_epoch', '_step_count', '_last_lr'}
    require({k: v for (k, v) in state['scheduler'].items() if k not in evolving} == {k: v for (k, v) in initial_schedule.items() if k not in evolving}, 'OneCycle configuration changed')
