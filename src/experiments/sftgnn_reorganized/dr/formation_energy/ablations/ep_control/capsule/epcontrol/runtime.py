"""EP-only identities, provenance, space and common physical-GPU1 lock."""
from pathlib import Path
from contextlib import contextmanager
import os,shutil,fcntl,subprocess
from ppaic_s1_pilot.runtime import *
from ppaic_s1_full.multiseed.runtime import verify_sources as parent_sources,verify_cache

HERE=Path(__file__).resolve().parent
CODE=HERE.parent
PREP=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/reorganized_ep_cpu_homefix_20261027_115745'))
DESIGN=HOME/'capacity_matched_radial_design_20261025_111414'
CACHE=HOME/'prepared_original_dense_seed123_v1'
GPU1=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
LOCK=HOME/'.dr_multiseed_gpu1.lock'  # same lock as existing DR/Mask launchers
ARM='ep_control'
CONTROL_ID='DR-EndpointProduct-NoDirectRadial-v1'
SCHEMA='ppaic_ep_control_epoch_v1'
GROUPS=tuple('ep_control_seed'+str(s) for s in (123,42,3407))
RESERVE=2*1024**3
RUN_BUDGET=256*1024**2
ATOMIC=128*1024**2
EVAL_BUDGET=64*1024**2

def group_id(arm,seed):
    require(arm==ARM and seed in (123,42,3407),'Only fixed EP-Control arm/seeds allowed')
    return ARM+'_seed'+str(seed)

def shuffle_generator(training_seed):
    import torch
    group_id(ARM,training_seed)
    return torch.Generator(device='cpu').manual_seed(training_seed)

def frozen_protocol():return read_json(PREP/'EP_CONTROL_PROTOCOL.json')

def verify_sources():
    parent=parent_sources();m=read_json(CODE/'SOURCE_MANIFEST.json')
    require({p.name for p in HERE.glob('*.py')}==set(m['sources']),'Unmanifested EP source')
    for n,h in m['sources'].items():require(digest(HERE/n)==h,'EP source changed: '+n)
    for n,h in m['assets'].items():require(digest(CODE/n)==h,'EP asset changed: '+n)
    for p,h in m['relocation_model'].items():require(digest(p)==h,'Relocated model changed: '+p)
    for p,h in m['frozen_files'].items():
        q=Path(p)
        if q.suffix in ('.py','.sh'):
            require(ROOT in q.resolve().parents and str(q.resolve()).startswith('/media/'),'Executable dependency outside Media')
        require(digest(q)==h,'Frozen dependency changed: '+p)
    a=read_json(DESIGN/'CPU_ACCEPTANCE.json')
    require(a['status']=='PASS' and a['source_record']==parent,'EP design receipt stale')
    require(a['initialization']['endpoint_product_seed123']['parameters']['total']==3026881,'Design parameter contract')
    return dict(parent,frozen_multiseed_sources=parent['full_sources'],full_sources=m)

def validate_full_cpu_report(path):
    p=Path(path).resolve();require(p==PREP/'EP_CONTROL_CPU_ACCEPTANCE.json','Exact EP acceptance receipt required')
    r=read_json(p)
    require(r['status']=='PASS_EP_CONTROL_CPU' and r['cpu_only'] and r['source_record']==verify_sources(),'Missing/stale EP CPU acceptance')
    require(r['software_versions']==software_versions(),'CPU software versions changed')
    for k in ('initialization','shuffle_500','gradient','continuous_resume','atomicity','foreign_rejection','best_selection','evaluation_contract','gpu_lock','source_integrity','derivation'):
        require(r['checks'].get(k) is True,'CPU acceptance missing: '+k)
    return r

def completed_groups():
    found=set()
    for g in GROUPS:
        for p in HOME.glob(g+'_*'):
            if not p.is_dir() or p.is_symlink():continue
            if not(p/'OWNER.json').exists():continue
            o=read_json(p/'OWNER.json');require(o['schema']==SCHEMA and o['group_id']==g,'Invalid EP output owner')
            if (p/'completed.json').exists():
                c=read_json(p/'completed.json')
                require(c['status']=='COMPLETE_FULL_500' and c['global_step']==348000,'Invalid EP completion')
                found.add(g)
    return found

def require_space(group=None,free_bytes=None,per_epoch=False):
    free=shutil.disk_usage(HOME).free if free_bytes is None else free_bytes
    done=completed_groups();require(group not in done if group else True,'EP seed already completed')
    # Reserve the outstanding budget for ALL predeclared groups, even serial
    # launches. Read-only resume parents still consume space and are not deleted.
    spent={g:0 for g in GROUPS}
    for g in GROUPS:
        for p in HOME.glob(g+'_*'):
            if not p.is_dir() or p.is_symlink() or not(p/'OWNER.json').exists():continue
            o=read_json(p/'OWNER.json');require(o['schema']==SCHEMA and o['group_id']==g,'Foreign EP directory')
            spent[g]+=sum(f.stat().st_blocks*512 for f in p.rglob('*') if f.is_file() and not f.is_symlink())
    outstanding={g:max(0,RUN_BUDGET-spent[g]) for g in GROUPS if g not in done}
    required=RESERVE+ATOMIC+EVAL_BUDGET+sum(outstanding.values())
    require(free>=required,'Insufficient cumulative EP budget; do not delete history')
    return dict(free_bytes=free,required_bytes=required,outstanding_bytes=outstanding,spent_bytes=spent)

def validate_gpu_selection(env=None):
    env=os.environ if env is None else env
    require(env.get('CUDA_VISIBLE_DEVICES')==GPU1 and env.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','Only physical GPU1 UUID is allowed')

@contextmanager
def exclusive_lock(path=LOCK):
    # Do not unlink lock files; using the same inode keeps old/new launchers
    # mutually exclusive. CPU acceptance passes an isolated fixture path.
    with Path(path).open('a+') as f:
        try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Physical GPU1 lock is occupied')
        try:yield
        finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def probe_gpu1():
    validate_gpu_selection()
    mapping=subprocess.run(['nvidia-smi','-i',GPU1,'--query-gpu=index,uuid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    require(mapping.split(',')[0].strip()=='1' and GPU1 in mapping,'Physical GPU1 mapping mismatch')
    busy=subprocess.run(['nvidia-smi','-i',GPU1,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    require(not busy,'Physical GPU1 is busy')
    return mapping
