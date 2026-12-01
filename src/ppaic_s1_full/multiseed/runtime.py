"""Multi-seed protocol/source/cache/space guards. No model or device work on import."""
from pathlib import Path
import shutil
from ppaic_s1_pilot.runtime import *
from ppaic_s1_full.radial_ablation.runtime import verify_sources as frozen_verify
HERE=Path(__file__).resolve().parent
SCHEMA='ppaic_multiseed_paired_rolling_v1'
GROUPS=('dr_seed42','mask_seed42','dr_seed3407','mask_seed3407')
GPU1=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
CACHE=HOME/'prepared_original_dense_seed123_v1'
RUN_BUDGET=384*1024**2
RESERVE=2*1024**3
ATOMIC=128*1024**2
EVAL_BUDGET=64*1024**2

def group_id(arm,seed):
    require(arm in ('dr','mask') and seed in (42,3407),'Only four predeclared groups allowed')
    return arm+'_seed'+str(seed)

def shuffle_generator(training_seed):
    import torch
    require(training_seed in (42,3407),'Unsupported shuffle seed')
    return torch.Generator(device='cpu').manual_seed(training_seed)

def verify_inventory(directory,m):
    directory=Path(directory)
    require({p.name for p in directory.glob('*.py')}==set(m['sources']),'Unmanifested multi-seed source')
    for n,s in {**m['sources'],**m['assets']}.items():require(digest(directory/n)==s,'Multi-seed source/asset changed: '+n)

def verify_sources():
    parent=frozen_verify();m=read_json(HERE/'SOURCE_MANIFEST.json')
    require(digest(ROOT/'ppaic_s1_full/radial_ablation/SOURCE_MANIFEST.json')==m['parent_manifest_sha256'],'Frozen seed123 Mask manifest changed')
    verify_inventory(HERE,m)
    return dict(parent,multiseed_parent_sources=parent['full_sources'],full_sources=m)

def frozen_protocol():return read_json(HERE/'MULTISEED_PROTOCOL.json')

def verify_cache(directory=CACHE):
    from ppaic_s1_full.original_protocol.data import inspect
    from ppaic_s1_full.original_protocol.runtime import verify_sources as ov,validate_full_cpu_report as cv
    p=Path(directory).resolve();require(p==CACHE,'Foreign cache path forbidden')
    meta,split=inspect(p,p/'audit/full_cache_audit.json');f=frozen_protocol();r=read_json(p/'release_protocol.json')
    require(meta['graph_cache_sha256']==f['cache_sha256'] and meta['split_sha256']==f['split_sha256'],'Frozen dataset fingerprint differs')
    require(split['normalization']==f['normalization'] and meta['config']==f['original_config'],'Frozen config/normalization differs')
    require(r['status']=='ORIGINAL_PROTOCOL_CACHE_READY' and r['source_record']==ov(),'Original cache release differs')
    cv(r['cpu_report']);require(digest(r['cpu_report'])==r['cpu_report_sha256'],'Original CPU receipt changed')
    require(digest(p/'audit/full_cache_audit.json')==r['prepared_audit_sha256'],'Original audit receipt changed')
    return meta,split

def validate_full_cpu_report(path):
    p=Path(path).resolve();require(HOME in p.parents,'Home CPU evidence required');r=read_json(p)
    require(r['status']=='PASS_MULTISEED_CPU' and r['cpu_only'],'Missing multi-seed acceptance')
    require(r['source_record']==verify_sources() and r['software_versions']==software_versions(),'Stale multi-seed CPU report')
    for k in ('cache_protocol','initialization_alignment','different_seeds','shuffle_alignment_500_epochs','four_group_resume','checkpoint_rejection','atomicity','mask_gradient','evaluation_helpers','source_integrity'):
        require(r['checks'].get(k) is True,'Incomplete acceptance: '+k)
    require(set(r['groups'])==set(GROUPS),'Incomplete group acceptance')
    return r

def validate_gpu_selection(env=None):
    env=os.environ if env is None else env
    require(env.get('CUDA_VISIBLE_DEVICES')==GPU1 and env.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','Only physical GPU1 UUID permitted')

def completed_groups():
    done=set()
    for g in GROUPS:
        for p in HOME.glob('multiseed_'+g+'_*'):
            if not p.is_dir() or p.is_symlink():continue
            owner=p/'OWNER.json';complete=p/'completed.json'
            if not owner.exists() or not complete.exists():continue
            o=read_json(owner);c=read_json(complete)
            require(o.get('schema')==SCHEMA and o.get('group_id')==g,'Unexpected formal output owner')
            require(c['status']=='COMPLETE_FULL_500' and c['global_step']==348000,'Incomplete formal output marker')
            done.add(g)
    return done

def require_space(group=None,free_bytes=None,per_epoch=False):
    free=shutil.disk_usage(HOME).free if free_bytes is None else free_bytes
    done=completed_groups();remaining=set(GROUPS)-done
    if group is not None:require(group not in done,'Group already completed; no repeat training')
    n=len(remaining)-(1 if per_epoch and group in remaining else 0)
    required=RESERVE+n*RUN_BUDGET+ATOMIC+EVAL_BUDGET
    require(free>=required,'Insufficient cumulative four-group budget; do not remove history')
    return dict(free_bytes=free,required_bytes=required,remaining_groups=sorted(remaining))
