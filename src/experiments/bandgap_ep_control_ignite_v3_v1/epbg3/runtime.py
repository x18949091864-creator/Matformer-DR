"""New task identity; all numerical/data logic remains frozen DR Bandgap."""
from pathlib import Path
import os,sys,shutil,importlib
from bgopt3 import runtime as DR
from bgopt3.runtime import *
CODE=Path(__file__).resolve().parent.parent
HERE=CODE/'epbg3'
EP_SPEC=CODE/'EP_PROTOCOL.json'
EP_CFG=read_json(EP_SPEC)
CPU_RECEIPT=Path(EP_CFG['cpu_receipt'])
ARM='ep_control'
ARMS=(ARM,)
SEEDS=(123,42,3407)
SCHEMA='ep_bandgap_OPT300_Ignite_final_epoch_storage_v1'
GROUPS=tuple('epbgopt3_ep_seed'+str(s) for s in SEEDS)
# PREP/SPEC/CFG intentionally remain the exact frozen DR task data/configuration.
def group_id(arm,seed):
    require(arm==ARM and seed in SEEDS,'Only EP Bandgap predeclared seeds')
    return 'epbgopt3_ep_seed'+str(seed)
def verify_sources():
    parent=DR.verify_sources()
    m=read_json(CODE/'SOURCE_MANIFEST.json')
    require(CODE.resolve()==CODE and str(CODE).startswith(str(ROOT)+'/'),'EP code outside Media project')
    require(digest(DR.CODE/'SOURCE_MANIFEST.json')==m['DR_manifest_sha256'],'Frozen DR manifest changed')
    require({p.name for p in HERE.glob('*.py')}==set(m['sources']),'Unmanifested EP adapter')
    for name,h in m['sources'].items():require(digest(HERE/name)==h,'EP adapter changed: '+name)
    for name,h in m['assets'].items():require(digest(CODE/name)==h,'EP asset changed: '+name)
    for path,h in m['reused_model'].items():
        p=Path(path)
        require(ROOT in p.resolve().parents and p.resolve()==p and digest(p)==h,'Frozen EP model changed')
    require(EP_CFG['original_DR_protocol_sha256']==digest(SPEC),'Original OPT protocol changed')
    require(EP_CFG['task_config']==CFG['task_config'] and EP_CFG['normalization']==CFG['normalization'],'EP task config differs from DR')
    for k in ('target','epochs','batch_size','learning_rate','weight_decay','scheduler','normalization','split_seed'):
        require(EP_CFG[k]==CFG[k],'EP formal protocol differs: '+k)
    return dict(parent,original_DR_sources=parent['full_sources'],full_sources=m)
def verify_cache():
    verify_sources()
    return DR.verify_cache()
def validate_full_cpu_report(path):
    require(Path(path).resolve() in (CPU_RECEIPT,PREP/'CPU_ACCEPTANCE.json'),'Foreign CPU receipt')
    DR.validate_full_cpu_report(PREP/'CPU_ACCEPTANCE.json')
    r=read_json(CPU_RECEIPT)
    require(r['status']=='PASS_EP_BANDGAP_CPU' and r['cpu_only'] and r['source_record']==verify_sources(),'Missing/stale EP CPU receipt')
    require(r['software_versions']==software_versions(),'CPU software changed')
    expected={'model_smoke_three_seeds','initialization_alignment','gradient_paths','config_data','optimizer_scheduler','shuffle_rules','loader_counts','source_integrity','derive_AST','checkpoint_identity','synthetic_resume'}
    require(set(r['checks'])==expected and all(r['checks'].values()),'Incomplete EP acceptance')
    for name,h in r['evidence_sha256'].items():
        p=CPU_RECEIPT.parent/name
        require(p.resolve().parent==CPU_RECEIPT.parent and digest(p)==h,'CPU evidence changed')
    return r
def completed_groups():
    found=set()
    for g in GROUPS:
        for p in HOME.glob(g+'_*'):
            if not p.is_dir() or p.is_symlink() or not(p/'OWNER.json').is_file():continue
            owner=read_json(p/'OWNER.json')
            require(owner['schema']==SCHEMA and owner['group_id']==g,'Foreign EP owner')
            if (p/'completed.json').exists():
                c=read_json(p/'completed.json')
                require(c['status']=='COMPLETE_FULL_300' and c['epochs']==300 and c['global_step']==208800,'Invalid EP completion')
                found.add(g)
    return found
def require_space(group=None,free_bytes=None,per_epoch=False):
    free=shutil.disk_usage(HOME).free if free_bytes is None else free_bytes
    done=completed_groups();require(group not in done if group else True,'Completed EP group cannot repeat')
    required=RESERVE+ATOMIC+EVAL_BUDGET+RUN_BUDGET
    require(required==2684354560 and free>=required,'Insufficient Home 2.5GiB guard; never delete history')
    return dict(free_bytes=free,required_bytes=required,current_run_bytes=RUN_BUDGET,policy='current single run; future runs recheck')
def validate_gpu_selection(env=None):
    env=os.environ if env is None else env
    DR.validate_gpu_selection(env)
    require(env.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','cuBLAS setting must precede Python startup')
def probe_gpu1():
    validate_gpu_selection()
    return DR.probe_gpu1()
def import_paths():
    result=DR.import_paths();added={}
    for n,m in list(sys.modules.items()):
        if not(n=='epbg3' or n.startswith('epbg3.') or n=='_epbg3_capacity_design'):continue
        p=Path(m.__file__).resolve()
        require(ROOT in p.parents and str(p).startswith('/media/'),'EP Python source outside Media')
        added[n]=dict(path=str(p),sha256=digest(p))
    result['EP_adapter_sources']=added
    return result
