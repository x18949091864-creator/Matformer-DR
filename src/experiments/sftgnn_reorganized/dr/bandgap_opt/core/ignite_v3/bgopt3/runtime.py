"""Code inputs are Media; every mutable path and receipt is Home."""
from pathlib import Path
from contextlib import contextmanager
import os,sys,json,hashlib,fcntl,subprocess,shutil,stat,socket
from ppaic_s1_pilot.runtime import (require,read_json,write_json,digest,cpu_seed,bootstrap as parent_bootstrap,
                                  software_versions,ROOT,BASE)
ROOT=Path(__import__('matformer_public.paths', fromlist=['location']).location('src', ''))  # baseline source tree, path-audit boundary
CODE=Path(__file__).resolve().parent.parent
SPEC=CODE/'protocol_v3.json'
CFG=read_json(SPEC)
PREP=Path(CFG['audit_dir'])
HOME=Path(CFG['output_root'])
FORMATION_HOME=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot'))
GRAPH_CACHE=FORMATION_HOME/'prepared_original_dense_seed123_v1'
GPU1=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
LOCK=FORMATION_HOME/'.dr_multiseed_gpu1.lock'
TARGET='optb88vdw_bandgap'
SCHEMA='bandgap_OPT300_Ignite_final_epoch_storage_v3'
ARMS=('dr','a0')
SEEDS=(123,42,3407)
GROUPS=tuple('bgopt3_'+a+'_seed'+str(s) for a in ARMS for s in SEEDS)
RESERVE=2*1024**3
RUN_BUDGET=320*1024**2
ATOMIC=128*1024**2
EVAL_BUDGET=64*1024**2
def group_id(arm,seed):
    require(arm in ARMS and seed in SEEDS,'Only DR/original A0 predeclared seeds allowed')
    return 'bgopt3_'+arm+'_seed'+str(seed)
def shuffle_generator(seed):
    import torch
    require(seed in SEEDS,'Unsupported training seed')
    return torch.Generator(device='cpu').manual_seed(seed)
def frozen_protocol():return read_json(SPEC)
def verify_sources():
    require(CODE.resolve()==CODE and HOME.resolve()==HOME and PREP.resolve()==PREP,'Redirected code/output root')
    require(str(CODE).startswith('/media/') and str(HOME).startswith(__import__('matformer_public.paths', fromlist=['location']).location('workspace', '')),'Code/output separation changed')
    m=read_json(CODE/'SOURCE_MANIFEST.json')
    require({p.name for p in (CODE/'bgopt3').glob('*.py')}==set(m['sources']),'Unmanifested task source')
    for n,h in m['sources'].items():require(digest(CODE/'bgopt3'/n)==h,'Task source changed: '+n)
    for n,h in m['code_assets'].items():require(digest(CODE/n)==h,'Code asset changed: '+n)
    for n,h in m['data_assets'].items():require(digest(PREP/n)==h,'Home data asset changed: '+n)
    for path,h in read_json(PREP/'FROZEN_INPUT_SHA256.json').items():
        require(digest(path)==h,'Frozen input changed: '+path)
    from ppaic_s1_full.multiseed.runtime import verify_sources as parent_sources
    parent=parent_sources()
    require(parent==read_json(PREP/'FORMATION_PARENT_PROVENANCE.json'),'Frozen parent record changed')
    result=dict(parent);result['formation_sources']=parent['full_sources'];result['full_sources']=m
    return result
def verify_cache():
    from .data import inspect
    return inspect(PREP)
def validate_full_cpu_report(path):
    require(Path(path).resolve()==PREP/'CPU_ACCEPTANCE.json','Exact OPT300 CPU receipt required')
    r=read_json(path)
    require(r['status']=='PASS_OPT300_IGNITE_STORAGE_V3_CPU' and r['cpu_only'],'CPU acceptance missing')
    require(r['source_record']==verify_sources() and r['software_versions']==software_versions(),'Stale CPU evidence')
    require(set(r['checks'])==set(('sources_data','original_metric_flow','paired_models','continuous21_resume','period20','state_fields','rolling2_best_final','fault_recovery','foreign_identity','output_and_lock')) and all(r['checks'].values()),'Incomplete CPU checks')
    return r
_GENERATED_CACHE_FILES={}
def track_generated_cache():
    """Recognize only files just created by the pinned PyG template producer."""
    tmp=Path(os.environ['TMPDIR']).resolve()
    require(HOME in tmp.parents and not tmp.is_symlink(),'Runtime cache must stay in Home')
    producer=Path(__import__('matformer_public.paths', fromlist=['location']).location('lab', 'matformer_env/lib/python3.10/site-packages/torch_geometric/template.py'))
    pinned=read_json(PREP/'FROZEN_INPUT_SHA256.json')
    require(str(producer) in pinned and digest(producer)==pinned[str(producer)],'Unpinned PyG producer')
    allowed=('matformer.models.transformer_MatformerConv_propagate','ppaic_s1_pilot.model_GeometryConv_propagate')
    def creation_hook(event,args):
        if event!='open' or isinstance(args[0],int):return
        path,mode,flags=args
        if not flags & os.O_CREAT:return
        p=Path(os.fsdecode(path)).resolve()
        names=[n for n in allowed if p.name.startswith(n+'_') and p.suffix=='.py']
        if not names:return
        require(p.parent==tmp and not p.exists(),'Unexpected generated-cache destination')
        frame=sys._getframe(1);origin=None
        for _ in range(32):
            if frame is None:break
            if Path(frame.f_code.co_filename).resolve()==producer and frame.f_code.co_name=='module_from_template':
                origin=frame.f_locals;break
            frame=frame.f_back
        require(origin is not None and origin.get('module_name')==names[0],'Cache not created by PyG template generator')
        template=Path(origin['template_path']).resolve()
        require(str(template) in pinned and digest(template)==pinned[str(template)],'Unpinned PyG template')
        _GENERATED_CACHE_FILES[str(p)]=dict(module_name=names[0],producer=str(producer),producer_sha256=pinned[str(producer)],
             template=str(template),template_sha256=pinned[str(template)],created_during_this_process=True)
    sys.addaudithook(creation_hook)
def import_paths():
    out={};generated={}
    allowed=('matformer.models.transformer_MatformerConv_propagate','ppaic_s1_pilot.model_GeometryConv_propagate')
    for name,mod in list(sys.modules.items()):
        if not name.startswith(('bgopt3','matformer','ppaic_s1_')):continue
        value=getattr(mod,'__file__',None)
        if not value:continue
        p=Path(value).resolve()
        if ROOT==p or ROOT in p.parents:
            out[name]=str(p);continue
        require(name in allowed and str(p) in _GENERATED_CACHE_FILES,'Authored/unknown project module outside Media: '+name+' '+str(p))
        fact=_GENERATED_CACHE_FILES[str(p)]
        require(fact['module_name']==name and p.parent==Path(os.environ['TMPDIR']).resolve()
                and HOME in p.parents and not p.is_symlink() and p.stat().st_uid==os.getuid() and p.stat().st_nlink==1,
                'Unverified runtime generated module')
        generated[name]=dict(fact,path=str(p),sha256=digest(p),classification='PyG runtime cache, not authored Bandgap source')
    require(not any(n=='bgopt' or n.startswith('bgopt.') or n=='epcontrol' or n.startswith('epcontrol.') for n in sys.modules),'Old Home experiment code imported')
    return dict(authored_project_sources=out,verified_runtime_generated_PyG_caches=generated)
def new_output(value):
    p=Path(value)
    require(p.is_absolute() and not p.is_symlink(),'Absolute nonsymlink output required')
    p=p.resolve();require(p.parent==HOME and not p.exists(),'New direct Home run child required')
    p.mkdir(exist_ok=False)
    return p
def completed_groups():
    done=set()
    for group in GROUPS:
        for p in HOME.glob(group+'_*'):
            if not p.is_dir() or p.is_symlink() or not(p/'OWNER.json').is_file():continue
            owner=read_json(p/'OWNER.json');require(owner['schema']==SCHEMA and owner['group_id']==group,'Foreign run owner')
            if (p/'completed.json').exists():
                c=read_json(p/'completed.json')
                require(c['status']=='COMPLETE_FULL_300' and c['epochs']==300 and c['global_step']==208800,'Invalid completion')
                done.add(group)
    return done
def require_space(group=None,free_bytes=None,per_epoch=False):
    free=shutil.disk_usage(HOME).free if free_bytes is None else free_bytes
    done=completed_groups();require(group not in done if group else True,'Completed group cannot repeat')
    required=RESERVE+ATOMIC+EVAL_BUDGET+RUN_BUDGET
    require(free>=required,'Insufficient Home current-run budget; no deletion/Media fallback')
    return dict(free_bytes=free,required_bytes=required,current_run_bytes=RUN_BUDGET,policy='current single run; future runs recheck')
def validate_gpu_selection(env=None):
    env=os.environ if env is None else env
    require(env.get('CUDA_VISIBLE_DEVICES')==GPU1 and env.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','Physical GPU1 UUID only')
@contextmanager
def exclusive_lock(path=LOCK):
    with Path(path).open('a+') as f:
        try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Physical GPU1 lock is occupied')
        try:yield
        finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
def probe_gpu1():
    validate_gpu_selection()
    m=subprocess.run(['nvidia-smi','-i',GPU1,'--query-gpu=index,uuid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    require(m.split(',')[0].strip()=='1' and GPU1 in m,'GPU1 mapping mismatch')
    busy=subprocess.run(['nvidia-smi','-i',GPU1,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    require(not busy,'Physical GPU1 occupied')
    return m


def install_io_guard(out):
    """Python I/O guard, not an OS security sandbox. All output stays in this run."""
    out = out.resolve()
    import uuid,multiprocessing
    ipc=HOME/('i_'+uuid.uuid4().hex[:8])
    require(ipc.parent.resolve()==HOME and not ipc.exists(),'Unsafe IPC path')
    ipc.mkdir(exist_ok=False)
    write_json(ipc/'OWNER.json',dict(output=str(out),purpose='foreground DataLoader AF_UNIX IPC'))
    write_json(out/'IPC_LOCATION.json',dict(path=str(ipc),owner=str(ipc/'OWNER.json')))
    # get_temp_dir returns this already-owned short Home path without adding
    # another long pymp-* prefix. Workers inherit it through original fork.
    multiprocessing.current_process()._config['tempdir']=str(ipc)
    sys.dont_write_bytecode = True
    for key in ('TMPDIR', 'TMP', 'TEMP', 'MPLCONFIGDIR', 'XDG_CACHE_HOME', 'TORCH_HOME'):
        directory = out / ('runtime_' + key.lower())
        directory.mkdir()
        os.environ[key] = str(directory)
    import tempfile
    tempfile.tempdir = str(out / 'runtime_tmpdir')

    def inside(value):
        if isinstance(value, int):
            return True
        try:
            p = Path(os.fsdecode(value)).resolve()
            return p == out or out in p.parents or p == ipc or ipc in p.parents
        except (TypeError, ValueError):
            return False

    def null_sink(path, flags):
        if isinstance(path, int) or os.fsdecode(path) != '/dev/null':
            return False
        info = os.lstat('/dev/null')
        return stat.S_ISCHR(info.st_mode) and os.major(info.st_rdev) == 1 and (os.minor(info.st_rdev) == 3) and (not flags & os.O_EXCL) and (flags & os.O_ACCMODE in (os.O_WRONLY, os.O_RDWR))

    def audit(event, args):
        if event == 'open':
            (path, mode, flags) = args
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            writing |= isinstance(mode, str) and any((c in mode for c in 'wax+'))
            if writing and (not inside(path)):
                require(null_sink(path, flags), 'Write outside new run forbidden: ' + str(path))
        elif event in ('os.mkdir', 'os.remove', 'os.rmdir', 'os.truncate', 'os.chmod'):
            require(inside(args[0]), 'Outside-run mutation: ' + event)
        elif event in ('os.rename', 'os.link', 'os.symlink'):
            require(inside(args[0]) and inside(args[1]), 'Outside-run path change: ' + event)
        elif event == 'socket.connect':
            require(args[0].family == socket.AF_UNIX and inside(args[1]), 'External network/IPC forbidden')
        elif event in ('socket.getaddrinfo', 'os.system'):
            raise RuntimeError('Network/shell forbidden in pilot: ' + event)
        elif event == 'subprocess.Popen':
            cmd = args[1]
            require(isinstance(cmd, (list, tuple)) and cmd and (cmd[0] in ('fc-list', 'fc-match')), 'Unexpected subprocess forbidden')
    sys.addaudithook(audit)

def bootstrap(cpu_only=True):
    T=parent_bootstrap(cpu_only=cpu_only)
    if cpu_only:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU-only visibility required')
        # Ignite and DataLoader workers call torch.manual_seed. Preserve its CPU
        # generator semantics without calling ANY accelerator seeding/probes.
        def cpu_manual_seed(seed):
            return T.random.default_generator.manual_seed(int(seed))
        T.manual_seed=cpu_manual_seed
    return T
