"""Stage18 identity, CPU and I/O boundaries; no training work on import."""
from pathlib import Path
import hashlib,json,os,sys,shutil,datetime,stat
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
HOME=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_Stage18_Active_MLP_Capacity_v1'))
GPU1=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
LOCK=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/.dr_multiseed_gpu1.lock'))
GROUPS=tuple('active_mlp_seed'+str(x) for x in (123,42,3407))
def require(v,msg):
    if not v: raise RuntimeError(msg)
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read_json(p):return json.loads(Path(p).read_text())
def write_json(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def group_id(arm,seed):
    require(arm=='active_mlp' and seed in (123,42,3407),'Wrong Stage18 group')
    return arm+'_seed'+str(seed)
def cpu_seed(seed):
    import random,numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.random.default_generator.manual_seed(seed)
def shuffle_generator(seed):
    import torch
    require(seed in (123,42,3407),'Wrong seed')
    return torch.Generator(device='cpu').manual_seed(seed)
def software_versions():
    from importlib.metadata import version
    return {n:version(n) for n in ('torch','torch-geometric','torch-scatter','jarvis-tools','numpy')}
def verify_sources():
    m=read_json(HERE/'SOURCE_MANIFEST.json')
    for p,h in m['protected'].items():require(digest(p)==h,'Historical dependency changed: '+p)
    for n,h in m['stage18'].items():require(digest(HERE/n)==h,'Stage18 source/config changed: '+n)
    return m
def binding():return read_json(HERE/'BINDINGS.json')
def inspect_cache(directory=None,audit=None):
    v=binding();p=Path(v['cache'])
    require(directory is None or Path(directory).resolve()==p.resolve(),'Wrong cache')
    m=read_json(p/'prepared.json');s=read_json(p/'split_manifest.json')
    require(m['config']==v['original_config'] and m['status']=='PASS_ORIGINAL_CACHE','Cache config differs')
    for n,h in m['files'].items():require(Path(n).name==n and digest(p/n)==h,'Cache file changed: '+n)
    require(m['graph_cache_sha256']==v['cache_sha256'] and m['split_sha256']==v['split_sha256'],'Wrong graph/split')
    require(s['normalization']==v['normalization'] and s['excluded_duplicate_jids']==[],'Norm/dedup differs')
    require(s['original_config_sha256']==digest(v['baseline_config']) and s['original_split_sha256']==digest(v['baseline_split']),'Moved baseline not hash-bound')
    refs=read_json(v['baseline_split'])
    for part,key in [('train','id_train'),('validation','id_val'),('test','id_test')]:
        require(s[part+'_jids']==refs[key],'Wrong ordered IDs: '+part)
    require(len(s['train_raw_positions'])==44578 and len(s['validation_raw_positions'])==5572 and len(s['test_jids'])==5572,'Counts differ')
    return m,s
def validate_full_cpu_report(path):
    p=Path(path).resolve();require(HOME in p.parents,'CPU evidence outside Stage18')
    r=read_json(p)
    require(r['status']=='PASS' and r['source_manifest_SHA256']==digest(HERE/'SOURCE_MANIFEST.json'),'CPU report missing/stale')
    require(r['parameter_count']==3026942 and r['CUDA_initialized'] is False,'Wrong CPU identity')
    return r
def require_space(group=None,per_epoch=False):
    # Reuse frozen historical 384MiB/run +2GiB safety, extended to three new runs.
    required=2*1024**3+3*384*1024**2+128*1024**2+64*1024**2
    free=shutil.disk_usage(HOME).free;require(free>=required,'Home space below historical-derived budget')
    return dict(free_bytes=free,required_bytes=required,estimate='2GiB safety +3x384MiB rolling-run +128MiB atomic +64MiB eval; not all500states')
def setup(out,cpu=True):
    out=Path(out).resolve();require(HOME in out.parents,'Outputs must be under Stage18 Home root')
    sys.dont_write_bytecode=True
    for key in ('TMPDIR','TMP','TEMP','MPLCONFIGDIR','XDG_CACHE_HOME','TORCH_HOME','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR'):
        p=out/'runtime'/key.lower();p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
    import tempfile
    tempfile.tempdir=os.environ['TMPDIR']
    from ppaic_s1_pilot.runtime import bootstrap
    T=bootstrap(cpu_only=cpu)
    # Keep the CUDA API prohibitions installed by bootstrap, without profiling every SymPy operation.
    sys.setprofile(None)
    return T
def install_output_guard(out):
    out=Path(out).resolve()
    def inside(p):
        if isinstance(p,int):return True
        q=Path(os.fsdecode(p)).resolve()
        return q==out or out in q.parents or str(q)=='/dev/null'
    def guard(event,args):
        if event=='open' and not isinstance(args[0],int):
            flags=args[2];mode=args[1]
            if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) or isinstance(mode,str) and any(c in mode for c in 'wax+'):
                require(inside(args[0]),'Write outside new attempt: '+str(args[0]))
        elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.truncate'):
            require(inside(args[0]),'Mutation outside attempt')
        elif event in ('os.rename','os.link'):
            require(inside(args[0]) and inside(args[1]),'Cross-root mutation')
        elif event=='os.symlink':raise RuntimeError('Runtime symlink forbidden')
    sys.addaudithook(guard)
