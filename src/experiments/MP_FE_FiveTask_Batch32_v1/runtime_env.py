"""Scoped IO guard, abstract AF_UNIX IPC, and frozen Media-only PyG generated source."""
import hashlib,importlib.util,json,os,pathlib,socket,sys,traceback,uuid
from common import *
IPC_EVENTS=[]
def setup(batch,stage,allow_codegen=False):
 batch=batch_path(batch)
 os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
 for key in ('TMPDIR','TMP','TEMP','MPLCONFIGDIR','XDG_CACHE_HOME','TORCH_HOME'):
  p=batch/'runtime'/stage/key.lower();p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
 import tempfile,multiprocessing,multiprocessing.connection as connection
 tempfile.tempdir=os.environ['TMPDIR']
 # Ignite imports Torch RPC templates even for single-process training. Keep
 # that generated Python source persistent in Media, never in a Batch temp dir.
 original_temporary_directory=tempfile.TemporaryDirectory
 def temporary_directory(*args,**kwargs):
  caller=pathlib.Path(sys._getframe(1).f_code.co_filename).as_posix()
  if caller.endswith('/torch/distributed/nn/jit/instantiator.py'):
   from types import SimpleNamespace
   return SimpleNamespace(name=str(CODE/'generated'))
  return original_temporary_directory(*args,**kwargs)
 tempfile.TemporaryDirectory=temporary_directory
 # Linux abstract sockets have no filesystem path; no temp output escapes Batch.
 original=connection.arbitrary_address
 prefix=b'\0drmask-'+hashlib.sha256(str(batch).encode()).hexdigest()[:12].encode()+b'-'
 def address(family):
  if family!='AF_UNIX':return original(family)
  value=prefix+str(os.getpid()).encode()+b'-'+uuid.uuid4().hex.encode()
  IPC_EVENTS.append(dict(pid=os.getpid(),address_hex=value.hex(),byte_length=len(value),namespace='Linux abstract AF_UNIX',stage=stage))
  return value
 connection.arbitrary_address=address
 p=read(batch/'MP_TRAINING_PROTOCOL.json')
 denied={p['archive_path'],*p['forbidden_target_sources']}
 def audit(event,args):
  if event=='open' and not isinstance(args[0],int):
   q=pathlib.Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
   writing=bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
   writing|=isinstance(mode,str) and any(x in mode for x in 'wax+')
   if not writing and stage not in ('test','final_audit') and str(q) in denied:raise RuntimeError('TEST_TARGET_ISOLATION: blocked '+str(q))
   if writing:
    allowed=q==batch or batch in q.parents
    generated=allow_codegen and q.parent==CODE/'generated' and q.suffix=='.py'
    null=str(q)=='/dev/null'
    need(allowed or generated or null,'Write outside Batch (or authored-code cache): '+str(q))
    need(not((q==batch or batch in q.parents) and q.suffix in ('.py','.pyc','.sh')),'Program source/bytecode in output Batch forbidden')
  elif event in ('os.mkdir','os.rename','os.remove','os.rmdir','os.truncate','os.chmod','os.link','os.symlink'):
   paths=args[:2] if event in ('os.rename','os.link','os.symlink') else args[:1]
   for value in paths:
    if not isinstance(value,(str,bytes,os.PathLike)):continue
    q=pathlib.Path(os.fsdecode(value)).resolve()
    need(q==batch or batch in q.parents or (allow_codegen and q==CODE/'generated'),'Filesystem mutation outside Batch: '+str(q))
   need(event!='os.symlink','Output symlinks forbidden')
  elif event=='socket.connect':
   sock,addr=args
   if sock.family==socket.AF_UNIX:
    raw=addr.encode() if isinstance(addr,str) else addr
    need(isinstance(raw,bytes) and raw.startswith(prefix),'Unowned IPC namespace')
    IPC_EVENTS.append(dict(pid=os.getpid(),address_hex=raw.hex(),byte_length=len(raw),namespace='actual abstract AF_UNIX connect',stage=stage))
   else:raise RuntimeError('External network forbidden')
  elif event in ('socket.getaddrinfo','os.system'):raise RuntimeError('External network/shell forbidden')
  elif event=='subprocess.Popen':
   cmd=args[1];allowed=isinstance(cmd,(list,tuple)) and cmd and (cmd[0] in ('fc-list','fc-match') or (cmd[0]=='nvidia-smi' and len(cmd)>2 and cmd[1:3]==['-i',GPU]));need(allowed,'Unexpected child in worker')
 sys.addaudithook(audit)
 # Import Torch only after environment, temp caches and IO guard have been installed.
 return p
def install_codegen(batch,allow=False):
 batch=batch_path(batch)
 import torch_geometric.nn.conv.message_passing as mp
 from jinja2 import Environment,FileSystemLoader
 registry=read(batch/'GENERATED_SOURCE_REGISTRY.json') if (batch/'GENERATED_SOURCE_REGISTRY.json').exists() else {}
 def module_from_template(module_name,template_path,tmp_dirname,**kwargs):
  text=Environment(loader=FileSystemLoader(str(pathlib.Path(template_path).parent))).get_template(pathlib.Path(template_path).name).render(**kwargs)
  h=hashlib.sha256(text.encode()).hexdigest()
  if module_name in registry:
   fact=registry[module_name];q=pathlib.Path(fact['path'])
   need(q.parent==CODE/'generated' and fact['sha256']==h==sha(q),'Generated-source template/content mismatch')
  else:
   need(allow,'Unfrozen PyG generated module: '+module_name)
   q=CODE/'generated'/(module_name.replace('.','_')+'_'+h[:16]+'.py')
   if q.exists():need(sha(q)==h,'Generated source collision')
   else:
    with q.open('x') as f:f.write(text)
   registry[module_name]=dict(path=str(q),sha256=h,template=str(template_path),template_sha256=sha(template_path))
   write(batch/'GENERATED_SOURCE_REGISTRY.json',registry,batch)
  if module_name in sys.modules:return sys.modules[module_name]
  spec=importlib.util.spec_from_file_location(module_name,q);m=importlib.util.module_from_spec(spec);sys.modules[module_name]=m;spec.loader.exec_module(m);return m
 mp.module_from_template=module_from_template
def bootstrap(batch,cpu=False,codegen=False,stage='train'):
 sys.path[:0]=[str(ROOT),str(CODE)]
 p=setup(batch,stage,allow_codegen=codegen)
 from ppaic_s1_pilot.runtime import bootstrap as original
 T=original(cpu_only=cpu)
 if cpu:
  T.cuda._lazy_init=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('CUDA forbidden in CPU acceptance'))
  T.manual_seed=lambda seed:T.random.default_generator.manual_seed(int(seed))
 if cpu:
  # Native CUDA lazy initialization and device APIs remain replaced by hard failures;
  # CPU tensors and CUDA_VISIBLE_DEVICES=-1 are used throughout CPU acceptance.
  sys.setprofile(None)
 install_codegen(batch,allow=codegen)
 import importlib.util
 frozen=CODE/'official_snapshot/matformer/graphs.py'
 need(sha(frozen)==p['authority'][str(frozen)],'Official graph snapshot changed')
 spec=importlib.util.spec_from_file_location('matformer.graphs',frozen)
 module=importlib.util.module_from_spec(spec);sys.modules['matformer.graphs']=module;spec.loader.exec_module(module)
 return T,p
def environment(T):
 import importlib.metadata
 result=dict(python=sys.version,versions={},cuda_build=T.version.cuda,tf32=dict(matmul=T.backends.cuda.matmul.allow_tf32,cudnn=T.backends.cudnn.allow_tf32),cudnn=dict(enabled=T.backends.cudnn.enabled,deterministic=T.backends.cudnn.deterministic,benchmark=T.backends.cudnn.benchmark),deterministic=dict(enabled=T.are_deterministic_algorithms_enabled(),warn_only=T.is_deterministic_algorithms_warn_only_enabled()),environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','CUBLAS_WORKSPACE_CONFIG','TMPDIR','TEMP','TMP','MPLCONFIGDIR','XDG_CACHE_HOME','TORCH_HOME','PYTHONDONTWRITEBYTECODE')},ipc_address_policy='Linux abstract AF_UNIX; all filesystem temp paths in Batch')
 for pkg in ('torch','torch-geometric','torch-scatter','torch-sparse','pytorch-ignite','numpy','jarvis-tools'):result['versions'][pkg]=importlib.metadata.version(pkg)
 return result

def verify_cuda_pid(T,batch):
 from gpu_guard import verify_context
 info=verify_context(T)
 write(pathlib.Path(batch)/'logs'/('GPU_PID_'+str(os.getpid())+'.json'),info,batch,True)
