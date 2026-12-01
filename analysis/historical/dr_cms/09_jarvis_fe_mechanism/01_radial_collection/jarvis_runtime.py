"""Accepted CPU/CUDA I/O guards and scoped codegen, rebound only to new stage09."""
import os,sys,hashlib,tempfile,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def runtime(seed,cpu,work):
 """Confine generated caches/code to this independent version, never old sources."""
 work=Path(work);work.mkdir(parents=True,exist_ok=True)
 os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
 if cpu:os.environ['CUDA_VISIBLE_DEVICES']='-1'
 for k in ['XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH','XDG_CONFIG_HOME']:
  d=work/k.lower();d.mkdir(exist_ok=True);os.environ[k]=str(d)
 # No multiprocessing/DataLoader is used. Temporary modules remain within this new version.
 tmp=work/'tmp';tmp.mkdir(exist_ok=True);tempfile.tempdir=str(tmp)
 for k in ['TMPDIR','TEMP','TMP']:os.environ[k]=str(tmp)
 def io_guard(event,args):
  paths=[]
  if event=='open'and not isinstance(args[0],int):
   flags=args[2];mode=args[1]
   if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)or isinstance(mode,str)and any(t in mode for t in 'wax+'):paths=[args[0]]
  elif event in ['os.mkdir','os.remove','os.rmdir','os.rename','os.chmod','os.truncate','os.link','os.symlink']:
   need(event!='os.symlink','No symlink creation');paths=args[:2]if event in ['os.rename','os.link']else args[:1]
  for value in paths:
   if isinstance(value,(str,bytes,os.PathLike)):
    q=Path(os.fsdecode(value)).resolve();need(q==HERE or HERE in q.parents or str(q)=='/dev/null','Historical/outside write blocked: '+str(q))
  if cpu and event=='subprocess.Popen':
   cmd=args[1];need(isinstance(cmd,(list,tuple))and cmd and Path(cmd[0]).name in ['fc-list','fc-match'],'CPU preflight cannot query GPU or launch tasks')
 sys.addaudithook(io_guard)
 if cpu:
  def profile(frame,event,arg):
   if event=='call'and '/torch/cuda/'in frame.f_code.co_filename.replace('\\','/')and frame.f_code.co_name in ['init','_lazy_init','is_available','device_count','manual_seed','manual_seed_all','synchronize','get_device_properties','current_device','get_device_name','set_device','mem_get_info']:
    raise RuntimeError('CUDA operation blocked before execution during --check')
   if event=='c_call'and getattr(arg,'__name__','').startswith('_cuda_')and 'getCompiledVersion'not in getattr(arg,'__name__',''):raise RuntimeError('Native CUDA call blocked during --check')
  sys.setprofile(profile)
 import torch as T
 T.set_num_threads(1);T.set_default_dtype(T.float32)
 if cpu:
  T.cuda.is_available=lambda:False;T.cuda.device_count=lambda:0
  def forbidden(*a,**k):raise RuntimeError('GPU access forbidden in CPU preflight')
  for name in ['init','_lazy_init','manual_seed','manual_seed_all','synchronize','set_device','get_device_properties','get_device_name','current_device','mem_get_info']:
   setattr(T.cuda,name,forbidden)
  T.manual_seed=lambda s:T.random.default_generator.manual_seed(int(s))
 T.random.default_generator.manual_seed(seed)
 # Avoid writes by PyG code generation into frozen generated source directories.
 import torch_geometric.nn.conv.message_passing as mp
 from jinja2 import Environment,FileSystemLoader
 generated=work/'generated';generated.mkdir(exist_ok=True)
 def from_template(module_name,template_path,tmp_dirname,**kwargs):
  text=Environment(loader=FileSystemLoader(str(Path(template_path).parent))).get_template(Path(template_path).name).render(**kwargs)
  h=hashlib.sha256(text.encode()).hexdigest();q=generated/(module_name.replace('.','_')+'_'+h[:16]+'.py')
  if not q.exists():q.write_text(text)
  need(sha(q)==h,'Generated propagation source changed')
  if module_name in sys.modules:return sys.modules[module_name]
  spec=importlib.util.spec_from_file_location(module_name,q);mod=importlib.util.module_from_spec(spec);sys.modules[module_name]=mod;spec.loader.exec_module(mod);return mod
 mp.module_from_template=from_template
 return T

def model_digest(model):
 h=hashlib.sha256()
 for name,t in model.state_dict().items():h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
