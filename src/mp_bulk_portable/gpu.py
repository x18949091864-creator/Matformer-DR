"""Explicit target-only prelaunch checks. No device selection, waiting, retries or global polling."""
import os,subprocess,fcntl,re,json,contextlib
from pathlib import Path
from .common import *
@contextlib.contextmanager
def selected_device(index,uuid):
 require(isinstance(index,int) and index>=0 and re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',uuid),'Explicit GPU index and UUID required')
 directory=ROOT/'gpu_locks';directory.mkdir(exist_ok=True)
 paths=[directory/(uuid+'.lock')]
 shared=os.environ.get('MATFORMER_SHARED_GPU_LOCK')
 if shared:
  path=Path(shared).resolve()
  require(path.is_file(),'Specified shared GPU lock is missing')
  paths.append(path)
 handles=[]
 try:
  for p in paths:
   f=p.open('a+' if p.parent==directory else 'rb')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BaseException:f.close();raise
   handles.append(f)
  info=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=index,uuid,pci.bus_id,name,memory.free,driver_version','--format=csv,noheader'],text=True,timeout=15).strip()
  fields=[x.strip() for x in info.split(',')];require(fields[:2]==[str(index),uuid],'Explicit physical index/UUID differ')
  busy=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=15).strip();require(not busy,'Selected GPU occupied; no wait/queue/switch')
  r=subprocess.run(['journalctl','-k','-b','-o','json','--show-cursor','--no-pager'],capture_output=True,text=True,timeout=20)
  require(r.returncode==0,'Cannot verify selected GPU kernel health')
  bus=fields[2].replace('00000000:','0000:').split('.')[0].lower()
  warnings=[];fatal=[]
  for line in r.stdout.splitlines():
   if not line.startswith('{'):continue
   x=json.loads(line);msg=str(x.get('MESSAGE',''))
   if 'api mismatch' in msg.lower():warnings.append(x)
   if re.search(r'NVRM.*Xid|GPU has fallen off the bus',msg,re.I) and (bus in msg.lower() or 'PCI:' not in msg):fatal.append(x)
  require(not fatal,'Selected GPU has current-boot Xid/bus loss; stop for manual action')
  yield dict(info=info,explicit_index=index,explicit_UUID=uuid,locks=[str(p) for p in paths],old_API_warnings=warnings,other_processes_terminated=False,periodic_global_nvidia_smi=False)
 finally:
  for f in reversed(handles):f.close()
