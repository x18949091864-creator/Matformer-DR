"""New scoped guard supports dir_fd cleanup without weakening containment."""
import os,sys
from pathlib import Path
from .common import require,within,ROOT
def install(run):
 run=within(run);temp=Path(os.environ['TMPDIR']).resolve()
 require(temp.parent==Path('/tmp') and temp.name.startswith('mp_core_v1_') and temp.is_dir() and temp.stat().st_uid==os.getuid() and (temp.stat().st_mode&0o777)==0o700,'Bad protected temp root')
 def resolve(path,fd=None):
  if isinstance(path,int):return Path(os.readlink('/proc/self/fd/'+str(path))).resolve()
  p=Path(os.fsdecode(path))
  if not p.is_absolute() and fd not in [None,-1]:p=Path(os.readlink('/proc/self/fd/'+str(fd)))/p
  return p.resolve()
 def allowed(path,fd=None):
  q=resolve(path,fd)
  return q==run or run in q.parents or q==temp or temp in q.parents
 def hook(event,args):
  if event=='open':
   path,mode,flags=args
   if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
    require(allowed(path) or str(path)=='/dev/null','Forbidden output '+str(path))
  elif event in ['os.mkdir','os.remove','os.rmdir']:
   fd=args[2] if event=='os.mkdir' else args[1]
   require(allowed(args[0],fd),'Forbidden mutation '+str(args[0]))
  elif event in ['os.rename','os.link']:
   require(allowed(args[0],args[2]) and allowed(args[1],args[3]),'Forbidden move/link')
  elif event=='os.symlink':
   require(allowed(args[1],args[2]) and allowed(args[0]),'Forbidden symlink')
  elif event=='os.truncate':require(allowed(args[0]),'Forbidden truncate')
 sys.addaudithook(hook)
