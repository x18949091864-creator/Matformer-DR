"""Exact upstream Ignite top5 priority/tie policy; only new-run owned files can retire."""
from .common import *
from .state import save_new,load
class BestKeeper:
 def __init__(self,run,items=None):
  self.run=within(run);self.items=list(items or [])
  for x in self.items:require(sha(x['path'])==x['SHA256'],'Best checkpoint changed')
 def update(self,epoch,mae,model_state,identity):
  score=-float(mae)
  if len(self.items)>=5 and score<=self.items[0]['score']:return
  path=self.run/'best'/('model_epoch_'+str(epoch).zfill(3)+'_'+now()+'.pt');path.parent.mkdir(exist_ok=True)
  save_new(path,dict(model=model_state,epoch=epoch,validation_MAE=float(mae),**identity))
  if len(self.items)>=5:
   old=self.items.pop(0);p=Path(old['path']);require(self.run in p.resolve().parents,'Cannot retire external checkpoint')
   write(p.with_suffix('.retired.json'),dict(SHA256=sha(p),replaced_by_epoch=epoch,reason='Original top5best retention'))
   p.unlink()
  self.items.append(dict(epoch=epoch,score=score,MAE=float(mae),path=str(path),SHA256=sha(path)));self.items.sort(key=lambda x:x['score'])
 def best(self):return self.items[-1] if self.items else None
