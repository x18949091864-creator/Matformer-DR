"""One specified arm/seed only. No automatic Test or successor scheduling."""
import argparse,os,sys,time,traceback,signal,random,shutil
import numpy as np
import torch as T
from .common import *
from . import data,state,engine
from .best import BestKeeper
from .guard import install as install_output_guard
def main():
 p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--resume-from');p.add_argument('--gpu-uuid',required=True);a=p.parse_args()
 require(os.environ.get('BULK_EXPLICIT_APPROVAL') in ['TRAIN_MP_BULK_PORTABLE','RESUME_MP_BULK_PORTABLE'] and os.environ.get('BULK_GUARD_PARENT_PID')==str(os.getppid()),'Use the explicit manual entry and held parent guards')
 plan=load_plan(a.plan);cache=verify_plan(plan);run=within(a.run_dir);cfg=configuration(plan,a.arm,a.seed,cache);config_hash=stable(cfg)
 require(run.parent==ROOT/'runs' and read(run/'RUN_IDENTITY.json')['config_SHA256']==config_hash and read(run/'config.json')==cfg,'Worker config binding differs')
 install_output_guard(run)
 saved=state.validate_resume(run,a.resume_from,config_hash,a.arm,a.seed) if a.resume_from else None
 require(os.environ.get('CUDA_VISIBLE_DEVICES')==a.gpu_uuid,'Visibility changed')
 T.set_default_dtype(T.float32)
 require(T.cuda.is_available() and T.cuda.device_count()==1,'Expected one explicitly selected CUDA device')
 T.cuda.set_device(0)
 # Isolated synthetic launch health calculation, before resetting the official seed/model RNG.
 z=T.arange(64,device='cuda:0',dtype=T.float32).reshape(8,8).requires_grad_();q=(z@z).square().mean();q.backward();T.cuda.synchronize()
 require(bool(T.isfinite(q)) and bool(T.isfinite(z.grad).all()),'CUDA launch self-check failed')
 del z,q;T.cuda.empty_cache()
 from ignite.utils import manual_seed
 manual_seed(a.seed)
 # No Test partition is opened here.
 train_rows=data.records(cache,'train');val_rows=data.records(cache,'val')
 train_loader=data.loader(train_rows,'train');val_loader=data.loader(val_rows,'val')
 require(len(train_loader)==72 and len(val_loader)==6,'Official drop_last semantics changed')
 net=data.model(a.arm).to('cuda:0');require(sum(x.numel() for x in net.parameters())==cfg['parameters'],'Wrong model count')
 identity=dict(arm=a.arm,seed=a.seed,config_SHA256=config_hash,parameters=cfg['parameters'],schema='FORMAL_MP_BULK_PORTABLE_TRAINING')
 best=BestKeeper(run,saved.get('best') if saved else None)
 attempt=run/'attempts'/now();attempt.mkdir(parents=True)
 write(attempt/'RUNTIME_ENVIRONMENT.json',dict(GPU_UUID=a.gpu_uuid,visible_device='cuda:0',torch=T.__version__,CUDA=T.version.cuda,TF32=T.backends.cuda.matmul.allow_tf32,source_AMP=False,checkpoint_from=a.resume_from,CUDA_self_check='PASS',PID=os.getpid()))
 stop={'requested':False}
 def request(*_):stop['requested']=True
 signal.signal(signal.SIGTERM,request);signal.signal(signal.SIGINT,request)
 started=time.monotonic()
 def on_epoch(trainer,m,s):
  epoch=trainer.state.epoch
  require(m['training_examples']==4608 and m['optimizer_updates']==72 and m['global_step']==epoch*72,'Wrong official sample/update count')
  best.update(epoch,m['validation']['mae'],net.state_dict(),identity)
  full=dict(s,**identity,epoch=epoch,global_step=m['global_step'],training_elapsed_seconds=time.monotonic()-started+(saved.get('training_elapsed_seconds',0.) if saved else 0.))
  cp=state.commit(run,epoch,full,m,72,best.items)
  write(attempt/('epoch_'+str(epoch).zfill(3)+'.json'),dict(metrics=m,checkpoint=str(cp),SHA256=sha(cp),best=best.best()))
  print(json.dumps(dict(status='EPOCH_COMMITTED',**m,checkpoint=str(cp),best_validation=best.best())),flush=True)
  if stop['requested'] or (run/'STOP').exists():
   write(attempt/'STOPPED.json',dict(epoch=epoch,global_step=m['global_step'],checkpoint=str(cp),safe_epoch_boundary=True))
   trainer.terminate()
 trainer,opt,scheduler=engine.create(net,train_loader,val_loader,cfg,'cuda:0',data.prepare,on_epoch,resume=saved)
 from ignite.engine import Events
 if saved is None:
  @trainer.on(Events.STARTED)
  def initial(engine_object):
   d=run/'initial';d.mkdir()
   initial_state=dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),trainer=trainer.state_dict(),engine_seed=int(engine_object.state.seed),rng=state.rng(),epoch=0,global_step=0,best=[],**identity)
   state.save_new(d/'state.pt',initial_state);write(d/'COMMIT.json',dict(state_SHA256=sha(d/'state.pt'),epoch=0,global_step=0,config_SHA256=config_hash))
 try:
  trainer.run(train_loader,max_epochs=500)
  if trainer.state.epoch==500 and trainer.state.iteration==36000:
   cp=run/'checkpoints/epoch_500/state.pt'
   state.validate_resume(run,cp,config_hash,a.arm,a.seed)
   write(run/'TRAINING_COMPLETE.json',dict(status='TRAINING_COMPLETE',epoch=500,global_step=36000,checkpoint=str(cp),SHA256=sha(cp),parameters=cfg['parameters'],config_SHA256=config_hash,best_validation=best.best(),Test_executed=False))
   print('TRAINING_COMPLETE_NO_AUTOMATIC_TEST_OR_NEXT_TASK',flush=True)
 except BaseException:
  write(attempt/'FAILURE.json',dict(status='FAILED_NO_RETRY',traceback=traceback.format_exc(),epoch=trainer.state.epoch,step=trainer.state.iteration,partial_epoch_not_committed=True))
  raise
if __name__=='__main__':main()
