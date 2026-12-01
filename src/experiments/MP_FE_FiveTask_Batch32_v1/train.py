"""Official MP non-deterministic Ignite training flow with durable epoch recovery."""
import pathlib,random,time,json
import numpy as np
from common import *
def seed_all(seed,device):
 import torch as T
 random.seed(seed);np.random.seed(seed);T.random.default_generator.manual_seed(seed)
 if str(device).startswith('cuda'):T.cuda.manual_seed_all(seed)
def configuration(p,j,epochs,steps,fixture):
 return dict(job=j,effective_training_seed=j['seed'],shared=p['task_configs'][j['task']],model_config=p['model_config'],epochs=epochs,steps_per_epoch=steps,fixture=fixture,execution=dict(physical_batch_size=32,gradient_accumulation_steps=1,effective_batch_size=32),normalization=p['normalization'][j['task']],source_hashes={**p['authority'],**(p.get('code_hashes') or code_hashes())},split_identity=p['split_source_hashes'][j['task']],normalization_file_sha256=p['normalization_hashes'][str(pathlib.Path(p['batch_dir'])/'normalization'/f"{j['task']}.json")],AMP=False,trainer_deterministic=True,gradient_accumulation_steps=1)
def optimizer(model,p):
 import torch as T
 decay=[];no=[]
 for n,v in model.named_parameters():(no if any(s in n for s in ['bias','bn','norm']) else decay).append(v)
 return T.optim.AdamW([dict(params=decay),dict(params=no,weight_decay=0)],lr=p['shared_config']['learning_rate'],weight_decay=p['shared_config']['weight_decay'])
def run(p,j,directory,device='cpu',fixture=None,epochs=500,resume=False,pause=None,fault_after_step=None):
 import torch as T
 from ignite.engine import create_supervised_trainer,create_supervised_evaluator,Events
 from ignite.metrics import Loss,MeanAbsoluteError
 from engine_state import pack_engine,unpack_engine
 from models import make
 from data import loader,read_records,phase
 from checkpoint import save,load
 from ppaic_s1_pilot.resume_state import capture_rng,restore_rng,pack_scheduler,restore_scheduler
 need((fixture is not None and device=='cpu' and epochs==4) or (fixture is None and device=='cuda:0' and epochs==500),'Unapproved training invocation')
 phase('train');b=pathlib.Path(p['batch_dir']);directory=inside(directory,b);directory.mkdir(parents=True,exist_ok=True)
 records=fixture if fixture is not None else dict(train=read_records(p,j['task'],'train'),validation=read_records(p,j['task'],'validation'))
 norm=p['normalization'][j['task']]
 train_loader=loader(records['train'],p,norm,'train',fixture is not None);val_loader=loader(records['validation'],p,norm,'validation',fixture is not None)
 steps=len(train_loader);need(steps==4 if fixture is not None else steps==1875,'Unexpected optimizer steps per epoch')
 seed_all(j['seed'],device);model=make(j['model'],p['model_config'],j['seed']).to(device)
 opt=optimizer(model,p);sch=T.optim.lr_scheduler.OneCycleLR(opt,max_lr=p['shared_config']['learning_rate'],epochs=epochs,steps_per_epoch=steps,pct_start=.3)
 criterion=T.nn.MSELoss()
 def prepare(batch,device=None,non_blocking=False):return batch[0].to(device),batch[1].to(device)
 trainer=create_supervised_trainer(model,opt,criterion,prepare_batch=prepare,device=device,deterministic=True,gradient_accumulation_steps=1)
 metrics=lambda:{'loss':Loss(criterion),'mae':MeanAbsoluteError()*norm['std'],'neg_mae':-1.*MeanAbsoluteError()*norm['std']}
 val=create_supervised_evaluator(model,metrics=metrics(),prepare_batch=prepare,device=device)
 te=create_supervised_evaluator(model,metrics=metrics(),prepare_batch=prepare,device=device)
 cfg=configuration(p,j,epochs,steps,fixture is not None);compat=T.Generator().manual_seed(j['seed'])
 history=[];best=float('inf');best_epoch=0;restored=None
 if resume:
  restored=load(directory,cfg,p);model.load_state_dict(restored['model_state_dict'],strict=True);opt.load_state_dict(restored['optimizer_state_dict']);restore_scheduler(sch,restored['scheduler_state_dict'])
  trainer.load_state_dict(unpack_engine(restored['engine']));restore_rng(restored['rng'],compat,T.device(device))
  need(T.equal(T.get_rng_state(),restored['dataloader_generator']['state']),'Default DataLoader RNG mismatch')
  history=restored['history'];best=restored['best_metric'];best_epoch=restored['best_epoch']
  @trainer.on(Events.STARTED)
  def restore_engine_seed_after_official_init(e):
   # Official _init_run draws a new seed; an epoch resume must reuse the
   # persisted original run's seed offset before _setup_engine samples.
   e.state.seed=restored['engine_seed']
   restore_rng(restored['rng'],compat,T.device(device))

 elif (directory/'last.pt').exists():raise RuntimeError('Existing checkpoint requires explicit resume')
 if restored and restored['epoch']==epochs:
  write(directory/'TRAINING_COMPLETE.json',dict(job=j,epoch=epochs,sha256=sha(directory/'last.pt'),config_sha256=digest(cfg),recovered_without_retraining=True),b);return restored
 def publish_progress(status,epoch,step):
  globalstate=read(b/'training_state.json')
  globalstate.update(status=status,current_job=j,current_job_id=job_id(j),pid=__import__('os').getpid(),epoch=epoch,global_step=step,updated=now())
  write(b/'training_state.json',globalstate,b)
 if fixture is None:publish_progress('TRAINING_INITIALIZED',0,0 if restored is None else restored['global_step'])
 work={}
 @trainer.on(Events.EPOCH_STARTED)
 def start(e):
  work.clear();work.update(order=[],loss=[],lr_trace=[],started=time.monotonic())
  if fixture is None:publish_progress('TRAINING',e.state.epoch,e.state.iteration)
 @trainer.on(Events.ITERATION_COMPLETED)
 def step(e):
  from finite_check import check
  check(T,model,e.state.output,p.get('runtime_optimization','baseline'))
  work['order'] += [x['raw_pos'] for x in e.state.batch[2]];work['loss'].append(float(e.state.output));sch.step()
  if fixture is not None:work['lr_trace'].append([g['lr'] for g in opt.param_groups])
  if fixture is None and (e.state.iteration==1 or e.state.iteration%50==0):publish_progress('TRAINING',e.state.epoch,e.state.iteration)
  if fault_after_step==e.state.iteration:
   need(fixture is not None,'Fault injection forbidden for formal training')
   write(directory/'READY_FOR_FORCED_TERMINATION.json',dict(iteration=e.state.iteration,epoch=e.state.epoch,pid=__import__('os').getpid()),b)
   while True:time.sleep(.2)

 @trainer.on(Events.EPOCH_COMPLETED)
 def commit(e):
  nonlocal best,best_epoch,history
  val.run(val_loader)
  vm={k:float(v) for k,v in val.state.metrics.items()};vm['rmse']=float(np.sqrt(vm['loss'])*norm['std']);epoch=e.state.epoch
  periodic=None
  if epoch%20==0:te.run(train_loader);periodic={k:float(v) for k,v in te.state.metrics.items()}
  need(e.state.iteration==epoch*steps and sch.last_epoch==e.state.iteration,'Incomplete epoch/scheduler')
  need(all(np.isfinite(v) for v in vm.values()),'Nonfinite validation')
  if vm['mae']<best:best=vm['mae'];best_epoch=epoch
  history=history+[dict(epoch=epoch,global_step=e.state.iteration,validation=vm,train_loss=float(np.mean(work['loss'])),order_sha256=digest(work['order']),periodic_train_evaluation=periodic,seconds=time.monotonic()-work['started'],learning_rates=[g['lr'] for g in opt.param_groups],fixture_step_learning_rates=work['lr_trace'] if fixture is not None else None,GPU_memory={} if fixture is not None else dict(peak_allocated_bytes=T.cuda.max_memory_allocated(),reserved_bytes=T.cuda.memory_reserved(),physical_uuid=GPU))]
  state=dict(schema='MP_FE_TRUE_BATCH32_EPOCH_V1',job=j,epoch=epoch,global_step=e.state.iteration,model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),scheduler_state_dict=pack_scheduler(sch),engine=pack_engine(trainer),engine_seed=int(trainer.state.seed),rng=capture_rng(compat,T.device(device)),dataloader_generator=dict(kind='effective_global_default_CPU_generator_original_RandomSampler',state=T.get_rng_state()),best_metric=best,best_epoch=best_epoch,config=cfg,config_sha256=digest(cfg),normalization=norm,split_identity=cfg['split_identity'],source_hashes=cfg['source_hashes'],AMP_scaler=None,history=history)
  h=save(directory,state,p);write(directory/'metrics.json',history,b);print(json.dumps(history[-1]),flush=True)
  if fixture is None:
   globalstate=read(b/'training_state.json');globalstate.update(status='TRAINING',current_job=j,epoch=epoch,global_step=e.state.iteration,updated=now());globalstate['jobs'][job_id(j)]=dict(epoch=epoch,sha256=h,status='TRAINED' if epoch==epochs else 'TRAINING');write(b/'training_state.json',globalstate,b)
  if pause==epoch:
   need(fixture is not None,'Formal pause unsupported except interruption');trainer.terminate()
 trainer.run(train_loader,max_epochs=epochs)
 # Close workers explicitly before returning serial ownership.
 for engine in [trainer,val,te]:
  it=getattr(engine,'_dataloader_iter',None)
  if hasattr(it,'_shutdown_workers'):it._shutdown_workers()
 state=load(directory,cfg,p)
 if state['epoch']==epochs:write(directory/'TRAINING_COMPLETE.json',dict(job=j,epoch=epochs,sha256=sha(directory/'last.pt'),config_sha256=digest(cfg)),b)
 return state
def main():
 import argparse,os,fcntl
 a=argparse.ArgumentParser();a.add_argument('--batch',required=True);a.add_argument('--job',type=int,required=True);a.add_argument('--resume',action='store_true');a.add_argument('--lock-fd',type=int,required=True);x=a.parse_args()
 p=protocol(x.batch);need(os.fstat(x.lock_fd).st_ino==os.stat(LOCK).st_ino,'GPU lock missing');fcntl.flock(x.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 from gpu_guard import boundary
 boundary()
 from runtime_env import bootstrap,verify_cuda_pid
 T,p=bootstrap(x.batch,cpu=False,stage='train');verify_cuda_pid(T,x.batch)
 run(p,p['jobs'][x.job],pathlib.Path(x.batch)/'checkpoints'/job_id(p['jobs'][x.job]),device='cuda:0',resume=x.resume)
if __name__=='__main__':main()
