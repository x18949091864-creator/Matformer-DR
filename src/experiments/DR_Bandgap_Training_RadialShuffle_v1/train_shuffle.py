"""Original Ignite/AdamW/OneCycle flow, with only exclusive DR radial masking changed."""
import gzip,hashlib,json,math,os,pathlib,time
from audit_utils import *
from config_interface import source_files
from checkpoint_manager import save as save_state,load as load_state
def model_digest(model):
 h=hashlib.sha256()
 for name,t in model.state_dict().items():h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def configuration(p,seed,device,epochs,steps,fixture):
 original=p['original_protocols'][str(seed)]
 return dict(seed=seed,epochs=epochs,steps_per_epoch=steps,total_steps=epochs*steps,dr_radial_shuffle=True,device=device,fixture=fixture,normalization=p['normalization'],normalization_identity=digest(p['normalization']),split_identity=original['split_sha256'],source_hashes={**p['authority_sha256'],**(p.get('code_sha256') or source_files())},original_protocol_sha256=digest(original),original_baseline_config=original['original_baseline_config'],sampler=p['sampler'],amp=False,shuffle_configuration=__import__('shuffle_module').SHUFFLE_CONFIG)
def train(p,seed,directory,device='cuda:0',fixture_data=None,epochs=300,pause=None,resume=False):
 import torch as T,ignite.utils
 from ignite.engine import Events
 from ppaic_s1_pilot.resume_state import capture_rng,restore_rng,pack_scheduler,restore_scheduler
 from bgopt3.engine_state import pack_engine,unpack_engine
 from bgopt3.flow import loader,create_flow,train_evaluation_due
 from shuffle_module import DRShuffle
 from data_access import prepared
 batch=pathlib.Path(p['batch_dir']);directory=inside(directory,batch);directory.mkdir(parents=True,exist_ok=True)
 fixture=fixture_data is not None
 need((fixture and device=='cpu' and epochs in (4,21)) or (not fixture and epochs==300 and device=='cuda:0'),'Unapproved training plan')
 splits=fixture_data if fixture else prepared(p,T);cfg=p['original_protocols'][str(seed)]['original_baseline_config']
 need(len(splits['train'])==(128 if fixture else 44578) and len(splits['validation'])==(68 if fixture else 5572),'Unexpected train/Val counts')
 ignite.utils.manual_seed(seed)
 model=DRShuffle(cfg['model'],seed,dr_radial_shuffle=True);initial_hash=model_digest(model)
 if not fixture:
  original=p['original_protocols'][str(seed)]
  need(initial_hash==original['initial_model_sha256'],'DR initial weights/RNG differ from original seed')
  need({n:[list(t.shape),str(t.dtype)] for n,t in model.state_dict().items()}==original['model_state_spec'],'Original model structure/buffers changed')
 model.to(device)
 decay=[];no_decay=[];names=[[],[]]
 for name,param in model.named_parameters():
  k=int(any(s in name for s in ('bias','bn','norm')));(no_decay if k else decay).append(param);names[k].append(name)
 opt=T.optim.AdamW([{'params':decay},{'params':no_decay,'weight_decay':0}],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
 train_loader=loader(splits['train'],'train');val_loader=loader(splits['validation'],'validation')
 steps=len(train_loader);sch=T.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['learning_rate'],epochs=epochs,steps_per_epoch=steps,pct_start=.3)
 criterion=T.nn.MSELoss();trainer,evaluator,train_eval=create_flow(model,opt,criterion,p['normalization']['std'],device)
 probe=T.Generator();probe.set_state(T.get_rng_state());engine_seed=int(T.randint(0,int(1e9),(1,),generator=probe).item())
 compatibility_generator=T.Generator().manual_seed(seed) # Same record as original, never a sampler input.
 config=configuration(p,seed,device,epochs,steps,fixture)
 if not fixture:
  original=p['original_protocols'][str(seed)]
  need(steps==696 and engine_seed==original['engine_seed'] and names==original['optimizer_parameter_names'],'Original optimizer/order/RNG setup differs')
  need(json.loads(json.dumps(opt.state_dict()['param_groups']))==original['optimizer_initial_groups'],'Original optimizer groups/options differ')
  need(pack_scheduler(sch)==original['scheduler_initial_state'],'Original OneCycle initialization differs')
 resumed=None;history=[];best=float('inf');best_epoch=0
 if resume:
  resumed=load_state(directory,config,batch,completed_allowed=True);model.load_state_dict(resumed['model_state_dict'],strict=True);opt.load_state_dict(resumed['optimizer_state_dict']);restore_scheduler(sch,resumed['scheduler_state_dict'])
  trainer.load_state_dict(unpack_engine(resumed['engine']));restore_rng(resumed['rng'],compatibility_generator,T.device(device))
  need(T.equal(T.get_rng_state(),resumed['dataloader_generator_state']['state']),'Effective DataLoader generator state differs')
  model.shuffle_rng.set_state(resumed['shuffle_rng_state'])
  history=resumed['history'];best=resumed['best_validation_metric'];best_epoch=resumed['best_epoch']
  write(directory/('RESUME_'+str(time.time_ns())+'.json'),dict(from_epoch=resumed['current_epoch'],next_epoch=resumed['current_epoch']+1,checkpoint_sha256=sha(directory/'last.pt'),timestamp=now()),batch,True)
 elif (directory/'last.pt').exists():raise RuntimeError('Existing checkpoint: explicit resume required')
 write(directory/'effective_config.json',config,batch)
 if resumed and resumed['current_epoch']==epochs:
  write(directory/'TRAINING_COMPLETE.json',dict(seed=seed,epochs=epochs,global_step=resumed['global_step'],dr_radial_shuffle=True,checkpoint=str(directory/'last.pt'),checkpoint_sha256=sha(directory/'last.pt'),config_hash=digest(config),test_selection='FINAL_EPOCH_ONLY',timestamp=now(),recovered_final_epoch_without_retraining=True),batch)
  print('RECOVERED_COMPLETED_SEED_WITHOUT_TRAINING '+str(seed),flush=True);return config
 @trainer.on(Events.STARTED)
 def offset(engine):
  if resumed:
   engine.state.seed=resumed['engine_seed'];restore_rng(resumed['rng'],compatibility_generator,T.device(device))
  need(engine.state.seed==engine_seed,'Ignite engine seed mismatch')
 trainer.add_event_handler(Events.ITERATION_COMPLETED,lambda e:sch.step())
 working={};pred_count=[0]
 @trainer.on(Events.EPOCH_STARTED)
 def epoch_start(engine):
  need(model.dr_radial_shuffle is True,'Mask disabled');working.clear();working.update(order=[],positions=[],lr=[],loss=0.,count=0,radial=0.,started=time.monotonic())
 @trainer.on(Events.ITERATION_STARTED)
 def iteration_start(engine):working['lr'].append([g['lr'] for g in opt.param_groups])
 @trainer.on(Events.ITERATION_COMPLETED)
 def iteration_done(engine):
  items=engine.state.batch[2];working['order'] += [r['index'] for r in items];working['positions'] += [r['raw_pos'] for r in items]
  working['count']+=len(items);working['loss']+=float(engine.state.output)*len(items)
  need(math.isfinite(float(engine.state.output)) and all(v.grad is None or T.isfinite(v.grad).all().item() for v in model.parameters()),'Nonfinite update; epoch not committed')
  radial=[l.geometry_residual[0].weight.grad[:,256:384] for l in model.backbone.att_layers]
  need(all(g is not None for g in radial),'Residual branch detached')
  maximum=max(float(g.abs().max()) for g in radial);need(math.isfinite(maximum),'Nonfinite Shuffle radial gradient')
  working['radial']=max(working['radial'],maximum)
 @evaluator.on(Events.STARTED)
 def val_start(engine):pred_count[0]=0;need(model.dr_radial_shuffle is True,'Validation Mask disabled')
 @evaluator.on(Events.ITERATION_COMPLETED)
 def val_row_count(engine):pred_count[0]+=len(engine.state.batch[2])
 @trainer.on(Events.EPOCH_COMPLETED)
 def epoch_done(engine):
  nonlocal history,best,best_epoch
  epoch=engine.state.epoch;evaluator.run(val_loader)
  vm=evaluator.state.metrics;expected=(len(splits['validation'])//64)*64;need(pred_count[0]==expected,'Original validation drop_last count differs')
  std=p['normalization']['std'];validation=dict(mae_eV=float(vm['mae']),rmse_eV=float(vm['loss'])**.5*std,loss_normalized=float(vm['loss']))
  periodic=None
  if train_evaluation_due(epoch):train_eval.run(train_loader);periodic={k:float(v) for k,v in train_eval.state.metrics.items()}
  need(engine.state.iteration==epoch*steps and sch.last_epoch==engine.state.iteration,'Incomplete scheduler/optimizer epoch')
  if validation['mae_eV']<best:best=validation['mae_eV'];best_epoch=epoch
  record=dict(epoch=epoch,global_step=engine.state.iteration,validation=validation,train_normalized_mse=working['loss']/working['count'],trained_records=working['count'],validation_records=pred_count[0],scheduler_calls=steps,shuffle_order_sha256=digest(working['order']),shuffle_raw_pos_sha256=digest(working['positions']),lr_schedule_sha256=digest(working['lr']),gradient_audit=dict(radial_data_gradient_max=working['radial'],steps_checked=steps),periodic_train_evaluation=periodic,engine_seed=engine.state.seed,seconds=time.monotonic()-working['started'])
  history=history+[record]
  rng=capture_rng(compatibility_generator,T.device(device))
  state=dict(schema='DR_TRAIN_SHUFFLE_FULL_EPOCH_STATE_V1',model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),scheduler_state_dict=pack_scheduler(sch),current_epoch=epoch,global_step=engine.state.iteration,best_validation_metric=best,best_epoch=best_epoch,rng=rng,dataloader_generator_state=dict(kind='actual_default_torch_cpu_generator_used_by_original_RandomSampler_generator_None',state=T.get_rng_state(),sampler='Ignite.ReproducibleBatchSampler',engine_seed=engine.state.seed),engine=pack_engine(trainer),engine_seed=engine.state.seed,configuration=config,configuration_sha256=digest(config),seed=seed,dr_radial_shuffle=True,split_identity=config['split_identity'],normalization_identity=config['normalization_identity'],source_hashes=config['source_hashes'],created=now(),amp_grad_scaler_state=None,history=history,initial_model_sha256=initial_hash)
  from shuffle_module import SHUFFLE_CONFIG
  state.update(shuffle_rng_state=model.shuffle_rng.get_state(),shuffle_configuration=SHUFFLE_CONFIG)
  cp_sha=save_state(directory,state,batch)
  order_path=directory/'orders';order_path.mkdir(exist_ok=True)
  # Immutable per-attempt lightweight order/LR audit; interrupted files are retained.
  name=order_path/('epoch_%03d_'%epoch+str(time.time_ns())+'.json.gz')
  with gzip.open(name,'wt') as f:json.dump(dict(order=working['order'],raw_pos=working['positions'],lr=working['lr']),f)
  write(directory/'metrics.json',history,batch)
  write(directory/'training_state.json',dict(status='TRAINED' if epoch==epochs else 'RUNNING',completed_epoch=epoch,global_step=engine.state.iteration,sha256=cp_sha,best_epoch=best_epoch,best_validation_metric=best,config_hash=digest(config)),batch)
  if not fixture:
   overall=read(batch/'training_state.json');overall.update(status='TRAINING',active_seed=seed,current_epoch=epoch,global_step=engine.state.iteration,updated=now());overall.setdefault('seeds',{})[str(seed)]=dict(status='TRAINED' if epoch==epochs else 'RUNNING',epoch=epoch,checkpoint_sha256=cp_sha);write(batch/'training_state.json',overall,batch)
  print(json.dumps(record),flush=True)
  if pause==epoch:need(fixture,'Formal interruption only through process termination');trainer.terminate()
 trainer.run(train_loader,max_epochs=epochs)
 for engine in (trainer,evaluator,train_eval):
  iterator=getattr(engine,'_dataloader_iter',None)
  if hasattr(iterator,'_shutdown_workers'):iterator._shutdown_workers()
 if trainer.state.epoch==epochs:
  verified=load_state(directory,config,batch,completed_allowed=True)
  write(directory/'TRAINING_COMPLETE.json',dict(seed=seed,epochs=epochs,global_step=verified['global_step'],dr_radial_shuffle=True,checkpoint=str(directory/'last.pt'),checkpoint_sha256=sha(directory/'last.pt'),config_hash=digest(config),test_selection='FINAL_EPOCH_ONLY',timestamp=now()),batch)
 return config
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);ap.add_argument('--seed',type=int,choices=SEEDS,required=True);ap.add_argument('--lock-fd',type=int,required=True);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
 from config_interface import read_protocol
 p=read_protocol(a.batch)
 import fcntl
 need(os.fstat(a.lock_fd).st_ino==os.stat(LOCK).st_ino,'Shared GPU lock missing');fcntl.flock(a.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 from orchestrate import gpu_check
 gpu_check()
 from runtime_env import bootstrap,environment,verify_cuda_pid
 T,p=bootstrap(a.batch,cpu=False,stage='train');need(T.cuda.is_available() and T.cuda.device_count()==1,'Only mapped GPU1');verify_cuda_pid(T,a.batch)
 from data_access import set_phase,install_flow_guard
 set_phase('train');install_flow_guard()
 write(pathlib.Path(a.batch)/'logs'/('seed_'+str(a.seed))/'RUNTIME_ENVIRONMENT.json',environment(T),a.batch)
 train(p,a.seed,pathlib.Path(a.batch)/'checkpoints'/('seed_'+str(a.seed)),resume=a.resume)
if __name__=='__main__':main()
