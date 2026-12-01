"""Durable full-state canonical checkpoints. No deletion or silent fallback."""
import os,pathlib,uuid
from audit_utils import *
def config_hash(config):return digest(config)
def save(directory,state,batch):
 import torch
 need(all(torch.isfinite(t).all().item() for t in state['model_state_dict'].values()),'Nonfinite model state')
 need(all(torch.isfinite(t).all().item() for values in state['optimizer_state_dict']['state'].values() for t in values.values() if isinstance(t,torch.Tensor)),'Nonfinite optimizer state')
 d=inside(directory,batch);d.mkdir(parents=True,exist_ok=True);receipts=d/'receipts';receipts.mkdir(exist_ok=True)
 epoch=state['current_epoch'];token=uuid.uuid4().hex;tmp=d/('.epoch_%03d_'%epoch+token+'.tmp.pt')
 with tmp.open('xb') as stream:torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
 h=sha(tmp);receipt=dict(epoch=epoch,sha256=h,config_hash=state['configuration_sha256'],seed=state['seed'],mask=True,created=state['created'],temporary_name=tmp.name)
 # Receipt first, canonical last publication is the commit point.
 write(receipts/('epoch_%03d_'%epoch+token+'.json'),receipt,batch,True)
 os.replace(tmp,d/'last.pt');fsync_dir(d)
 if state['best_epoch']==epoch:
  besttmp=d/('.best_'+token+'.tmp.pt');os.link(d/'last.pt',besttmp);os.replace(besttmp,d/'best_val.pt');fsync_dir(d)
 write(d/'training_state.json',dict(status='TRAINED' if epoch==state['configuration']['epochs'] else 'RUNNING',completed_epoch=epoch,global_step=state['global_step'],checkpoint=str(d/'last.pt'),sha256=h,best_epoch=state['best_epoch'],best_validation_metric=state['best_validation_metric'],config_hash=state['configuration_sha256']),batch)
 return h
def load(directory,config,batch,completed_allowed=False):
 import torch
 d=inside(directory,batch);cp=d/'last.pt';need(cp.is_file(),'No complete last.pt; refusing implicit restart')
 h=sha(cp);receipts=[read(q) for q in (d/'receipts').glob('*.json')]
 matching=[r for r in receipts if r['sha256']==h];need(len(matching)==1,'Checkpoint corrupt/uncommitted: preserve file and stop')
 state=torch.load(cp,map_location='cpu',weights_only=True)
 for key in ('model_state_dict','optimizer_state_dict','scheduler_state_dict','current_epoch','global_step','best_validation_metric','best_epoch','rng','dataloader_generator_state','engine','configuration','configuration_sha256','seed','dr_radial_shuffle','split_identity','normalization_identity','source_hashes','created','amp_grad_scaler_state','shuffle_rng_state','shuffle_configuration'):need(key in state,'Incomplete checkpoint field: '+key)
 need(state['shuffle_configuration']==config['shuffle_configuration'],'Shuffle configuration differs')
 need(state['configuration']==config and state['configuration_sha256']==digest(config),'Resume configuration differs')
 need(state['seed']==config['seed'] and state['dr_radial_shuffle'] is True and config['dr_radial_shuffle'] is True,'Seed/Mask mismatch')
 need(state['source_hashes']==config['source_hashes'] and state['split_identity']==config['split_identity'] and state['normalization_identity']==config['normalization_identity'],'Source/split/normalization mismatch')
 need(state['global_step']==state['current_epoch']*config['steps_per_epoch'],'Incomplete epoch step count')
 need(0<state['current_epoch']<=config['epochs'] and (completed_allowed or state['current_epoch']<config['epochs']),'Completed/invalid training state')
 need(matching[0]['epoch']==state['current_epoch'] and matching[0]['config_hash']==digest(config),'Checkpoint receipt identity differs')
 projection=read(d/'training_state.json') if (d/'training_state.json').exists() else None
 if projection:need(projection['completed_epoch']<=state['current_epoch'],'State projection ahead of last; stop')
 if state['best_epoch']==state['current_epoch']:
  if not (d/'best_val.pt').exists() or sha(d/'best_val.pt')!=h:
   if (d/'best_val.pt').exists():need(any(r['sha256']==sha(d/'best_val.pt') for r in receipts),'Best-Val checkpoint corrupt; preserve and stop')
   write(d/('PROJECTION_RECOVERY_'+uuid.uuid4().hex+'.json'),dict(action='repair stale best projection from verified current best last',epoch=state['current_epoch']),batch,True)
   tmp=d/('.repair_best_'+uuid.uuid4().hex+'.tmp.pt');os.link(cp,tmp);os.replace(tmp,d/'best_val.pt');fsync_dir(d)
 else:
  need((d/'best_val.pt').exists() and any(r['sha256']==sha(d/'best_val.pt') and r['epoch']==state['best_epoch'] for r in receipts),'Best-Val checkpoint missing/corrupt; stop')
 write(d/'training_state.json',dict(status='TRAINED' if state['current_epoch']==config['epochs'] else 'RESUMED',completed_epoch=state['current_epoch'],global_step=state['global_step'],checkpoint=str(cp),sha256=h,best_epoch=state['best_epoch'],best_validation_metric=state['best_validation_metric'],config_hash=digest(config)),batch)
 return state
