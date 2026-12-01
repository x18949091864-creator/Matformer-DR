"""Atomic epoch state with receipts; resume validation before state restoration."""
import pathlib,os,uuid,torch
from common import *
def save(directory,state,p):
 b=pathlib.Path(p['batch_dir']);d=inside(directory,b);d.mkdir(parents=True,exist_ok=True);(d/'receipts').mkdir(exist_ok=True)
 for t in state['model_state_dict'].values():need(torch.isfinite(t).all(),'Nonfinite checkpoint')
 token=uuid.uuid4().hex;tmp=d/('.state_'+token+'.tmp.pt')
 with tmp.open('xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
 h=sha(tmp);write(d/'receipts'/(token+'.json'),dict(epoch=state['epoch'],sha256=h,config_sha256=state['config_sha256']),b,True)
 os.replace(tmp,d/'last.pt');fsync_dir(d)
 if state['best_epoch']==state['epoch']:
  tmp=d/('.best_'+token+'.tmp.pt');os.link(d/'last.pt',tmp);os.replace(tmp,d/'best_val.pt');fsync_dir(d)
 write(d/'training_state.json',dict(epoch=state['epoch'],step=state['global_step'],sha256=h,best_epoch=state['best_epoch'],job=state['job']),b)
 return h
def load(directory,config,p):
 d=pathlib.Path(directory);cp=d/'last.pt';h=sha(cp);receipts=[read(q) for q in (d/'receipts').glob('*.json')]
 need(sum(r['sha256']==h for r in receipts)==1,'Uncommitted/corrupt checkpoint; no fallback')
 state=torch.load(cp,map_location='cpu',weights_only=True)
 need(state.get('schema')=='MP_FE_TRUE_BATCH32_EPOCH_V1','Foreign Micro/EC/performance checkpoint schema forbidden')
 need(state['config']==config and state['config_sha256']==digest(config),'Resume configuration/source/split mismatch')
 need(state['job']==config['job'] and state['global_step']==state['epoch']*config['steps_per_epoch'],'Incomplete epoch or job mismatch')
 for k in ['model_state_dict','optimizer_state_dict','scheduler_state_dict','rng','dataloader_generator','engine','engine_seed','normalization','source_hashes','split_identity','best_epoch','best_metric','AMP_scaler']:
  need(k in state,'Missing state '+k)
 need(state['normalization']==config['normalization'] and state['split_identity']==config['split_identity'] and state['source_hashes']==config['source_hashes'],'Identity mismatch')
 if state['best_epoch']==state['epoch']:
  if not (d/'best_val.pt').exists() or sha(d/'best_val.pt')!=h:
   if (d/'best_val.pt').exists():need(any(r['sha256']==sha(d/'best_val.pt') for r in receipts),'Corrupt best projection')
   tmp=d/('.repair_'+uuid.uuid4().hex+'.pt');os.link(cp,tmp);os.replace(tmp,d/'best_val.pt');fsync_dir(d)
 else:need((d/'best_val.pt').exists() and any(r['sha256']==sha(d/'best_val.pt') and r['epoch']==state['best_epoch'] for r in receipts),'Best checkpoint missing/corrupt')
 return state
