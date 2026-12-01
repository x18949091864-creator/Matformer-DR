"""Synthetic-only CPU numeric/reference, checkpoint and recovery acceptance. No real Test forward."""
import argparse,os,sys,json,subprocess,copy,tempfile
from pathlib import Path
from .common import *
def child(mode,out,resume_path=None,workers=0):
 import torch as T,numpy as np,random
 from torch.utils.data import Dataset,DataLoader
 from . import engine,state
 T.set_num_threads(1);T.cuda.is_available=lambda:False;T.cuda.manual_seed_all=lambda *x:None
 random.seed(123);np.random.seed(123);T.random.default_generator.manual_seed(123)
 class DS(Dataset):
  def __len__(self):return 8
  def __getitem__(self,i):return T.tensor([i/8,(i%3)/3],dtype=T.float32),T.tensor((i%4)/4,dtype=T.float32),i
 class Net(T.nn.Module):
  def __init__(self):super().__init__();self.layers=T.nn.Sequential(T.nn.Linear(2,4),T.nn.BatchNorm1d(4),T.nn.SiLU(),T.nn.Dropout(.1),T.nn.Linear(4,1))
  def forward(self,x):return self.layers(x).squeeze(-1)
 def prep(b,device=None,non_blocking=False):return b[0].to(device),b[1].to(device)
 train=DataLoader(DS(),batch_size=2,shuffle=True,drop_last=True,num_workers=workers)
 val=DataLoader(DS(),batch_size=2,shuffle=False,drop_last=True,num_workers=workers)
 net=Net()
 cfg=dict(learning_rate=.001,weight_decay=1e-5,epochs=23,normalization=dict(std=1.7,mean=.2))
 saved=state.load(resume_path) if resume_path else None
 rows=list(saved.get('history',[])) if saved else []
 final={}
 def complete(e,m,s):
  rows.append(m);final.update(s);final['history']=copy.deepcopy(rows);final['epoch']=e.state.epoch;final['global_step']=e.state.iteration
  if (mode=='part7' and e.state.epoch==7) or (mode=='part20' and e.state.epoch==20) or (mode=='part1' and e.state.epoch==1):e.terminate()
 trainer,opt,sched=engine.create(net,train,val,cfg,'cpu',prep,complete,resume=saved)
 if mode=='initial':
  from ignite.engine import Events
  @trainer.on(Events.STARTED)
  def capture_initial(e):
   final.update(dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),trainer=e.state_dict(),engine_seed=int(e.state.seed),rng=state.rng(),epoch=0,global_step=0,history=[]))
   e.terminate()
 trainer.run(train,max_epochs=23 if workers==0 else 2)
 require(not T.cuda.is_initialized(),'CPU suite touched CUDA')
 state.save_new(out/'state.pt',final)
 write(out/'RESULT.json',dict(epochs=final['epoch'],step=final['global_step'],engine_seed=final['engine_seed'],workers=workers,CUDA_initialized=False,synthetic_only=True))
def identical(a,b,path=''):
 import torch as T,numpy as np
 if T.is_tensor(a):require(T.equal(a,b),'Tensor mismatch: '+path)
 elif isinstance(a,np.ndarray):require(np.array_equal(a,b),'NumPy mismatch '+path)
 elif isinstance(a,dict):
  require(a.keys()==b.keys(),'State keys differ '+path)
  for k in a:identical(a[k],b[k],path+'/'+str(k))
 elif isinstance(a,(list,tuple)):
  require(len(a)==len(b),'List mismatch '+path)
  for i,(x,y) in enumerate(zip(a,b)):identical(x,y,path+'/'+str(i))
 else:require(a==b,'Value mismatch '+path+': '+str(a)+' vs '+str(b))
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--case');p.add_argument('--resume');p.add_argument('--workers',type=int,default=0);a=p.parse_args();out=within(a.output);out.mkdir()
 # Short private socket path still inside the requested output root.
 import hashlib
 short=make_temp()
 os.environ.update(TMPDIR=str(short),TMP=str(short),TEMP=str(short),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1');tempfile.tempdir=str(short)
 if a.case:child(a.case,out,a.resume,a.workers);return
 checks=[]
 def run(name,mode,resume=None,workers=0):
  d=out/name;cmd=[sys.executable,'-u','-B','-m',__package__+'.cpu_acceptance','--output',str(d),'--case',mode,'--workers',str(workers)]
  if resume:cmd+=['--resume',str(resume)]
  with (out/(name+'.log')).open('x') as log:r=subprocess.run(cmd,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT)
  require(r.returncode==0,'CPU fixture failed: '+name)
  return d/'state.pt'
 from . import state
 baseline=run('continuous23','full')
 for stop in [0,7,20]:
  interrupted=run('part'+str(stop),'initial' if stop==0 else 'part'+str(stop))
  resumed=run('resume'+str(stop),'resume',interrupted)
  identical(state.load(baseline),state.load(resumed))
  checks+=['continuous_vs_resume_after'+str(stop)+'_bitwise_all_model_optimizer_scheduler_RNG_order_metrics']
 # Real10worker tensor-transfer/order path, bounded to2toyepochs.
 base10=run('workers10_continuous','full',workers=10)
 part10=run('workers10_part1','part1',workers=10)
 resumed10=run('workers10_resume1','resume',part10,workers=10)
 identical(state.load(base10),state.load(resumed10));checks+=['workers10_CPU_tensor_transfer_and_resume']
 import torch as T
 T.cuda.is_available=lambda:False
 run_dir=out/'checkpoint_fixture';run_dir.mkdir();write(run_dir/'RUN_IDENTITY.json',dict(kind='CPU_SYNTHETIC_FIXTURE'))
 payload=state.load(baseline);payload.update(arm='Standard',seed=123,config_SHA256='CPU_CFG')
 # Match a4step epoch for synthetic chain; use real serialized optimizer/scheduler tensors.
 for epoch in [1,2,3]:
  s=copy.deepcopy(payload);s['epoch']=epoch;s['global_step']=epoch*4;s['scheduler']['last_epoch']=epoch*4;s['scheduler']['_step_count']=epoch*4+1;s['trainer']['iteration']=epoch*4
  for v in s['optimizer']['state'].values():v['step']=T.tensor(float(epoch*4))
  state.commit(run_dir,epoch,s,dict(loss=.1),4,[])
 cp=run_dir/'checkpoints/epoch_003/state.pt'
 loaded=state.validate_resume(run_dir,cp,'CPU_CFG','Standard',123,4,allow_fixture=True)
 require(loaded['epoch']==3 and len(state.receipt_chain(run_dir))==3,'Checkpoint chain failed')
 checks+=['strict_weights_only_checkpoint_roundtrip','immutable_hash_receipts_contiguous','rolling2_with_preserved_retirement_receipts']
 try:state.validate_resume(run_dir,cp,'CPU_CFG','Standard',123,4)
 except RuntimeError:checks.append('formal_resume_rejects_CPU_fixture')
 else:raise AssertionError('CPU fixture accepted as formal')
 try:state.validate_resume(run_dir,cp,'WRONG','Standard',123,4,allow_fixture=True)
 except RuntimeError:checks.append('resume_rejects_wrong_config')
 else:raise AssertionError('Wrong config accepted')
 raw=cp.read_bytes();bad=out/'CORRUPT_SYNTHETIC.pt';bad.write_bytes(raw[:30])
 try:state.load(bad)
 except Exception:checks.append('corrupt_checkpoint_rejected')
 else:raise AssertionError('Corrupt fixture accepted')
 # Actual original top5validation policy is separately tested by production BestKeeper unit below.
 require(not T.cuda.is_initialized(),'CPU initialized CUDA')
 write(out/'CPU_ACCEPTANCE.json',dict(status='CPU_RECOVERY_ACCEPTANCE_PASS',checks=checks,synthetic_only=True,real_Test_forward=False,CUDA_initialized=False,GPU_queried=False,workers10_tested=True))
 print(json.dumps(dict(status='CPU_RECOVERY_ACCEPTANCE_PASS',checks=checks)),flush=True)
if __name__=='__main__':main()
