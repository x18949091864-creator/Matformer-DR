"""Mandatory CPU/backward/resume and GPU1 synthetic smoke acceptance; no Test targets."""
import argparse,ast,copy,hashlib,json,os,pathlib,random,sys,traceback
from audit_utils import *
def synthetic(T,p):
 from torch_geometric.data import Data
 gen=T.Generator().manual_seed(91872)
 def records(n,part):
  rows=[]
  for i in range(n):
   nodes=2+(i%3);edges=[];vectors=[]
   for k in range(nodes):
    j=(k+1)%nodes;v=[1.+.1*k,0.,0.];edges += [[k,j],[j,k]];vectors += [v,[-x for x in v]]
   # Original reciprocal rows and periodic physical self-index edges retained.
   edges += [[0,0],[0,0],[0,0],[0,0]];vectors += [[2.,0,0],[-2.,0,0],[3.,0,0],[-3.,0,0]]
   e=len(edges);g=Data(x=T.randn(nodes,92,generator=gen),edge_index=T.tensor(edges).t().contiguous(),edge_attr=T.tensor(vectors),pilot_geo=T.zeros(e,1),pilot_gate=T.zeros(e),pilot_physical=T.tensor([True]*(e-2)+[False]*2))
   rows.append((g,float((i%7)/10.),'SYNTHETIC-'+part+'-'+str(i),float(i%7),i))
  return rows
 return dict(train=records(128,'train'),validation=records(68,'validation'))
def model_checks(T,p,gpu=False):
 from mask_module import DRMask,OriginalDR,mask_features
 from torch_geometric.data import Batch
 from train_mask import model_digest
 from ppaic_s1_pilot.runtime import cpu_seed
 probe=T.randn(9,385);snapshot_probe=probe.clone();zeroed=mask_features(probe,128,True)
 need(mask_features(probe,128,False) is probe and T.equal(zeroed[:,:256],probe[:,:256]) and T.equal(zeroed[:,384:],probe[:,384:]) and int(T.count_nonzero(zeroed[:,256:384]))==0 and T.equal(probe,snapshot_probe),'Mask changed nonradial/shared input slots')
 data=synthetic(T,p);graphs=[r[0] for r in data['train'][:4]];graph=Batch.from_data_list(graphs);results=[]
 for seed in (SEEDS if not gpu else (42,)):
  cfg=p['original_protocols'][str(seed)]['original_baseline_config']['model'];cpu_seed(seed);original=OriginalDR('dr',cfg,seed)
  cpu_seed(seed);masked=DRMask(cfg,seed);need(masked.dr_radial_mask is False,'Mask default is not False')
  need(model_digest(masked)==model_digest(original)==p['original_protocols'][str(seed)]['initial_model_sha256'],'Original initial weights changed')
  need(list(masked.state_dict())==list(original.state_dict()) and {k:(v.shape,v.dtype) for k,v in masked.state_dict().items()}=={k:(v.shape,v.dtype) for k,v in original.state_dict().items()},'Model names/shapes/buffers differ')
  need(sum(v.numel() for v in masked.parameters())==sum(v.numel() for v in original.parameters())==3026881,'Parameter count changed')
  need(all(T.count_nonzero(l.geometry_residual[-1].weight)==0 and T.count_nonzero(l.geometry_residual[-1].bias)==0 for l in masked.backbone.att_layers),'Zero initialization changed')
  state=T.load(p['bindings'][str(seed)]['checkpoint'],map_location='cpu',weights_only=True)
  need(state['completed_epoch']==300 and state['protocol']['training_seed']==seed,'Historical checkpoint identity differs')
  original.load_state_dict(state['model'],strict=True);masked.load_state_dict(state['model'],strict=True);del state
  original.eval();masked.eval();snapshot={k:v.clone() for k,v in graph.items() if isinstance(v,T.Tensor)}
  if not gpu:
   before=model_digest(masked)
   with T.no_grad():a=original(graph.clone());b=masked(graph.clone())
   need(T.equal(a,b) and model_digest(masked)==before,'Mask=False is not bitwise original DR on CPU')
  else:masked.to('cuda:0');graph=graph.to('cuda:0')
  masked.dr_radial_mask=True;radial=[];shared=[];handles=[]
  for layer in masked.backbone.att_layers:
   handles.append(layer.geometry_residual[0].register_forward_pre_hook(lambda m,a:radial.append(a[0].detach().clone())))
   handles.append(layer.lin_edge.register_forward_pre_hook(lambda m,a:shared.append(a[0].detach().clone())))
  masked.train();masked.zero_grad(set_to_none=True);output=masked(graph.clone());loss=(output.reshape(-1)-T.zeros(4,device=output.device)).square().mean();loss.backward()
  need(T.isfinite(output).all() and T.isfinite(loss),'Nonfinite smoke output/loss')
  need(len(radial)==len(shared)==5 and all(int(T.count_nonzero(v[:,256:384]))==0 for v in radial),'Actual residual radial input is not all zero')
  need(all(T.equal(v,shared[0]) for v in shared) and int(T.count_nonzero(shared[0]))>0,'Shared original Matformer radial path modified/zeroed')
  need(all(layer.geometry_residual[-1].weight.grad is not None and T.isfinite(layer.geometry_residual[-1].weight.grad).all() for layer in masked.backbone.att_layers),'Residual backward disconnected')
  need(all(layer.geometry_residual[0].weight.grad is not None and int(T.count_nonzero(layer.geometry_residual[0].weight.grad[:,256:384]))==0 for layer in masked.backbone.att_layers),'Masked radial gradient leakage')
  need(all(int(T.count_nonzero(layer.geometry_residual[0].weight.grad[:,:256]))>0 for layer in masked.backbone.att_layers),'Residual endpoint path disconnected')
  if not gpu:
   original.train();original.zero_grad(set_to_none=True);original(graph.clone()).reshape(-1).square().mean().backward()
   need({k for k,v in original.named_parameters() if v.grad is not None}=={k for k,v in masked.named_parameters() if v.grad is not None},'Necessary active parameter set changed')
  need(masked.backbone.rbf[1].weight.grad is not None and int(T.count_nonzero(masked.backbone.rbf[1].weight.grad))>0,'Shared RBF gradient unexpectedly cut')
  need(all(v.grad is None or T.isfinite(v.grad).all() for v in masked.parameters()),'Nonfinite gradient')
  for h in handles:h.remove()
  for k,v in snapshot.items():need(T.equal(getattr(graph,k).cpu(),v),'Input graph mutated')
  masked.eval()
  for count in (1,2,3):
   g=Batch.from_data_list(graphs[:count]).to('cuda:0' if gpu else 'cpu')
   with T.no_grad():value=masked(g)
   need(value.numel()==count and T.isfinite(value).all(),'Variable graph/edge size forward failed')
  results.append(dict(seed=seed,parameters=3026881,strict_original_checkpoint_load=True,mask_default_false=True,mask_false_cpu_bitwise_equal=(True if not gpu else 'CPU_ACCEPTANCE_REFERENCE'),radial_actual_zero=True,shared_radial_unchanged=True,shared_rbf_gradient_present=True,branch_gradients_finite=True,masked_radial_column_gradient_zero=True,loss=float(loss),device=str(output.device)))
 return results
def worker_seed_check(T):
 import numpy as np
 from torch.utils.data import DataLoader,Dataset
 class RandomRows(Dataset):
  def __len__(self):return 20
  def __getitem__(self,index):return index,T.initial_seed(),float(T.rand(())),random.random(),float(np.random.rand())
 # fork is the original Linux worker mechanism; this local fixture is never spawned.
 def get():
  return [[v.tolist() for v in row] for row in DataLoader(RandomRows(),batch_size=1,num_workers=10)]
 a=T.get_rng_state();py=random.getstate();npstate=np.random.get_state();left=get()
 T.set_rng_state(a);random.setstate(py);np.random.set_state(npstate);right=get()
 need(left==right,'10-worker seed/NumPy/Python/Torch initialization not reproducible')
 return dict(workers=10,rows=20,random_signatures_identical=True)
def resume_checks(T,p):
 from train_mask import train,configuration
 from checkpoint_manager import load as load_state
 from data_access import set_phase,install_flow_guard
 import torch
 batch=pathlib.Path(p['batch_dir']);set_phase('train');install_flow_guard();data=synthetic(T,p)
 continuous=batch/'tests'/'continuous';interrupted=batch/'tests'/'interrupted'
 cfg1=train(p,42,continuous,device='cpu',fixture_data=data,epochs=4)
 cfg2=train(p,42,interrupted,device='cpu',fixture_data=data,epochs=4,pause=2)
 state2=load_state(interrupted,cfg2,batch);need(state2['current_epoch']==2,'Interruption point differs')
 train(p,42,interrupted,device='cpu',fixture_data=data,epochs=4,resume=True)
 a=load_state(continuous,cfg1,batch,completed_allowed=True);b=load_state(interrupted,cfg2,batch,completed_allowed=True)
 def equal(x,y):
  if isinstance(x,torch.Tensor):return torch.equal(x,y)
  if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
  if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equal(v,w) for v,w in zip(x,y))
  return x==y
 for key in ('model_state_dict','optimizer_state_dict','scheduler_state_dict','rng','dataloader_generator_state','engine'):need(equal(a[key],b[key]),'Continuous/resume state differs: '+key)
 need([r['epoch'] for r in b['history']]==[1,2,3,4] and [r['shuffle_order_sha256'] for r in a['history']]==[r['shuffle_order_sha256'] for r in b['history']],'Completed epochs repeated/skipped or order changed')
 # A final epoch committed before its completion marker must not train again.
 completed=batch/'tests'/'committed_final_without_marker';completed.mkdir();(completed/'receipts').mkdir()
 import shutil
 for q in (continuous/'receipts').glob('*.json'):shutil.copyfile(q,completed/'receipts'/q.name)
 for name in ('last.pt','best_val.pt'):shutil.copyfile(continuous/name,completed/name)
 final_hash=sha(completed/'last.pt');train(p,42,completed,device='cpu',fixture_data=data,epochs=4,resume=True)
 need(read(completed/'TRAINING_COMPLETE.json')['recovered_final_epoch_without_retraining'] and sha(completed/'last.pt')==final_hash,'Committed final epoch was repeated')
 # Simulate uncommitted mid-epoch crash: a temporary file must not supersede last.
 junk=interrupted/'.interrupted_epoch_test.tmp.pt'
 with junk.open('xb') as out:out.write(b'INCOMPLETE_SYNTHETIC_WRITE')
 need(load_state(interrupted,cfg2,batch,completed_allowed=True)['current_epoch']==4 and junk.exists(),'Partial write recovery/retention failed')
 altered=dict(cfg2,dr_radial_mask=False)
 try:load_state(interrupted,altered,batch,completed_allowed=True);raise AssertionError('Mask/config mismatch accepted')
 except RuntimeError:pass
 # Corrupt a copied checkpoint fixture only; retain it and verify refusal.
 corrupt=batch/'tests'/'corrupt';corrupt.mkdir();(corrupt/'receipts').mkdir()
 import shutil
 for q in (interrupted/'receipts').glob('*.json'):shutil.copyfile(q,corrupt/'receipts'/q.name)
 shutil.copyfile(interrupted/'last.pt',corrupt/'last.pt')
 with (corrupt/'last.pt').open('r+b') as out:out.seek(32);out.write(b'CORRUPTED_FIXTURE')
 h=sha(corrupt/'last.pt')
 try:load_state(corrupt,cfg2,batch,completed_allowed=True);raise AssertionError('Corrupt checkpoint accepted')
 except RuntimeError:pass
 need(sha(corrupt/'last.pt')==h,'Corrupt checkpoint overwritten')
 # Executable isolation gates: test loader/metric fail in training; all-seed gate fails.
 from bgopt3 import flow
 for action in (lambda:flow.loader([], 'test'),lambda:flow.original_test_metrics([0],[0],1)):
  try:action();raise AssertionError('Test access during training accepted')
  except RuntimeError as error:need('TEST_ISOLATION' in str(error),'Wrong Test isolation error')
 from data_access import barrier
 try:barrier(batch,p);raise AssertionError('Premature Test barrier accepted')
 except (RuntimeError,FileNotFoundError):pass
 # All model/optimizer/RNG state fields persisted by actual checkpoint manager.
 return dict(status='PASS',full_epochs=4,interrupted_after=2,resumed_from=3,global_step=b['global_step'],model_optimizer_scheduler_rng_engine_bitwise_equal=True,epoch_order_hashes_equal=True,incomplete_temp_retained=True,corruption_refused_and_preserved=True,foreign_mask_refused=True,test_loader_and_metric_blocked=True,all_seed_barrier_blocked=True,completed_final_epoch_not_retrained=True,last_checkpoint_bytes=(interrupted/'last.pt').stat().st_size)
def function_fingerprint(name):
 node=next(n for n in ast.parse(pathlib.Path(__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
 return hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
def stage_receipt(batch,name,compute):
 path=pathlib.Path(batch)/'tests'/(name+'_PASS.json')
 if path.exists():
  item=read(path);need(item['function_fingerprint']==function_fingerprint(name),'Completed stage function changed: '+name)
  need(item['mask_module_sha256']==sha(CODE/'mask_module.py'),'Completed Mask stage implementation changed')
  if item['evidence_basis'].startswith('INFERRED_'):
   prefix=(pathlib.Path(batch)/'logs'/'cpu_acceptance.log').read_bytes()[:item['failure_log_byte_length']]
   need(hashlib.sha256(prefix).hexdigest()==item['failure_log_sha256'],'Completed-stage execution evidence changed')
  print('REUSE_COMPLETED_CPU_STAGE '+name+' '+item['evidence_basis'],flush=True);return item['result']
 result=compute();write(path,dict(function_fingerprint=function_fingerprint(name),mask_module_sha256=sha(CODE/'mask_module.py'),evidence_basis='direct_stage_return_and_assertions',result=result,timestamp=now()),batch,True)
 print('COMPLETED_CPU_STAGE '+name,flush=True);return result
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);ap.add_argument('--gpu',action='store_true');a=ap.parse_args()
 from config_interface import read_protocol
 p=read_protocol(a.batch)
 if a.gpu:
  from orchestrate import gpu_check
  mapping=gpu_check()
 from runtime_env import bootstrap,environment,IPC_EVENTS,verify_cuda_pid
 T,p=bootstrap(a.batch,cpu=not a.gpu,codegen=not a.gpu,stage='gpu_smoke' if a.gpu else 'cpu_acceptance')
 from data_access import set_phase
 set_phase('synthetic')
 if a.gpu:verify_cuda_pid(T,a.batch)
 if not a.gpu:T.set_num_threads(1) # Synthetic CPU acceptance only; formal GPU runtime is untouched.
 checked=model_checks(T,p,gpu=True) if a.gpu else stage_receipt(a.batch,'model_checks',lambda:model_checks(T,p,gpu=False))
 result=dict(status='PASS',gpu=a.gpu,model_checks=checked,environment=environment(T),official_test_targets_read=False)
 if a.gpu:
  need(T.cuda.device_count()==1,'GPU visibility is not singular');result['gpu_mapping']=mapping
  write(pathlib.Path(a.batch)/'GPU_SMOKE.json',result,a.batch,True)
 else:
  result['worker_seed_check']=stage_receipt(a.batch,'worker_seed_check',lambda:worker_seed_check(T));result['resume']=resume_checks(T,p);result['ipc_events']=IPC_EVENTS
  need(IPC_EVENTS and all(v['byte_length']<108 for v in IPC_EVENTS),'Real AF_UNIX address evidence missing/too long')
  from config_interface import source_files
  result['source_hashes']=source_files()
  write(pathlib.Path(a.batch)/'CPU_ACCEPTANCE.json',result,a.batch,True)
 print('ACCEPTANCE_PASS '+('GPU1' if a.gpu else 'CPU'),flush=True)
if __name__=='__main__':main()
