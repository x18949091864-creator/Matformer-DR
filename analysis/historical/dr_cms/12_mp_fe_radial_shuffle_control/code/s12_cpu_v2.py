"""Bounded real-Train CPU forward, gradients and frozen-engine recovery acceptance."""
import os,sys,json,hashlib,copy,random,time,math
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
O=Path(sys.argv[1]);CODE=Path(__import__('matformer_public.paths', fromlist=['location']).location('src', 'experiments/MP_FE_FiveTask_Batch32_v1'))
sys.path[:0]=[str(CODE.parent.parent),str(CODE),str(CODE/'seed2025_supplement_v1'),str(O/'code')]
def digest_tensor(T,x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def state_digest(T,m):return hashlib.sha256(''.join(k+str(tuple(v.shape))+str(v.dtype)+digest_tensor(T,v)for k,v in sorted(m.state_dict().items())).encode()).hexdigest()
def main():
 import common
 b=Path(json.loads((O/(sys.argv[2] if len(sys.argv)>2 else 'CPU_ATTEMPT_BINDING.json')).read_text())['path']);common.OUT=b.parent
 p=json.loads((b/'MP_TRAINING_PROTOCOL.json').read_text())
 # Bind copied normalizer used by the unchanged configuration() path.
 normfile=b/'normalization/FE.json';normfile.parent.mkdir();normfile.write_text(json.dumps(p['normalization']['FE'],indent=2,sort_keys=True)+'\n')
 p['normalization_hashes']={str(normfile):common.sha(normfile)};p['shared_config']['output_dir']=str(b/'results');p['task_configs']['FE']['output_dir']=str(b/'results')
 (b/'MP_TRAINING_PROTOCOL.json').write_text(json.dumps(p,indent=2,sort_keys=True)+'\n')
 from runtime_env import bootstrap
 T,p=bootstrap(b,cpu=True,codegen=False,stage='radial_control_cpu');T.set_num_threads(1)
 import numpy as np,models,data,train
 from seed2025_dr_model import Pilot
 from ppaic_s1_pilot.provenance import trace_graph
 from jarvis.core.atoms import Atoms
 from ppaic_s1_pilot.resume_state import capture_rng,pack_scheduler,restore_scheduler
 from s12_shuffle import plan,images_from_graph,prepare_batch,Controller
 from s12_adapter import Adapter
 from acceptance import equal
 sample=json.loads((O/'CPU_SAMPLE_FREEZE.json').read_text())['records'];norm=p['normalization']['FE'];graphs=[];geometry=[]
 for r in sample:
  g=data.graph(r,p,cache=False);im,err,tol=images_from_graph(g,r['atoms']);raw,trace=trace_graph(Atoms.from_dict(r['atoms']))
  assert T.equal(g.edge_index,raw.edge_index)and T.equal(g.edge_attr,raw.edge_attr)and T.equal(T.tensor(im),raw.pilot_image)
  assert T.equal(g.pilot_physical,raw.pilot_origin==1)
  g.control_images=T.tensor(im);graphs.append(g)
  geometry.append(dict(id=r['id'],raw_pos=r['raw_pos'],nodes=g.num_nodes,edges=g.num_edges,physical=int(g.pilot_physical.sum()),image_exact_match_trace=True,cartesian_max_error=err,tolerance=tol))
 items=[(g,float((T.tensor(r['target'],dtype=T.float32)-norm['mean'])/norm['std']),dict(id=r['id'],raw_pos=r['raw_pos'],index=i))for i,(r,g)in enumerate(zip(sample,graphs))]
 g,y,meta=data.collate(items)
 gp=g.clone();gp,facts=prepare_batch(gp,meta,123,'train',1,p['split_source_hashes']['FE'],'TRAIN_SHUFFLE')
 assert T.equal(g.x,gp.x)and T.equal(g.edge_index,gp.edge_index)and T.equal(g.edge_attr,gp.edge_attr)and T.equal(g.pilot_physical,gp.pilot_physical)
 assert sum(x['distance_changed_edges']for x in facts)>0
 # Uniform plans consume neither Python, numpy global, nor torch RNG.
 before=(random.getstate(),np.random.get_state(),T.get_rng_state().clone())
 for phase in ['train','validation','test']:prepare_batch(g.clone(),meta,123,phase,1,p['split_source_hashes']['FE'],'TRAIN_SHUFFLE')
 after=(random.getstate(),np.random.get_state(),T.get_rng_state().clone())
 assert before[0]==after[0]and (before[1][0]==after[1][0] and np.array_equal(before[1][1],after[1][1]) and before[1][2:]==after[1][2:])and T.equal(before[2],after[2])
 # Edge multiplicity and ineffective cases are explicit, not discarded or redrawn.
 ei=np.array([[0,1,0,1],[1,0,1,0]]);im=np.array([[0,0,0]]*4);mask=np.ones(4,dtype=bool)
 perm,duplicate_case=plan(ei,im,mask,42,'train',1,'synthetic_duplicate',p['split_source_hashes']['FE']);assert sorted(perm.tolist())==[0,1,2,3]
 perm,single_case=plan(ei[:,:2],im[:2],mask[:2],42,'train',1,'synthetic_single',p['split_source_hashes']['FE']);assert np.array_equal(perm,[0,1])
 initial=[];normal_one=None;shuffle_one=None
 for seed in [123,42,2025]:
  train.seed_all(seed,'cpu');models.DR=Pilot;n=models.make('DR',p['model_config'],seed);rng=T.get_rng_state().clone()
  init=dict(seed=seed,model_config=p['model_config'],model={k:v.clone()for k,v in n.state_dict().items()},rng_after_init=capture_rng(T.Generator().manual_seed(seed),T.device('cpu')))
  initpath=b/('paired_init_seed'+str(seed)+'.pt')
  with initpath.open('xb')as f:T.save(init,f)
  train.seed_all(seed,'cpu');s=models.make('DR',p['model_config'],seed)
  assert equal(n.state_dict(),s.state_dict(),T)and T.equal(rng,T.get_rng_state())
  assert sum(x.numel()for x in n.parameters())==3026881
  n.eval();s.eval()
  gn,_=prepare_batch(g.clone(),meta,seed,'train',1,p['split_source_hashes']['FE'],'NORMAL');gs,ff=prepare_batch(g.clone(),meta,seed,'train',1,p['split_source_hashes']['FE'],'TRAIN_SHUFFLE')
  with T.no_grad():unhook=n(g)
  cn=Controller(n,'NORMAL',True);cs=Controller(s,'TRAIN_SHUFFLE',True)
  with T.no_grad():pn=n(gn);ps=s(gs)
  assert T.equal(pn,unhook)and T.isfinite(pn).all()and T.isfinite(ps).all()and pn.shape==ps.shape==(4,)
  assert [x['layer']for x in cs.calls]==list(range(5))
  assert all(T.equal(cs.calls[0]['source'],x['source'])for x in cs.calls)
  changed=[]
  for x in cs.calls:
   assert T.equal(x['before'][:,:256],x['after'][:,:256])and T.equal(x['before'][:,384:],x['after'][:,384:])
   changed.append(int(T.any(x['before'][:,256:384]!=x['after'][:,256:384],dim=1).sum()))
  assert all(v>0 for v in changed)
  initial.append(dict(seed=seed,parameters=3026881,model_state_SHA256=state_digest(T,n),paired_model_equal=True,post_constructor_rng_equal=True,initial_snapshot=str(initpath),snapshot_SHA256=common.sha(initpath),all_five_branch_input_changes=changed,initial_prediction_max_delta=float(T.max(T.abs(pn-ps))),identity_hook_prediction_delta=float(T.max(T.abs(pn-unhook))),zero_final_residual_weights=all(T.count_nonzero(layer.geometry_residual[-1].weight)==0 for layer in n.backbone.att_layers),distance_plan=ff))
  cn.close();cs.close()
  if seed==123:normal_one=n;shuffle_one=s
 # Single physical batch32 using repeated real Train fixtures only, never a formal sample/epoch.
 repeated=items*8;bg,by,bmeta=data.collate(repeated);gradient=[]
 for arm,m in [('NORMAL',normal_one),('TRAIN_SHUFFLE',shuffle_one)]:
  gg,ff=prepare_batch(bg.clone(),bmeta,123,'train',1,p['split_source_hashes']['FE'],arm);c=Controller(m,arm);m.train();opt=train.optimizer(m,p)
  sch=T.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,epochs=500,steps_per_epoch=1875,pct_start=.3);opt.zero_grad();pred=m(gg);assert pred.shape==by.shape==(32,)
  loss=T.nn.MSELoss()(pred,by);assert T.isfinite(loss);loss.backward()
  assert all(T.isfinite(v.grad).all()for v in m.parameters()if v.grad is not None)
  grad= m.backbone.att_layers[0].geometry_residual[-1].weight.grad.detach().clone();assert T.linalg.vector_norm(grad)>0
  opt.step();sch.step();assert sch.last_epoch==1 and all(int(v['step'])==1 for v in opt.state.values())
  gradient.append(dict(arm=arm,loss=float(loss),gradient_norm=float(T.linalg.vector_norm(grad)),head_gradient_SHA256=digest_tensor(T,grad),optimizer_updates=1,scheduler_last_epoch=sch.last_epoch,total_scheduled_steps=sch.total_steps,physical_batch=32,accumulation=1))
  c.close()
 assert gradient[0]['head_gradient_SHA256']!=gradient[1]['head_gradient_SHA256'],'No effective training intervention gradient'
 # Reuse the actual frozen 4-epoch recovery fixture path with real structures.
 fixtures=[(graphs[i%4],sample[i%4]['target'],sample[i%4]['id'],sample[i%4]['raw_pos'])for i in range(128)]
 fixture={'train':fixtures,'validation':fixtures[:32]};j=dict(task='FE',model='DR',seed=123);initpath=b/'paired_init_seed123.pt'
 out=b/'recovery';out.mkdir()
 with_adapter=lambda:Adapter(p,123,'TRAIN_SHUFFLE',initfile=initpath)
 a=with_adapter().install()
 try:continuous=train.run(p,j,out/'continuous',device='cpu',fixture=fixture,epochs=4)
 finally:a.close()
 a=with_adapter().install()
 try:paused=train.run(p,j,out/'resumed',device='cpu',fixture=fixture,epochs=4,pause=2)
 finally:a.close()
 assert paused['epoch']==2 and paused['global_step']==8
 a=with_adapter().install()
 try:resumed=train.run(p,j,out/'resumed',device='cpu',fixture=fixture,epochs=4,resume=True)
 finally:a.close()
 fields=['model_state_dict','optimizer_state_dict','scheduler_state_dict','rng','dataloader_generator','engine_seed']
 for k in fields:assert equal(continuous[k],resumed[k],T),('Resume mismatch',k)
 assert [x['order_sha256']for x in continuous['history']]==[x['order_sha256']for x in resumed['history']]
 assert continuous['global_step']==resumed['global_step']==16 and resumed['epoch']==4
 assert not T.cuda.is_initialized()
 tested={str(q):common.sha(q) for q in [Path(__file__),O/'code/s12_shuffle.py',O/'code/s12_adapter.py']}
 report=dict(tested_code_hashes=tested,status='MP_FE_RADIAL_SHUFFLE_CPU_PREFLIGHT_PASS',cpu_only=True,CUDA_initialized=False,physical_GPU_queried=False,sample=geometry,unique_real_Train_crystals=4,formal_Test_records_loaded=0,fixture_repetition='4 real Train structures repeated8times per physical32 batch; recovery128 occurrences,4batches×4bounded epochs; not formal training or validation',initializations=initial,RNG_isolation=True,inverse_periodic_and_duplicate_tests=True,full_batch_input_unchanged=True,base_radial_embedding_unchanged=True,interpretation='After a nonzero lower-layer correction, deeper endpoint hidden states may differ naturally; no claim all deeper base messages remain identical across trained arms',single_steps=gradient,recovery=dict(model_optimizer_scheduler_rng_bitwise_equal=True,fields=fields,continuous_vs_resumed_order_SHA_equal=True,paused_epoch=2,resumed_from_epoch=3,final_epoch=4,final_optimizer_step=16,checkpoint_receipts_verified_by_frozen_loader=True,checkpoint_paths=[str(out/'continuous/last.pt'),str(out/'resumed/last.pt')],checkpoint_SHA256=[common.sha(out/'continuous/last.pt'),common.sha(out/'resumed/last.pt')]),formal_optimizer_steps_per_epoch=1875,formal_total_steps=937500,formal_workers=8,recovery_workers=8,official_core_function_unchanged=True,training_started=False,GPU_tests_not_executed=True)
 common.write(b/'CPU_RESULT.json',report,b,True);print(report['status'],str(b/'CPU_RESULT.json'),flush=True)
if __name__=='__main__':main()
