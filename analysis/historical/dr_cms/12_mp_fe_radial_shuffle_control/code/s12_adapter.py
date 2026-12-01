"""Runtime-only wrappers around the unchanged frozen train.run; no loop rewrite."""
import copy,json,hashlib,os
from pathlib import Path
from s12_shuffle import Controller,images_from_graph,prepare_batch,POLICY
class Adapter:
 def __init__(self,p,seed,arm,initfile=None,collect=False,audit_dir=None):
  self.p=p;self.seed=seed;self.arm=arm;self.initfile=Path(initfile)if initfile else None;self.collect=collect;self.model=None;self.controller=None;self.restore=[];self.audit_dir=Path(audit_dir)if audit_dir else None
 def install(self):
  import torch as T
  import models,data,train,ignite.engine as ie
  from seed2025_dr_model import Pilot
  from ppaic_s1_pilot.resume_state import restore_rng
  original_make=models.make;old_dr=models.DR
  def make(kind,cfg,seed):
   assert kind=='DR'and seed==self.seed;models.DR=Pilot
   try:model=original_make(kind,cfg,seed)
   finally:models.DR=old_dr
   if self.initfile:
    init=T.load(self.initfile,map_location='cpu',weights_only=True);assert init['seed']==seed and init['model_config']==cfg
    model.load_state_dict(init['model'],strict=True);restore_rng(init['rng_after_init'],T.Generator(),T.device('cpu'))
   self.model=model;self.controller=Controller(model,self.arm,self.collect);return model
  self.patch(models,'make',make)
  oldgraph=data.graph
  def graph(item,p,cache=True):
   g=oldgraph(item,p,cache);im,err,tol=images_from_graph(g,item['atoms']);g.control_images=T.tensor(im,dtype=T.long);return g
  self.patch(data,'graph',graph)
  original_loader=data.loader
  class Loader(T.utils.data.DataLoader):
   def __iter__(self_inner):
    for g,y,meta in super(Loader,self_inner).__iter__():
     c=self.controller;g,facts=prepare_batch(g,meta,self.seed,c.phase,c.epoch,self.p['split_source_hashes']['FE'],self.arm);c.facts.extend(facts)
     yield g,y,meta
  def loader(*args,**kwargs):
   base=original_loader(*args,**kwargs);base.__class__=Loader;return base
  self.patch(data,'loader',loader)
  original_cfg=train.configuration
  def cfg(*args,**kwargs):
   v=original_cfg(*args,**kwargs);v['radial_correspondence_control']=dict(policy=POLICY,seed=self.seed,arm=self.arm,initialization_SHA256=hashlib.sha256(self.initfile.read_bytes()).hexdigest()if self.initfile else'CPU_RECONSTRUCTION',split_sha256=self.p['split_source_hashes']['FE'],same_mapping_all_five_layers=True)
   return v
  self.patch(train,'configuration',cfg)
  oldtrainer=ie.create_supervised_trainer;oldevaluator=ie.create_supervised_evaluator;count=[0]
  def trainer(*args,**kwargs):
   e=oldtrainer(*args,**kwargs)
   @e.on(ie.Events.EPOCH_STARTED)
   def begin(engine):self.controller.phase='train';self.controller.epoch=int(engine.state.epoch);self.controller.facts=[]
   @e.on(ie.Events.EPOCH_COMPLETED)
   def end(engine):self.publish('train',engine.state.epoch)
   return e
  def evaluator(*args,**kwargs):
   phase='validation'if count[0]==0 else'periodic_train_evaluation';count[0]+=1;e=oldevaluator(*args,**kwargs)
   @e.on(ie.Events.STARTED)
   def begin(engine):self.controller.phase=phase;self.controller.facts=[]
   @e.on(ie.Events.COMPLETED)
   def end(engine):self.publish(phase,self.controller.epoch)
   return e
  self.patch(ie,'create_supervised_trainer',trainer);self.patch(ie,'create_supervised_evaluator',evaluator)
  return self
 def publish(self,phase,epoch):
  if not self.audit_dir:return
  from common import write
  facts=self.controller.facts
  info=dict(phase=phase,epoch=int(epoch),arm=self.arm,seed=self.seed,policy=POLICY,graph_occurrences=len(facts),physical_edge_occurrences=sum(x['physical_edges']for x in facts),planned_index_changed_edges=sum(x['index_changed_edges']for x in facts),planned_distance_changed_edges=sum(x['distance_changed_edges']for x in facts),no_effective_change_graph_occurrences=sum(x['distance_changed_edges']==0 for x in facts),ordered_plan_digest=hashlib.sha256(json.dumps(facts,sort_keys=True,separators=(',',':')).encode()).hexdigest(),material_plan_reconstruction='Policy+seed+phase+epoch(train only)+raw_pos+splitSHA; no global RNG state consumed',NORMAL_applies_identity=self.arm=='NORMAL')
  write(self.audit_dir/(str(epoch).zfill(3)+'_'+phase+'.json'),info,self.p['batch_dir'],True)
 def patch(self,module,name,value):self.restore.append((module,name,getattr(module,name)));setattr(module,name,value)
 def close(self):
  if self.controller:self.controller.close()
  for m,n,v in reversed(self.restore):setattr(m,n,v)
