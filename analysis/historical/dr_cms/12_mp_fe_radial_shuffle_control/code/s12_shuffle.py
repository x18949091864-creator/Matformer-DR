"""Direct-branch-only reciprocal-pair correspondence control. No frozen source edits."""
import hashlib,json
import numpy as np
POLICY='MP_FE_RECIPROCAL_LOCAL_PCG64_V1'
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def plan(edge_index,images,physical,seed,phase,epoch,material_key,split_sha):
 """CPU metadata. Uniform pair permutation including identities, no redraws."""
 e=np.asarray(edge_index);im=np.asarray(images);mask=np.asarray(physical,dtype=bool)
 assert e.shape==(2,len(mask))and im.shape==(len(mask),3)
 slots={}
 for i in np.flatnonzero(mask):
  key=(int(e[0,i]),int(e[1,i]),*map(int,im[i]));rev=(key[1],key[0],*-np.asarray(key[2:],dtype=int))
  assert key!=rev,'Unexpected zero-image self-loop in eligible mask'
  base=min(key,rev);slots.setdefault(base,[[],[]])[int(key!=base)].append(int(i))
 pairs=[]
 for key,(a,b)in sorted(slots.items()):
  assert len(a)==len(b)>0,'Unmatched inverse multiplicity'
  pairs += [(u,v)for u,v in zip(sorted(a),sorted(b))]
 payload=dict(policy=POLICY,seed=int(seed),phase=phase,epoch=int(epoch)if phase=='train'else 0,material=material_key,split_SHA256=split_sha)
 entropy=int.from_bytes(hashlib.sha256(canonical(payload).encode()).digest()[:16],'little')
 rng=np.random.Generator(np.random.PCG64(entropy));perm=rng.permutation(len(pairs))
 out=np.arange(len(mask),dtype=np.int64)
 for dest,source in enumerate(perm):
  for direction in [0,1]:out[pairs[dest][direction]]=pairs[int(source)][direction]
 assert sorted(out.tolist())==list(range(len(mask)))and np.array_equal(out[~mask],np.flatnonzero(~mask))
 return out,dict(**payload,pairs=len(pairs),physical_edges=int(mask.sum()),pair_fixed_points=int(sum(perm==np.arange(len(pairs)))),index_changed_edges=int(sum(out[mask]!=np.flatnonzero(mask))),mapping_SHA256=hashlib.sha256(out.tobytes()).hexdigest())
def images_from_graph(graph,atoms):
 from jarvis.core.atoms import Atoms
 a=Atoms.from_dict(atoms);lattice=np.asarray(a.lattice.matrix);frac=np.asarray(a.frac_coords)
 ei=graph.edge_index.numpy();vec=graph.edge_attr.numpy().astype(np.float64)
 shift=vec@np.linalg.inv(lattice)-(frac[ei[1]]-frac[ei[0]])
 im=np.rint(shift).astype(np.int64)
 expected=(frac[ei[1]]+im-frac[ei[0]])@lattice
 tol=max(1e-5,16*np.finfo(np.float32).eps*float(np.max(np.linalg.norm(vec,axis=1))))
 assert np.max(np.abs(expected-vec))<=tol,'Cannot prove periodic image'
 assert np.isfinite(vec).all()and (np.linalg.norm(vec[graph.pilot_physical.numpy()],axis=1)>0).all()
 return im,float(np.max(np.abs(expected-vec))),tol
def prepare_batch(graph,meta,seed,phase,epoch,split_sha,arm):
 import torch as T
 assert graph.edge_index.device.type=='cpu'
 src=np.arange(graph.num_edges,dtype=np.int64);facts=[]
 for k,m in enumerate(meta):
  node_lo=int(graph.ptr[k]);node_hi=int(graph.ptr[k+1]);edge=np.flatnonzero((graph.edge_index[0].numpy()>=node_lo)&(graph.edge_index[0].numpy()<node_hi))
  ei=graph.edge_index[:,edge].numpy()-node_lo;images=graph.control_images[edge].numpy();physical=graph.pilot_physical[edge].numpy()
  assert ((ei>=0)&(ei<node_hi-node_lo)).all()
  local,info=plan(ei,images,physical,seed,phase,epoch,str(m['raw_pos']),split_sha)
  distances=T.linalg.vector_norm(graph.edge_attr[edge],dim=-1).numpy()
  info['distance_changed_edges']=int(np.sum(distances[physical]!=distances[local][physical]));info['distinct_distances']=int(len(np.unique(distances[physical])))
  info['no_effective_change_reason']=('fewer_than_two_pairs'if info['pairs']<2 else('equal_distance_or_random_identity'if info['distance_changed_edges']==0 else None))
  src[edge]=edge[local]if arm=='TRAIN_SHUFFLE'else edge
  facts.append(info)
 selected=np.flatnonzero(graph.pilot_physical.numpy());rank=np.full(graph.num_edges,-1,dtype=np.int64);rank[selected]=np.arange(len(selected))
 branch=rank[src[selected]];assert(branch>=0).all()
 graph.control_branch_source=T.tensor(branch,dtype=T.long)
 return graph,facts
class Controller:
 def __init__(self,model,arm,collect=False):
  import torch as T
  assert arm in ['NORMAL','TRAIN_SHUFFLE'];self.arm=arm;self.model=model;self.collect=collect;self.phase='train';self.epoch=1;self.calls=[];self.facts=[];self.handles=[]
  def before_model(m,args):self.source=args[0].control_branch_source
  self.handles.append(model.register_forward_pre_hook(before_model))
  for layer_id,layer in enumerate(model.backbone.att_layers):
   assert layer.heads==4 and layer.out_channels==128
   def hook(module,args,layer_id=layer_id):
    x=args[0];assert x.ndim==2 and x.shape[1]==385 and len(x)==len(self.source)
    # Both arms execute the same indexing/cat path; NORMAL has identity indices.
    y=T.cat((x[:,:256],x.index_select(0,self.source)[:,256:384],x[:,384:]),dim=-1)
    if self.collect:self.calls.append(dict(layer=layer_id,before=x.detach().clone(),after=y.detach().clone(),source=self.source.detach().clone()))
    return(y,)
   self.handles.append(layer.geometry_residual.register_forward_pre_hook(hook))
 def close(self):
  for h in self.handles:h.remove()
