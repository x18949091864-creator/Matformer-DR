"""Lossless primitive/Tensor serialization for the installed Ignite DeterministicEngine."""
def pack_engine(engine):
 d=dict(engine.state_dict())
 rng=d.get('rng_states')
 if rng is not None:
  rng=list(rng)
  if len(rng)>2:
   n=rng[2];rng[2]=[n[0],n[1].tolist(),int(n[2]),int(n[3]),float(n[4])]
  d['rng_states']=rng
 return d
def unpack_engine(saved):
 import numpy as np
 d=dict(saved);rng=d.get('rng_states')
 if rng is not None:
  rng=list(rng)
  if len(rng)>2:
   n=rng[2];rng[2]=(n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4])
  d['rng_states']=rng
 return d
