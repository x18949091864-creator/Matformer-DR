"""Lossless primitive encoding of actual Ignite state_dict; weights_only stays True."""
import copy
from .runtime import require
def pack_engine(engine):
    state=dict(engine.state_dict())
    rng=list(state['rng_states'])
    require(len(rng)==3 and len(rng[2])==5,'Unreviewed Ignite RNG schema')
    ns=rng[2]
    rng[2]=[ns[0],ns[1].tolist(),int(ns[2]),int(ns[3]),float(ns[4])]
    state['rng_states']=rng
    return state
def unpack_engine(saved):
    import numpy as np
    state=dict(saved);rng=list(state['rng_states']);ns=rng[2]
    require(isinstance(ns[1],list) and len(ns[1])==624,'Invalid serialized NumPy MT19937 state')
    rng[2]=(ns[0],np.asarray(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4])
    state['rng_states']=rng
    return state
