from pathlib import Path
import gzip,json,math
from .common import require,read_json,digest,inspect_cache
COUNTS={"train":44578,"validation":5572}
def inspect(directory,audit=None):return inspect_cache(directory,audit)

def load_prepared(directory,audit=None,subset=False):
    import torch
    from torch_geometric.data import Data
    import numpy as np
    p=Path(directory).resolve();m,s=inspect(p,audit)
    norm=s['normalization'];require(norm['ddof']==0 and math.isfinite(norm['mean']) and math.isfinite(norm['std']) and norm['std']>0,'Invalid normalization')
    splits={k:[] for k in COUNTS};n={k:0 for k in COUNTS};labels=[]
    with gzip.open(p/'graphs.jsonl.gz','rt') as f:
        for line in f:
            v=json.loads(line);k=v['partition'];require(k in COUNTS,'Test graph/target forbidden')
            i=n[k];require(i<COUNTS[k] and v['jid']==s[k+'_jids'][i] and v['raw_pos']==s[k+'_raw_positions'][i],'Cache position/JID mismatch')
            n[k]+=1
            require(math.isfinite(v['raw_label']) and v['label']==float((torch.tensor(v['raw_label'],dtype=torch.float32)-norm['mean'])/norm['std']),'Invalid cache target')
            if k=='train':labels.append(v['raw_label'])
            if subset and len(splits[k])>=(64 if k=='train' else 16):continue
            x=torch.tensor(v['x'],dtype=torch.float32);ei=torch.tensor(v['edge_index'],dtype=torch.long);ea=torch.tensor(v['edge_attr'],dtype=torch.float32)
            origin=torch.tensor(v['origin'],dtype=torch.long)
            require(x.ndim==2 and x.shape[1]==92 and ei.shape[0]==2 and ea.shape==(ei.shape[1],3) and origin.shape==(ei.shape[1],),'Graph dimensions differ')
            require(torch.isfinite(x).all() and torch.isfinite(ea).all() and ei.min()>=0 and ei.max()<len(x),'Invalid cache tensor')
            require(((origin>=1)&(origin<=3)).all(),'Unknown origin')
            # Neither frozen A0 nor dense radial candidate reads d/a values.
            g=Data(x=x,edge_index=ei,edge_attr=ea,pilot_geo=torch.zeros((len(ea),1)),pilot_gate=torch.zeros(len(ea)),pilot_physical=origin==1)
            splits[k].append((g,float(v['label']),v['jid'],float(v['raw_label'])))
    require(n==COUNTS,'Incomplete full cache')
    y=np.asarray(labels,dtype=float)
    require(abs(float(y.mean())-norm['mean'])<1e-12 and abs(float(y.std(ddof=0))-norm['std'])<1e-12,'Normalization not full-train only')
    return splits,m,norm
