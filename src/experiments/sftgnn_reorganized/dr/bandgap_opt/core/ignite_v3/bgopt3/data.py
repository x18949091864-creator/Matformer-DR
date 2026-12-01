"""Read-only geometric-cache reuse with position-keyed OPT labels; never build graphs."""
import gzip,json,math
from pathlib import Path
from .runtime import require,read_json,digest,PREP,CODE,GRAPH_CACHE,TARGET,verify_sources
def inspect(directory,audit=None):
    require(Path(directory).resolve()==PREP,'Wrong Bandgap data overlay')
    if audit is not None:require(Path(audit).resolve()==PREP/'BANDGAP_DATA_AUDIT.json','Wrong data audit')
    verify_sources()
    m=read_json(PREP/'TASK_DATA.json');s=read_json(PREP/'split_manifest.json')
    require(m['status']=='PASS_BANDGAP_LABEL_OVERLAY' and m['target']==TARGET and m['units']=='eV','Wrong task')
    require(m['split_sha256']==digest(PREP/'split_manifest.json') and m['labels_sha256']==digest(PREP/'labels_train_validation.json'),'Bandgap labels/split changed')
    require(m['config_sha256']==digest(PREP/'task_config.json'),'Task config changed')
    from ppaic_s1_full.original_protocol.data import inspect as formation_inspect
    old,oldsplit=formation_inspect(GRAPH_CACHE,GRAPH_CACHE/'audit/full_cache_audit.json')
    require(m['graph_cache_sha256']==old['graph_cache_sha256'],'Geometry identity changed')
    require(s['split_seed']==123 and s['target']==TARGET and s['test_targets_not_persisted'],'Split/task mismatch')
    for k in ('train','validation'):
        require(s[k+'_raw_positions']==oldsplit[k+'_raw_positions'] and s[k+'_jids']==oldsplit[k+'_jids'],'Original positional identity changed')
    config=read_json(PREP/'task_config.json')
    expected=read_json(CODE/'protocol_v3.json')['task_config']
    require(config==expected,'Unapproved task configuration difference')
    require(config['epochs']==300 and config['learning_rate']==.0008 and config['batch_size']==64,'Wrong original OPT300 hyperparameters')
    return dict(m,config=config),s
def graph_record(v,T):
    from torch_geometric.data import Data
    ea=T.as_tensor(v['edge_attr'],dtype=T.float32);e=len(ea)
    x=T.as_tensor(v['x'],dtype=T.float32);ei=T.as_tensor(v['edge_index'],dtype=T.long)
    origin=T.as_tensor(v['origin'],dtype=T.long)
    require(x.ndim==2 and x.shape[1]==92 and ei.shape==(2,e) and ea.shape==(e,3),'Cached graph shape differs')
    require(T.isfinite(x).all().item() and T.isfinite(ea).all().item() and ei.min()>=0 and ei.max()<len(x),'Invalid cached geometry')
    require(origin.shape==(e,) and ((origin>=1)&(origin<=3)).all().item(),'Unknown cached edge origin')
    return Data(x=x,edge_index=ei,edge_attr=ea,pilot_geo=T.zeros(e,1),pilot_gate=T.zeros(e),pilot_physical=origin==1)
def load_prepared(directory,audit=None,subset=False):
    import torch as T
    import numpy as np
    m,s=inspect(directory,audit)
    labels=read_json(PREP/'labels_train_validation.json');norm=s['normalization']
    require(set(labels)=={'train','validation'},'Test labels in training overlay')
    y=np.asarray([v['raw_label'] for v in labels['train']],dtype=float)
    require(len(y)==44578 and float(y.mean())==norm['mean'] and float(y.std(ddof=0))==norm['std'] and norm['ddof']==0 and norm['std']>0,'Normalization not training-only')
    out={k:[] for k in labels};counts={k:0 for k in labels}
    with gzip.open(GRAPH_CACHE/'graphs.jsonl.gz','rt') as f:
        for line in f:
            v=json.loads(line);k=v['partition']
            require(k in labels,'Test graph unexpectedly in training cache')
            i=counts[k];counts[k]+=1
            item=labels[k][i]
            require(v['raw_pos']==item['raw_pos']==s[k+'_raw_positions'][i] and v['jid']==item['jid']==s[k+'_jids'][i],'Position/JID/target association changed')
            raw=item['raw_label']
            require(type(raw) is float and math.isfinite(raw) and raw>=0,'Invalid OPT target; zero is valid')
            if subset and len(out[k])>=(64 if k=='train' else 68):continue
            g=graph_record(v,T)
            yn=float((T.tensor(raw,dtype=T.float32)-norm['mean'])/norm['std'])
            out[k].append((g,yn,item['jid'],raw,item['raw_pos']))
    require(counts=={'train':44578,'validation':5572},'Incomplete graph-label coverage')
    if subset:require([len(out[k]) for k in ('train','validation')]==[64,68],'CPU fixture counts')
    return out,m,norm
def validation_stream(T,normalization):
    labels=read_json(PREP/'labels_train_validation.json')['validation'];n=0
    with gzip.open(GRAPH_CACHE/'graphs.jsonl.gz','rt') as f:
        for line in f:
            v=json.loads(line)
            if v['partition']!='validation':continue
            item=labels[n];require(item['raw_pos']==v['raw_pos'] and item['jid']==v['jid'],'Validation identity differs')
            if n<5572:
                y=float((T.tensor(item['raw_label'],dtype=T.float32)-normalization['mean'])/normalization['std'])
                yield graph_record(v,T),dict(raw_pos=item['raw_pos'],jid=item['jid'],target=item['raw_label']),y
            n+=1
    require(n==5572,'Validation coverage changed')
