"""Original positional records. No deduplication, JID dictionary lookup or test-label access."""
from pathlib import Path
import json,gzip,math,random,collections
from .runtime import require,read_json,digest,BASE,HOME,verify_builder
from ppaic_s1_pilot.data_protocol import ARCHIVE,stable_hash
POLICY='original_matformer_positional_rows_seed123_v1'
COUNTS={'train':44578,'validation':5572}
ARCHIVE_SHA='03e5af365067117d97c73b83fc74b86f79cdba4cc592b346f5aa2209a24c3925'

def selection(rows,reference):
    require(len(rows)==55723,'Original archive row count differs')
    ids=[r.get('jid') for r in rows]
    require(all(isinstance(j,str) and j for j in ids) and len(set(ids))==55712,'Original identifiers differ')
    order=list(range(len(rows)));random.Random(123).shuffle(order)
    chosen={'train':order[:44578],'validation':order[-11144:-5572],'test':order[-5572:]}
    for k,key in [('train','id_train'),('validation','id_val'),('test','id_test')]:
        require([ids[i] for i in chosen[k]]==reference[key],'Ordered original historical split differs: '+k)
    # Original target-filtered dat has all 55723 rows: historical default count
    # 44578 cannot result from even one fewer row. Do not inspect test targets.
    occurrence=collections.defaultdict(list)
    for i,j in enumerate(ids):occurrence[j].append(i)
    return chosen,dict(selection_policy=POLICY,raw_rows=55723,unique_jids=55712,seed=123,
        excluded_duplicate_jids=[],excluded_counts={'train':0,'validation':0,'test':0},
        duplicate_occurrences={j:v for j,v in occurrence.items() if len(v)>1},
        train_jids=[ids[i] for i in chosen['train']],validation_jids=[ids[i] for i in chosen['validation']],
        test_jids=[ids[i] for i in chosen['test']],train_raw_positions=chosen['train'],
        validation_raw_positions=chosen['validation'],unassigned_raw_position=order[44578],
        test_identifiers_only=True,historical_split_sha256=stable_hash(reference),
        identity='partition/history_position/raw_position; JID is not unique',
        target_filter_evidence='55723 archive rows and historical 44578/default0.8 imply no original rows filtered')

def inspect(directory,audit=None):
    p=Path(directory).resolve()
    require(p.parent==HOME and p.name.startswith('prepared_original_') and p.is_dir(),'Original-protocol cache required; dedup cache forbidden')
    m=read_json(p/'prepared.json');s=read_json(p/'split_manifest.json');source=read_json(p/'source_record.json')
    require(m['status']=='PASS_ORIGINAL_CACHE' and m['selection_policy']==POLICY,'Not original cache')
    require(m['train']==44578 and m['validation']==5572 and m['config']==read_json(BASE/'config.json'),'Original config/count mismatch')
    require(source==verify_builder(),'Original builder source mismatch')
    for n,sha in m['files'].items():require(Path(n).name==n and digest(p/n)==sha,'Original cache file changed')
    require(m['graph_cache_sha256']==digest(p/'graphs.jsonl.gz') and m['split_sha256']==digest(p/'split_manifest.json'),'Cache identity differs')
    require(s['selection_policy']==POLICY and not s['excluded_duplicate_jids'] and s['test_identifiers_only'],'Original split changed')
    reference=read_json(BASE/'ids_train_val_test.json')
    order=list(range(55723));random.Random(123).shuffle(order)
    require(s['train_raw_positions']==order[:44578] and s['validation_raw_positions']==order[-11144:-5572],'Raw positional order changed')
    for k,key in [('train','id_train'),('validation','id_val'),('test','id_test')]:require(s[k+'_jids']==reference[key],'Ordered IDs changed')
    if audit:
        ap=Path(audit).resolve();v=read_json(ap)
        require(HOME in ap.parents and v['status']=='PASS_ORIGINAL_CACHE_AUDIT' and v['builder_record']==source,'Original audit/source invalid')
        require(v['files']=={n:digest(p/n) for n in ('prepared.json','graphs.jsonl.gz','split_manifest.json','source_record.json','provenance.jsonl.gz')},'Original audit stale')
    return m,s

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
