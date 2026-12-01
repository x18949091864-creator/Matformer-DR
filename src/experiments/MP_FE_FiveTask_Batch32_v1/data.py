"""Identical original graphs; DR-only provenance metadata, no target split mixing."""
import pathlib,json,torch,os,gzip,hashlib
from torch.utils.data import Dataset,DataLoader
from torch_geometric.data import Batch
from common import *
PHASE='train'
_LOOKUP=None
_CACHE_INDEX=None
def phase(x):
 global PHASE;PHASE=x
def read_records(p,task,part,limit=None):
 need(part in ['train','validation','test'],'Wrong partition')
 if part=='test':need(PHASE=='test','TEST_ISOLATION: labels inaccessible')
 if PHASE=='test':need(part=='test','Non-Test load in Test phase')
 path=pathlib.Path(p['batch_dir'])/'data'/f'{task}_{part}.jsonl'
 if part!='test' and part in p.get('external_train_partitions',{}):
  path=pathlib.Path(p['external_train_partitions'][part])
 need(sha(path)==p['data_hashes'][str(path)],'Data overlay changed')
 out=[]
 with path.open() as f:
  for line in f:
   out.append(json.loads(line))
   if limit and len(out)>=limit:break
 return out
def graph(item,p,cache=True):
 global _LOOKUP,_CACHE_INDEX
 from jarvis.core.atoms import Atoms
 from ppaic_s1_pilot.provenance import trace_graph
 from matformer.graphs import PygStructureDataset
 from torch_geometric.data import Data
 cachepath=pathlib.Path(p['batch_dir'])/'graph_cache'/('raw_'+str(item['raw_pos'])+'.json.gz')
 if cache and not cachepath.exists():
  for root in p.get('immutable_graph_cache_roots',[]):
   candidate=pathlib.Path(root)/cachepath.name
   if candidate.is_file():cachepath=candidate;break
 if cache and cachepath.exists():
  raw=gzip.decompress(cachepath.read_bytes());d=json.loads(raw)
  if _CACHE_INDEX is None:_CACHE_INDEX=read(pathlib.Path(p['batch_dir'])/'audit/COMPRESSED_CACHE_INDEX.json')
  entry=_CACHE_INDEX.get(str(item['raw_pos']))
  if entry is not None:need(hashlib.sha256(raw).hexdigest()==entry['plain_sha256'],'Archived graph payload SHA changed')
  elif 'graph_payload_sha256' in d:need(d['graph_payload_sha256']==digest({k:d[k] for k in ['x','edge_index','edge_attr','physical']}),'Generated graph payload changed')
  need(d['source_atoms_sha']==digest(item['atoms']),'Graph cache source mismatch')
  g=Data(x=torch.tensor(d['x'],dtype=torch.float32),edge_index=torch.tensor(d['edge_index'],dtype=torch.long),edge_attr=torch.tensor(d['edge_attr'],dtype=torch.float32),pilot_physical=torch.tensor(d['physical'],dtype=torch.bool))
 else:
  g,trace=trace_graph(Atoms.from_dict(item['atoms']))
  if _LOOKUP is None:_LOOKUP=PygStructureDataset._get_attribute_lookup('cgcnn')
  lookup=_LOOKUP
  g.x=torch.as_tensor(lookup[g.x.to(torch.int64).reshape(-1).numpy()],dtype=torch.float32)
  g.pilot_physical=g.pilot_origin==1
  if cache:
   d=dict(source_atoms_sha=digest(item['atoms']),x=g.x.tolist(),edge_index=g.edge_index.tolist(),edge_attr=g.edge_attr.tolist(),physical=g.pilot_physical.tolist(),trace=trace)
   d['graph_payload_sha256']=digest({k:d[k] for k in ['x','edge_index','edge_attr','physical']})
   atomic_bytes(cachepath,gzip.compress((json.dumps(d)+'\n').encode(),compresslevel=6,mtime=0),p['batch_dir'])
 g=Data(x=g.x,edge_index=g.edge_index,edge_attr=g.edge_attr,pilot_physical=g.pilot_physical)
 g.pilot_geo=torch.zeros(g.num_edges,1);g.pilot_gate=torch.zeros(g.num_edges)
 need(g.x.shape[1]==92 and torch.isfinite(g.x).all() and torch.isfinite(g.edge_attr).all(),'Invalid graph')
 return g
class Records(Dataset):
 def __init__(self,records,p,norm,fixture=False):self.records=records;self.p=p;self.norm=norm;self.fixture=fixture
 def __len__(self):return len(self.records)
 def __getitem__(self,i):
  context=None
  if isinstance(i,(tuple,list)):i,group,size,micro,count=i;context=dict(group_id=group,group_size=size,micro_index=micro,micro_count=count)
  r=self.records[i]
  if self.fixture:g,raw,mid,pos=r
  else:g=graph(r,self.p);raw=r['target'];mid=r['id'];pos=r['raw_pos']
  y=float((torch.tensor(raw,dtype=torch.float32)-self.norm['mean'])/self.norm['std'])
  return g,y,dict(index=i,id=mid,raw_pos=pos,target=raw,accumulation=context)
def collate(rr):return Batch.from_data_list([r[0] for r in rr]),torch.tensor([r[1] for r in rr],dtype=torch.float32),[r[2] for r in rr]
def loader(records,p,norm,part,fixture=False,drop_last=True):
 if part=='test':raise RuntimeError('TEST_ISOLATION: no automatic Test implementation in FE five-task entry')
 return DataLoader(Records(records,p,norm,fixture),batch_size=32,shuffle=part=='train',drop_last=True,num_workers=8,pin_memory=False,collate_fn=collate,persistent_workers=False,prefetch_factor=2)

def barrier(p):return training_barrier(p)
