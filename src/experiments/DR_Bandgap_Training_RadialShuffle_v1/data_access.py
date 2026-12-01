"""Train/Validation-only cached input; Test targets inaccessible until all-seed barrier."""
import gzip,json,pathlib
from audit_utils import *
PHASE='train'
def set_phase(value):global PHASE;PHASE=value
def test_allowed():
 need(PHASE in ('test','synthetic'),'TEST_ISOLATION: Test loader/metric called during training')
def install_flow_guard():
 from bgopt3 import flow
 original_loader=flow.loader;original_metric=flow.original_test_metrics
 def loader(records,partition):
  if partition=='test':test_allowed()
  if PHASE=='test':need(partition=='test','Train/Validation cannot run in final Test phase')
  return original_loader(records,partition)
 def metric(*args,**kwargs):test_allowed();return original_metric(*args,**kwargs)
 flow.loader=loader;flow.original_test_metrics=metric
def prepared(p,T):
 need(PHASE=='train','Train data used outside training stage')
 from bgopt3.data import graph_record
 labels=read(pathlib.Path(p['prep_dir'])/'labels_train_validation.json');need(set(labels)=={'train','validation'},'Test target in training overlay')
 split=read(p['split_manifest']);out={'train':[],'validation':[]};counts={k:0 for k in out};norm=p['normalization']
 with gzip.open(p['cache_path'],'rt') as stream:
  for line in stream:
   v=json.loads(line);part=v['partition'];need(part in out,'Test graph/label in training cache')
   i=counts[part];item=labels[part][i];counts[part]+=1
   need((v['jid'],v['raw_pos'])==(item['jid'],item['raw_pos'])==(split[part+'_jids'][i],split[part+'_raw_positions'][i]),'Train/Val ID order differs')
   raw=item['raw_label'];yn=float((T.tensor(raw,dtype=T.float32)-norm['mean'])/norm['std'])
   g=graph_record(v,T);g.shuffle_id=T.tensor([item['raw_pos']],dtype=T.long)
   out[part].append((g,yn,item['jid'],raw,item['raw_pos']))
 need(counts=={'train':44578,'validation':5572},'Train/Val data incomplete')
 # Frozen stats are used verbatim. No re-fitting/recomputation of normalization.
 return out
def barrier(batch,p):
 for seed in SEEDS:
  d=pathlib.Path(batch)/'checkpoints'/('seed_'+str(seed));done=read(d/'TRAINING_COMPLETE.json')
  need(done['epochs']==300 and done['global_step']==208800 and done['seed']==seed and done['dr_radial_shuffle'] is True,'All-seed completion barrier failed')
  need(sha(d/'last.pt')==done['checkpoint_sha256'],'Final checkpoint integrity failed')
 return True
