"""Frozen authority resolution, label-free split audit, and strict Batch validation."""
import csv,datetime,json,os,pathlib,shutil,sys
from zoneinfo import ZoneInfo
from audit_utils import *
P2=ROOT/'experiments/DR_InferenceTime_RadialShuffle_Bandgap_v1'
V2=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/dr_paired_inference_radial_shuffle_bandgap_v2_runs/batch_20261102_170841_849323'))
def source_files():return {str(q):sha(q) for q in CODE.rglob('*') if q.is_file() and q.suffix in ('.py','.sh','.md')}
def verify(p,stage='train'):
 need(p['experiment_name']=='DR-TrainingRadialShuffle Bandgap OPT v1' and p['seeds']==list(SEEDS),'Wrong experiment')
 need(p['dr_radial_shuffle'] is True and p['epochs']==300,'Mask/protocol changed')
 need(p['project_root']==str(ROOT) and p['code_dir']==str(CODE) and p['output_root']==str(OUT),'Path identity changed')
 batch_path(p['batch_dir'])
 for q,h in p['authority_sha256'].items():need(sha(q)==h,'Frozen original authority changed: '+q)
 for q,h in p.get('code_sha256',{}).items():need(sha(q)==h,'Mask source changed; resume refused: '+q)
 if stage=='test':
  for b in p['bindings'].values():need(sha(b['prediction'])==b['prediction_sha256'],'Original prediction hash mismatch')
  need(sha(p['archive_path'])==p['archive_sha256'],'Original Test archive changed')
 return p
def read_protocol(batch,stage='train'):
 p=read(batch_path(batch)/'PROTOCOL.json');verify(p,stage);sys.path[:0]=[p['dr_code'],str(ROOT),str(CODE)];return p
def identity_audit(p):
 split=read(p['split_manifest']);labels=read(pathlib.Path(p['prep_dir'])/'labels_train_validation.json')
 need(set(labels)=={'train','validation'},'Training overlay contains Test labels')
 result={}
 for seed in SEEDS:
  original=p['original_protocols'][str(seed)]
  need(original['split_sha256']==sha(p['split_manifest']) and original['normalization']==split['normalization'],'Original seed data identity differs')
  records={}
  for part in ('train','validation','test'):
   rows=list(zip(split[part+'_jids'],split[part+'_raw_positions']))
   need(len(rows)==len(set(rows)),'Duplicate IDs/positions')
   if part!='test':need(rows==[(r['jid'],r['raw_pos']) for r in labels[part]],'Train/Validation label-row identity differs')
   records[part]=dict(count=len(rows),ordered_id_raw_pos_sha256=digest(rows),targets_accessed=(part!='test'))
  need([records[k]['count'] for k in ('train','validation','test')]==[44578,5572,5572],'Original split counts differ')
  result[str(seed)]=dict(partitions=records,normalization=split['normalization'],normalization_sha256=digest(split['normalization']),split_sha256=sha(p['split_manifest']),preprocessing_graph_sha256=p['cache_sha256'],test_labels_read=False)
 return result
def create_batch():
 need(ROOT.is_dir() and ROOT.resolve()==ROOT and os.access(ROOT,os.R_OK|os.W_OK),'Project root not canonical/RW')
 CODE.mkdir(exist_ok=True);(CODE/'generated').mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
 need(OUT.resolve()==OUT and os.access(OUT,os.R_OK|os.W_OK),'Output root redirected/not RW')
 old=read(P2/'PROTOCOL.json');spec=pathlib.Path(old['dr_code'])/'protocol_v3.json';base=read(spec);meta=read(old['task_meta'])
 identity_text=(P2/'BANDGAP_DR_IDENTITY_AUDIT.md').read_text();bindings=json.loads(identity_text[identity_text.index('{'):]);need(bindings==old['bindings'],'DR bindings disagree')
 recent=read(V2/'PROTOCOL.json');done=read(V2/'COMPLETE.json')
 need(done['status']=='COMPLETE_PAIRED_RADIALSHUFFLE_V2' and recent['bindings']==bindings,'RadialShuffle cross-reference incomplete/foreign')
 for name in ('PROTOCOL.json','SOURCE_HASH_MANIFEST.json','TEST_IDENTITY_AUDIT.json'):
  need(sha(V2/name)==done['outputs'][name],'RadialShuffle reference metadata changed')
 audit=read(V2/'TEST_IDENTITY_AUDIT.json');need(all(r['rows']==5572 and r['checkpoint_sha256']==bindings[str(r['seed'])]['checkpoint_sha256'] for r in audit),'Cross-reference seed/checkpoint identity differs')
 originals={};authority={};checkpoint_sizes=[]
 for seed in SEEDS:
  b=bindings[str(seed)];cfg=read(b['config']);pr=cfg['protocol'];run=pathlib.Path(b['run_dir'])
  need(pr['arm']=='dr' and pr['training_seed']==seed and pr['epochs']==300 and pr['total_steps']==208800 and pr['formal_Test_checkpoint']=='FINAL_EPOCH300_ONLY','Original DR protocol not identified')
  need(read(run/'completed.json')['epochs']==300 and read(run/'latest.json')['sha256']==b['checkpoint_sha256'],'Original final record mismatch')
  need(sha(b['checkpoint'])==b['checkpoint_sha256'],'Original checkpoint byte hash mismatch')
  originals[str(seed)]=pr;checkpoint_sizes.append(pathlib.Path(b['checkpoint']).stat().st_size)
  for q in (pathlib.Path(b['config']),run/'completed.json',run/'latest.json',run/'source_record.json',pathlib.Path(b['checkpoint'])):authority[str(q)]=sha(q)
  record=read(run/'source_record.json')['full_sources']
  for name,h in record['sources'].items():q=pathlib.Path(old['dr_code'])/'bgopt3'/name;need(sha(q)==h,'Original train source mismatch');authority[str(q)]=h
  for name,h in record['code_assets'].items():q=pathlib.Path(old['dr_code'])/name;need(sha(q)==h,'Original code asset mismatch');authority[str(q)]=h
 for q in (spec,P2/'PROTOCOL.json',P2/'adapter.py',P2/'BANDGAP_DR_IDENTITY_AUDIT.md',pathlib.Path(old['task_meta']),pathlib.Path(old['split_manifest'])):authority[str(q)]=sha(q)
 prep=pathlib.Path(old['task_meta']).parent
 for name in ('labels_train_validation.json','task_config.json','BANDGAP_DATA_AUDIT.json'):authority[str(prep/name)]=sha(prep/name)
 cache=pathlib.Path(meta['graph_cache_path']);need(sha(cache)==meta['graph_cache_sha256'],'Train/Validation graph cache mismatch');authority[str(cache)]=meta['graph_cache_sha256']
 # Original source graph includes transitive DR/model/preprocessor/library code.
 for q,h in old['source_sha256'].items():
  if q.endswith('.py'):need(sha(q)==h,'Frozen transitive source changed');authority[q]=h
 for q in (V2/'PROTOCOL.json',V2/'SOURCE_HASH_MANIFEST.json',V2/'TEST_IDENTITY_AUDIT.json',V2/'COMPLETE.json'):authority[str(q)]=sha(q)
 # Test labels/prediction files/archive are not opened: only immutable declarations.
 batch=OUT/('batch_'+datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f'));batch.mkdir(exist_ok=False)
 for name in ('configs','checkpoints','logs','predictions','results','tests','runtime'):(batch/name).mkdir()
 estimated=max(checkpoint_sizes)*3*3+512*1024**2 # last/best/atomic temporary per seed + measured-scale receipts/order/tests
 budget=int(estimated*1.5)
 p=dict(experiment_name='DR-TrainingRadialShuffle Bandgap OPT v1',project_root=str(ROOT),code_dir=str(CODE),output_root=str(OUT),batch_dir=str(batch),seeds=list(SEEDS),epochs=300,dr_radial_shuffle=True,bindings=bindings,original_protocols=originals,dr_code=old['dr_code'],p2_dir=str(P2),prep_dir=str(prep),split_manifest=old['split_manifest'],normalization=meta['normalization'],cache_path=str(cache),cache_sha256=meta['graph_cache_sha256'],archive_path=meta['archive_path'],archive_sha256=meta['archive_sha256'],authority_sha256=authority,code_sha256={},gpu_uuid=GPU,created=now(),storage=dict(original_full_state_sizes=checkpoint_sizes,estimated_bytes=estimated,required_free_bytes=budget,formula='3 seeds x (last + best + atomic temporary) x max original state bytes +512MiB receipts/smoke/order/logs; then1.5x margin',rolling_updates='Only same-Batch canonical last.pt/best_val.pt atomically replaced as requested. No deletion/GC. Interrupted temporary files retained.'),historical_reproduction_status='INCONCLUSIVE',test_labels_accessed=False,checkpoint_selection='FINAL_EPOCH300_ONLY',sampler='Original Ignite ReproducibleBatchSampler / RandomSampler(generator=None); effective default CPU generator + engine epoch state saved, no new seed rule',amp=False)
 need(shutil.disk_usage(OUT).free>=budget,'Insufficient measured checkpoint/output budget')
 write(batch/'PROTOCOL.json',p,batch,True);write(batch/'SPLIT_IDENTITY_AUDIT.json',identity_audit(p),batch,True)
 for seed in SEEDS:write(batch/'configs'/('seed_'+str(seed)+'.json'),dict(seed=seed,dr_radial_shuffle=True,authority_protocol=originals[str(seed)],effective_output_dir=str(batch/'checkpoints'/('seed_'+str(seed))),checkpoint_selection='FINAL_EPOCH300_ONLY',normalization=p['normalization']),batch,True)
 write(batch/'training_state.json',dict(status='PREFLIGHT',seeds={str(s):'NOT_STARTED' for s in SEEDS}),batch)
 write(batch/'test_state.json',dict(status='BLOCKED_UNTIL_ALL_THREE_TRAINED',test_labels_accessed=False),batch)
 fe=ROOT/'experiments/DR_RadialShuffle_FE_JARVIS_v1/model.py'
 p['authority_sha256'][str(fe)]=sha(fe)
 p['shuffle_definition']=dict(reference=str(fe),sha256=sha(fe),object='full128 radial vector in DR slots[256:384]',train='per forward CPU RNG',eval='SHA256 RS-eval-v1:seed:raw_pos',reciprocal_pairs=True,shared_all_layers=True,scalar_slot_unchanged=True)
 write(batch/'PROTOCOL.json',p,batch)
 return batch,p
