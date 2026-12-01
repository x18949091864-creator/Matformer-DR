"""Freeze input bindings and bounded train-only CPU fixture; no torch import."""
from pathlib import Path
import json,hashlib,copy,csv,datetime,time,shutil
R=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1'));O=R/'12_mp_fe_radial_shuffle_control'
B=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'mp_fe_five_task_batch32_v1_runs/batch_20261105_182955_857701'))
CODE=Path(__import__('matformer_public.paths', fromlist=['location']).location('src', 'experiments/MP_FE_FiveTask_Batch32_v1'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 with p.open('x',encoding='utf-8')as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')
def main():
 p=json.loads((B/'MP_TRAINING_PROTOCOL.json').read_text());assert p['execution']['train_samples_per_epoch']==60000 and p['execution']['optimizer_updates_total500']==937500
 selected=[]
 with (B/'data/FE_train.jsonl').open()as f:
  for i,line in enumerate(f):
   x=json.loads(line)
   if len(x['atoms']['elements'])<=32:selected.append(dict(x,train_overlay_index=i))
   if len(selected)==4:break
 # Outcome-independent size-bounded first-four rule, frozen before new model forward.
 dump(O/'CPU_SAMPLE_FREEZE.json',dict(selection_rule='First4 Train overlay records with atom_count<=32; no performance/residual criteria; CPU fixture repeats them to fill bounded physical batches, never alters formal60000 IDs',records=selected,source=str(B/'data/FE_train.jsonl'),source_SHA256=sha(B/'data/FE_train.jsonl'),Test_accessed=False))
 sources={}
 def add(q,h=None):
  q=Path(q);assert q.is_file();v=sha(q);assert not h or h==v,(str(q),h,v);sources[str(q)]={'bytes':q.stat().st_size,'sha256':v}
 manifest=json.loads((R/'00_frozen_evidence/SOURCE_MANIFEST.json').read_text())
 historical=[]
 for x in manifest['checkpoint_models']:
  if x['architecture']!='A2-Dense-Radial-Control' or x['seed']not in [123,42,2025]:continue
  for k in ['checkpoint_path','completion_path','config_path','receipt_path']:add(x[k])
  assert sha(x['checkpoint_path'])==x['checkpoint_sha256']
  root=Path(x['checkpoint_path']).parent;attemptroot=root.parents[1]/'manual_tasks_v1'/x['tag']
  init_candidates=[]
  for d in [root,attemptroot]:
   if d.exists():
    for q in d.rglob('*'):
     if q.is_file()and any(a in q.name.lower()for a in ['initial','init_state','epoch_000','epoch0']):init_candidates.append(str(q))
  runtimes=list(attemptroot.glob('attempt_*/RUNTIME_ENVIRONMENT.json'))
  environment=[]
  for q in runtimes:
   add(q);environment.append(dict(path=str(q),value=json.loads(q.read_text())))
  historical.append(dict(seed=x['seed'],task=x['tag'],epoch=x['epoch'],global_step=x['global_step'],checkpoint=x['checkpoint_path'],checkpoint_sha256=x['checkpoint_sha256'],committed_final_valid=True,initialization_artifacts_in_formal_task_namespaces=init_candidates,formal_task_namespace_search=[str(root),str(attemptroot)],runtime_records=environment,initialization_identity_to_new_execution='NOT_PROVEN: no contemporaneous full initial-state+post-init RNG digest bound to the saved historical run; seed and source replay alone not accepted as strict pairing'))
 for n in ['train.py','checkpoint.py','models.py','data.py','engine_state.py','finite_check.py','runtime_env.py','common.py','gpu_guard.py','seed2025_supplement_v1/seed2025_dr_model.py'] :add(CODE/n)
 for q,h in p['authority'].items():add(q,h)
 for q,h in p['normalization_hashes'].items():add(q,h)
 # No Test labels loaded: hash of file bytes only plus frozen membership count.
 for q,h in p['data_hashes'].items():add(q,h)
 for q in [R/'11_cms_paper_draft_and_gap_review/CMS_MINIMUM_ADDITIONAL_EXPERIMENT_DECISION.md',R/'11_cms_paper_draft_and_gap_review/CMS_SUBMISSION_READINESS_ACCEPTANCE.json',R/'06_jarvis_mechanism_readiness/JARVIS_ABLATION_COMPARABILITY_MATRIX.csv',R/'08_jarvis_fe_final500_pair_audit/JARVIS_FE_FINAL_ACCEPTANCE.json',R/'09_jarvis_fe_mechanism/analysis_20261118T081225Z_1794989545155300695/JARVIS_FE_MECHANISM_FINAL_ACCEPTANCE.json'] :add(q)
 audit=dict(decision='B_SIX_NEW_MATCHED_RUNS',seeds=[123,42,2025],historical=historical,reason='Historical runs remain valid performance evidence, but original initial-state/RNG and exact new execution pairing cannot be certified. New paired init snapshots make the control comparison explicit; this is not a claim historical models were invalid.',no_old_checkpoint_used_for_new_training=True)
 dump(O/'HISTORICAL_PAIRABILITY.json',audit)
 freeze=dict(schema='MP_FE_RADIAL_CORRESPONDENCE_PREREG_V1',decision='B',seeds=[123,42,2025],arms=['NORMAL','TRAIN_SHUFFLE'],model='A2-Dense-Radial-Control',parameters=3026881,dimensions=dict(layers=5,heads=4,input=385,hidden=32,output_per_head=128),training=p['shared_config'],model_config=p['model_config'],execution=p['execution'],normalization=p['normalization']['FE'],train=60000,validation=5000,test=4239,selection='FINAL_EPOCH500',optimizer_steps_per_epoch=1875,optimizer_steps_total=937500,gradient_clipping='NONE in frozen Ignite trainer; do not add',GPU_UUID=p['gpu_uuid'],shared_lock=__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/.dr_multiseed_gpu1.lock'),original_protocol=str(B/'MP_TRAINING_PROTOCOL.json'),original_protocol_SHA256=sha(B/'MP_TRAINING_PROTOCOL.json'),split_SHA256=p['split_source_hashes']['FE'],source_bindings=sources,formal_runs_created=False,GPU_execution_authorized_this_stage=False,Test_entry='Not implemented or run in this stage; full6-run completion barrier and separately authorized Final500 evaluation required')
 dump(O/'TRAINING_PROTOCOL_FREEZE.json',freeze)
 root=O/'cpu_artifacts';b=root/('attempt_'+str(time.time_ns()));b.mkdir()
 cp=copy.deepcopy(p);cp['batch_dir']=str(b);cp['immutable_graph_cache_roots']=[str(B/'graph_cache')]+p.get('immutable_graph_cache_roots',[])
 # Inputs remain bound to original immutable files; graph fixtures only use Train overlays.
 cp['radial_control']={'policy':'MP_FE_RECIPROCAL_LOCAL_PCG64_V1','pair_id':'CPU_BOUNDED_FIXTURE','arm':'TRAIN_SHUFFLE','seed':123,'split_sha256':p['split_source_hashes']['FE']}
 dump(b/'MP_TRAINING_PROTOCOL.json',cp)
 (b/'audit').mkdir();shutil.copy2(B/'audit/COMPRESSED_CACHE_INDEX.json',b/'audit/COMPRESSED_CACHE_INDEX.json');shutil.copy2(B/'GENERATED_SOURCE_REGISTRY.json',b/'GENERATED_SOURCE_REGISTRY.json')
 dump(O/'CPU_ATTEMPT_BINDING.json',dict(path=str(b),snapshot_code_hashes={str(q):sha(q)for q in (O/'code').glob('*.py')}))
 print('S12_INPUTS_FROZEN',str(b),'sample',[(x['id'],len(x['atoms']['elements']))for x in selected],flush=True)
if __name__=='__main__':main()
