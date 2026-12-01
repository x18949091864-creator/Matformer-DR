"""CPU stdlib final independent source/hash/static checks, no formal mode."""
from pathlib import Path
import ast,csv,datetime,hashlib,json,os,subprocess,sys,shutil
O=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1/12_mp_fe_radial_shuffle_control'));R=O.parent
PY=__import__('matformer_public.paths', fromlist=['location']).location('lab', 'matformer_env/bin/python')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(name,x):
 with (O/name).open('x',encoding='utf-8')as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
F=read(O/'TRAINING_PROTOCOL_FREEZE.json');sources={}
def bind(p,expected=None,role='read-only source'):
 p=Path(p);assert p.is_file(),str(p);h=sha(p)
 if expected:assert expected==h,'Source hash mismatch: '+str(p)
 sources[str(p)]=dict(SHA256=h,bytes=p.stat().st_size,role=role);return h
for p,x in F['source_bindings'].items():bind(p,x['sha256'],'original frozen source/input/checkpoint or prior audit')
csv.field_size_limit(100000000)
models=[]
for x in csv.DictReader((R/'00_frozen_evidence/CHECKPOINT_SHA256.csv').open()):
 for path,hashcol in [('checkpoint_path','checkpoint_sha256'),('config_path','config_file_sha256'),('receipt_path','receipt_sha256')]:
  if x.get(path):bind(x[path],x.get(hashcol)or None,'Stage0 model source identity; failed model remains failed')
 for path in ['completion_path','failure_audit_path']:
  if x.get(path):bind(x[path],role='Original completion/failure evidence')
 models.append(dict(tag=x['tag'],status=x['status'],epoch=x['epoch'],global_step=x['global_step'],checkpoint_path=x['checkpoint_path'],checkpoint_SHA256=x['checkpoint_sha256'],configuration=x['config_path'],source_index='00_frozen_evidence/CHECKPOINT_SHA256.csv',no_weight_load_or_edit=True))
put('HISTORICAL_MODEL_SOURCE_VERIFICATION.json',{'models':models,'valid_paired_seeds':[123,42,2025],'Matformer3407_role':'FAILED excluded','DR3407_role':'descriptive extra','status':'IDENTITIES_REVERIFIED_NOT_NEW_GPU_AUDIT'})
for x in read(O/'CANDIDATE_LABEL_AVAILABILITY.json'):bind(x['archive'],x['archive_SHA256'],'Exact original archive; data availability not a trained model')
for x in read(O/'MULTITASK_CONFIG_TARGET_BINDINGS.json'):bind(x['path'],x['SHA256'],'Historical target-bound configuration, not proof of completed training')
for x in read(O/'HISTORICAL_GPU_TIMING_EVIDENCE.json'):bind(x['path'],role='Committed500epoch timing rows')
prior=['00_frozen_evidence/FREEZE_ACCEPTANCE.json','00_frozen_evidence/CHECKPOINT_SHA256.csv','00_frozen_evidence/TEST_ASSET_AUDIT.csv','00_frozen_evidence/EXPERIMENT_SUMMARY.csv','00_frozen_evidence/PROVENANCE_GAPS.md','01_radial_distance/DR_TENSOR_SEMANTICS.md','01_radial_distance/RADIAL_EXTRACTION_AUDIT.json','02_layer_response/MECHANISM_02_FINAL_ACCEPTANCE.json','03_local_environment/MECHANISM_03_FINAL_ACCEPTANCE.json','03_local_environment/COORDINATION_DEFINITION.md','04_paper_evidence_audit/FINAL_EVIDENCE_AUDIT.json','06_jarvis_mechanism_readiness/JARVIS_ABLATION_COMPARABILITY_MATRIX.csv','06_jarvis_mechanism_readiness/FORMAL_EXPERIMENT_ASSET_BINDINGS.csv','08_jarvis_fe_final500_pair_audit/JARVIS_FE_FINAL_ACCEPTANCE.json','11_cms_paper_draft_and_gap_review/CMS_EVIDENCE_MASTER_TABLE.csv','11_cms_paper_draft_and_gap_review/CMS_EXPERIMENT_COST_AND_PRIORITY.csv','11_cms_paper_draft_and_gap_review/CMS_MINIMUM_ADDITIONAL_EXPERIMENT_DECISION.md','11_cms_paper_draft_and_gap_review/CMS_NOVELTY_AND_SUBMISSION_FIT_REVIEW.md']
missing_optional=[]
for p in prior:
 if (R/p).is_file():bind(R/p,role='Prior formal audit/method/report; original conclusions unchanged')
 else:missing_optional.append(p)
ignite=Path(PY).parent.parent/'lib/python3.10/site-packages/ignite/engine/deterministic.py';bind(ignite,role='Installed actual DeterministicEngine DataLoader recovery source')
stage_status={}
for p in prior:
 if (R/p).is_file()and p.endswith('.json'):
  d=read(R/p)
  if 'status'in d:stage_status[p]=d['status']
assert stage_status['00_frozen_evidence/FREEZE_ACCEPTANCE.json']=='MECHANISM_STAGE0_FREEZE_PASS'
assert stage_status['02_layer_response/MECHANISM_02_FINAL_ACCEPTANCE.json']=='MECHANISM_STAGE2_FINAL_PASS'
assert stage_status['03_local_environment/MECHANISM_03_FINAL_ACCEPTANCE.json']=='MECHANISM_STAGE3_FINAL_PASS'
# Stage04 INCONCLUSIVE is deliberately preserved; Stage08 supplies later FE evidence.
put('SOURCE_SHA256_MANIFEST.json',{'created_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Stage12 original read-only sources rehashed; no model/label rewrite','sources':sources,'prior_statuses_preserved':stage_status,'missing_optional_named_documents':missing_optional,'source_count':len(sources),'mechanism_edge_parquet_rehash':'Not repeated here; prior signed/hash-bound audits are source evidence, not a new mechanism analysis'})
required=['CONTROL_PRE_REGISTRATION.md','HISTORICAL_DR_PAIRABILITY_AUDIT.md','THREE_VS_SIX_RUN_DECISION.md','SHUFFLE_TENSOR_SEMANTICS.md','CPU_PREFLIGHT_REPORT.md','CPU_PREFLIGHT_ACCEPTANCE.json','TRAINING_PROTOCOL_FREEZE.json','STATISTICAL_ANALYSIS_PLAN.md','GPU_RESOURCE_AND_STOP_RULES.md','MP_EP_NECESSITY_REVIEW.md','CROSS_DATASET_ABLATION_EVIDENCE_MATRIX.csv','MULTITASK_ASSET_READINESS.csv','FIVE_VS_SIX_TASKS_DECISION.md','MULTITASK_GPU_COST_ESTIMATE.md','SOURCE_SHA256_MANIFEST.json']
assert all((O/p).is_file()for p in required)
syntax=[]
for q in (O/'code').glob('*.py'):ast.parse(q.read_text(),filename=str(q));syntax.append(str(q))
subprocess.run(['bash','-n',str(O/'code/run_control.sh')],check=True)
for q in O.glob('*.json'):read(q)
for p,h in read(O/'CPU_PREFLIGHT_ACCEPTANCE.json')['tested_code_hashes'].items():assert sha(p)==h
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='-1';env['PYTHONDONTWRITEBYTECODE']='1'
result=subprocess.run(['bash',str(O/'code/run_control.sh'),'--check'],env=env,text=True,capture_output=True,check=False)
with (O/'DRY_RUN.txt').open('x')as out:out.write('Command: bash '+str(O/'code/run_control.sh')+' --check\nExit: '+str(result.returncode)+'\n'+result.stdout+'\nSTDERR:\n'+result.stderr)
assert result.returncode==0 and json.loads(result.stdout)['status']=='CPU_DRY_RUN_PASS'
assert not(O/'formal_runs').exists(),'Formal runs must not be created by preflight'
# Read /proc command lines only. No GPU/driver API or process mutations.
live=[]
for q in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  args=q.read_bytes().replace(b'\0',b' ').decode(errors='replace')
  if str(O)in args and int(q.parent.name)!=os.getpid() and any(x in args for x in ['s12_cpu.py','s12_cpu_v2.py','control_entry.py --start','control_entry.py --resume']):live.append({'pid':int(q.parent.name),'args':args})
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
assert not live,'Unexpected Stage12 training/CPU worker still running'
put('STAGE12_FINAL_ACCEPTANCE.json',{'statuses':['MP_FE_RADIAL_SHUFFLE_CPU_PREFLIGHT_PASS','MP_EP_NECESSITY_REVIEW_COMPLETE','MULTITASK_EXPANSION_FEASIBILITY_COMPLETE'],'decision':'B_SIX_NEW_MATCHED_RUNS','sources_rehashed':len(sources),'required_reports_present':True,'python_syntax_files':len(syntax),'shell_syntax':'PASS','JSON_parse':'PASS','CPU_recovery':'same model,optimizer,scheduler,RNG,dataloader/order after interrupted fixture','entry_dry_run':'PASS stdlib-only','GPU_initialized':False,'GPU_queried':False,'formal_training_started':False,'formal_Batch_created':False,'new_prediction_tasks_created':False,'Test_or_mechanism_run':False,'background_tasks_started':False,'active_Stage12_workers':live,'Windows_backup_or_ZIP_created':False,'free_bytes_at_acceptance':shutil.disk_usage(O).free,'scope_limit':'CPU fixture PASS is not formal training/GPU or future scientific effect PASS'})
art=[]
for q in sorted(O.rglob('*')):
 if q.is_file()and q.name not in ['ARTIFACT_INDEX.json','SHA256SUMS']:
  art.append(dict(path=str(q.relative_to(O)),bytes=q.stat().st_size,SHA256=sha(q),kind='CPU fixture/recovery evidence'if 'cpu_artifacts'in q.parts else'derived report or independent analysis code'))
put('ARTIFACT_INDEX.json',{'root':str(O),'artifacts':art,'original_assets':'Only path/SHA indexes; no original moved or edited','no_formal_runs':True})
with(O/'SHA256SUMS').open('x')as f:
 for x in art:f.write(x['SHA256']+'  '+x['path']+'\n')
 f.write(sha(O/'ARTIFACT_INDEX.json')+'  ARTIFACT_INDEX.json\n')
print(json.dumps({'status':'STAGE12_DELIVERABLES_VERIFIED','files_hashed':len(art)+1,'sources_rehashed':len(sources),'free_GiB':shutil.disk_usage(O).free/2**30,'formal_runs_created':False,'GPU_used':False,'missing_optional_documents':missing_optional}))
