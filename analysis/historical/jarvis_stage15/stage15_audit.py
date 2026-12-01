"""Stage15 CPU-only final-result audit. All writes confined to this Media batch."""
from pathlib import Path
import os,sys,json,csv,hashlib,math,datetime,statistics,zipfile,ast,subprocess
O=Path(__file__).resolve().parent.parent
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
for k in ['TMPDIR','TMP','TEMP','XDG_CACHE_HOME','MPLCONFIGDIR']:
 p=O/'runtime'/k.lower();p.mkdir(exist_ok=True);os.environ[k]=str(p)
# Enforce the user's write boundary, including dependency side effects.
def guard(event,args):
 paths=[]
 if event=='open'and not isinstance(args[0],int):
  mode,flags=args[1:3]
  if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC)or isinstance(mode,str)and any(x in mode for x in 'wax+'):paths=[args[0]]
 elif event in ['os.mkdir','os.remove','os.rmdir','os.rename','os.chmod','os.truncate','os.link','os.symlink']:
  paths=args[:2]if event in ['os.rename','os.link','os.symlink']else args[:1]
 for x in paths:
  if isinstance(x,(str,bytes,os.PathLike)):
   q=Path(os.fsdecode(x)).resolve()
   if q!=O and O not in q.parents and str(q)!='/dev/null':raise RuntimeError('Write outside new Media batch refused: '+str(q))
sys.addaudithook(guard)
import numpy as np
R=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1'))
S14=R/'14_jarvis_fe_ep_mask_final500_test_v1/batch_20261119T104509Z'
S13=R/'13_jarvis_final_checkpoint_ablation_audit_v1/final_audit_20261119T103212Z'
csv.field_size_limit(100000000);sources={};hashcache={};errors=[]
def sha(p):
 p=Path(p);k=str(p)
 if k not in hashcache:
  h=hashlib.sha256()
  with p.open('rb')as f:
   for b in iter(lambda:f.read(1048576),b''):h.update(b)
  hashcache[k]=h.hexdigest()
 sources[k]={'SHA256':hashcache[k],'bytes':p.stat().st_size};return hashcache[k]
def read(p):sha(p);return json.loads(Path(p).read_text())
def rows(p):sha(p);return list(csv.DictReader(Path(p).open()))
def put(n,d):
 with(O/n).open('x',encoding='utf-8')as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def text(n,d):
 with(O/n).open('x',encoding='utf-8')as f:f.write(d.strip()+'\n')
def table(n,rr):
 fields=list(dict.fromkeys(k for r in rr for k in r))or['status']
 with(O/n).open('x',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def validate_sums(path):
 p=Path(path);assert p.is_file(),'Missing SHA256 list: '+str(p);checks=[]
 for line in p.read_text().splitlines():
  if not line.strip():continue
  h,name=line.split(maxsplit=1);q=Path(name.lstrip('* '));q=q if q.is_absolute()else p.parent/q
  assert sha(q)==h,'Artifact hash mismatch: '+str(q);checks.append(str(q))
 sha(p);return checks
binding=read(S14/'INPUT_BINDINGS.json');pre=read(S14/'STAGE14_PRELAUNCH_ACCEPTANCE.json')
assert pre['status']=='JARVIS_FE_EP_MASK_FINAL500_PRELAUNCH_PASS'and pre['input_bindings_SHA256']==sha(S14/'INPUT_BINDINGS.json')
assert read(S13/'STAGE13_FINAL_ACCEPTANCE.json')['status']=='JARVIS_FINAL_ABLATION_AUDIT_CONDITIONAL'
ident=rows(binding['test_identity']);assert len(ident)==5572
ids=[(r['jid'],int(r['raw_pos']))for r in ident];assert len(set(ids))==5572
sha(binding['archive'])
with zipfile.ZipFile(binding['archive'])as z:raw=json.loads(z.read(binding['archive_member']))
y=np.array([float(r['target'])for r in ident]);structures=[]
for i,r in enumerate(ident):
 a=raw[int(r['raw_pos'])];s=hashlib.sha256(json.dumps(a['atoms'],sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
 assert int(r['test_row_id'])==i and a['jid']==r['jid']and float(a['formation_energy_peratom'])==y[i]and s==r['structure_sha256']
 structures.append(s)
norm=binding['normalization'];assert norm['count']==44578 and norm['unit']=='eV/atom'
assert norm['mean']==-0.8317226277536003 and norm['std']==1.0806481441617926
def predict(p):
 rr=rows(p);assert len(rr)==5572
 ii=[(r.get('jid',r.get('material_id')),int(r['raw_pos']))for r in rr]
 yy=np.array([float(r.get('target',r.get('y_true')))for r in rr]);pp=np.array([float(r.get('prediction',r.get('y_pred')))for r in rr])
 assert ii==ids and np.array_equal(yy,y)and np.isfinite(pp).all()and np.isfinite(yy).all()
 for i,r in enumerate(rr):
  if r.get('structure_sha256'):assert r['structure_sha256']==structures[i]
  if r.get('test_row_id'):assert int(r['test_row_id'])==i
  if r.get('absolute_error'):assert abs(float(r['absolute_error'])-abs(pp[i]-yy[i]))<1e-12
 return rr,pp
def metrics(pp):
 d=pp-y;return math.fsum(abs(float(x))for x in d)/5572,math.sqrt(math.fsum(float(x*x)for x in d)/5572)
models=['Standard Matformer','DR','EP','Mask','TRAIN_SHUFFLE'];seeds=[123,42,3407]
pred={};per=[];aud=[];cpbindings=[]
def add(model,seed,path,cp,h,reported,source,grade,parameters):
 rr,pp=predict(path);ma,rm=metrics(pp);d=read(reported)
 if model in ['EP','Mask']:
  assert abs(ma-d['mae'])<=1e-12 and abs(rm-d['rmse'])<=1e-12
 assert sha(cp)==h
 pred[model,seed]=pp
 per.append(dict(model=model,seed=seed,MAE=ma,RMSE=rm,count=5572,unit='eV/atom',epoch=500,global_step=348000,parameters=parameters,selection='FINAL_EPOCH500',evidence_grade=grade,predictions=str(path),prediction_SHA256=sha(path),checkpoint=cp,checkpoint_SHA256=h,metric_rule='COMMON_RAW64',reported_metrics=str(reported),source=source))
 cpbindings.append(dict(model=model,seed=seed,checkpoint=cp,checkpoint_SHA256=h,predictions=str(path),prediction_SHA256=sha(path),epoch=500,global_step=348000,selection='FINAL_EPOCH500',binding_source=source,status='PASS'))
for arm in ['EP','Mask']:
 for seed in seeds:
  key=arm+'_seed'+str(seed);out=S14/'test_results'/key
  try:
   # Discover actual files; required roles are checked after inventory,not absence assumptions.
   inventory=[p.name for p in out.iterdir()if p.is_file()]
   assert all(n in inventory for n in ['TEST_COMPLETE.json','TEST_MANIFEST.json','metrics.json','predictions.csv','MODEL_STATE_AUDIT.json','RUNTIME_ENVIRONMENT.json','SHA256SUMS'])
   complete=read(out/'TEST_COMPLETE.json');man=read(out/'TEST_MANIFEST.json');met=read(out/'metrics.json');state=read(out/'MODEL_STATE_AUDIT.json');env=read(out/'RUNTIME_ENVIRONMENT.json')
   validate_sums(out/'SHA256SUMS')
   for n,h in complete['files'].items():assert sha(out/n)==h
   b=binding['targets'][key];cp=b['checkpoint'];h=b['checkpoint_SHA256']
   assert complete['status']=='TEST_COMPLETE'and complete['key']==key and complete['count']==5572 and complete['epoch']==500 and complete['checkpoint_sha256']==h
   assert man['arm']==arm and man['seed']==seed and man['epoch']==500 and man['global_step']==348000 and man['selection']=='FINAL_EPOCH500'
   assert man['checkpoint']==cp and man['checkpoint_sha256']==h and met['checkpoint_sha256']==h and met['selection']=='FINAL_EPOCH500'
   assert man['normalization']==norm and man['Test_identity_SHA256']==sha(binding['test_identity'])
   assert man['evaluation_tag']=='NEW_FINAL500_EVALUATION'and not man['training']and not man['validation']
   assert state['arm']==arm and state['seed']==seed and state['parameters']==3026881 and state['strict_load']
   assert state['missing_keys']==state['unexpected_keys']==[]and state['unchanged']and state['before']==state['after']and state['all_model_tensors_finite']
   for p,hx in man['code_sha256'].items():assert sha(p)==hx and binding['runtime_code_hashes'][p]==hx
   for p,hx in man['source_sha256'].items():assert sha(p)==hx
   assert env['gpu']['actual_context_uuid']==binding['GPU_UUID']
   rr,pp=predict(out/'predictions.csv')
   er=[json.loads(x)for x in(out/'evaluator_rows.jsonl').read_text().splitlines()if x.strip()]
   assert len(er)==5572 and all(x['jid']==ids[i][0]and int(x['raw_pos'])==ids[i][1]and float(x['prediction'])==pp[i]and float(x['target'])==y[i]for i,x in enumerate(er))
   mae,rmse=metrics(pp)
   add(arm,seed,out/'predictions.csv',cp,h,out/'metrics.json',str(out/'TEST_MANIFEST.json'),'FINAL500_NEW_EVALUATION_VERIFIED',3026881)
   aud.append(dict(arm=arm,seed=seed,status='PASS',complete_SHA256=sha(out/'TEST_COMPLETE.json'),manifest_SHA256=sha(out/'TEST_MANIFEST.json'),checkpoint_SHA256=h,strict_model_load=True,parameters=3026881,count=5572,IDs_labels_structures_order='EXACT',finite=True,model_state_unchanged=True,unit='eV/atom',reported_MAE=met['mae'],recomputed_MAE=mae,MAE_difference=mae-met['mae'],reported_RMSE=met['rmse'],recomputed_RMSE=rmse,RMSE_difference=rmse-met['rmse'],native_float32_MAE=met['native_evaluator_metrics']['mae'],normalization_verified=True,discovered_files=';'.join(inventory)))
  except Exception as e:errors.append(dict(arm=arm,seed=seed,error=repr(e)));aud.append(dict(arm=arm,seed=seed,status='BLOCKED',error=repr(e)))
# Historical Standard/DR are bound to Stage08; no repeated inference.
pairs=rows(R/'08_jarvis_fe_final500_pair_audit/A0_DR_FINAL500_COMPARABILITY.csv')
for x in pairs:
 seed=int(x['seed'])
 for model,pf,cpfield,hfield in [('Standard Matformer','A0_predictions','A0_checkpoint','A0_SHA256'),('DR','DR_predictions','DR_checkpoint','DR_SHA256')]:
  path=Path(x[pf]);metric=path.parent/'metrics.json'
  if model=='Standard Matformer':validate_sums(path.parent/'SHA256SUMS')
  add(model,seed,path,x[cpfield],x[hfield],metric,str(R/'08_jarvis_fe_final500_pair_audit/A0_DR_FINAL500_COMPARABILITY.csv'),'FINAL500_REFERENCE_VERIFIED',2880641 if model=='Standard Matformer'else 3026881)
for x in rows(S13/'JARVIS_FINAL_ONLY_RESULTS.csv'):
 if x['method']=='FE_TRAIN_SHUFFLE':
  path=Path(x['predictions'])
  add('TRAIN_SHUFFLE',int(x['seed']),path,x['checkpoint'],x['checkpoint_SHA256'],path.parent/'test_metrics.json',str(S13/'FINAL_CHECKPOINT_TEST_PROVENANCE.csv'),'FINAL500_HISTORICAL_REFERENCE_EXECUTION_CONDITIONAL',3026881)
table('STAGE14_SIX_TEST_COMPLETION_AUDIT.csv',aud);table('FINAL500_CHECKPOINT_AND_TEST_SHA256_BINDINGS.csv',cpbindings)
table('JARVIS_FE_FINAL500_PER_SEED_RESULTS.csv',per)
if errors:raise RuntimeError('Key result failed; no full comparison accepted: '+repr(errors))
assert len(per)==15 and len(pred)==15
# Cluster definition identical to Stage08: connected by material ID OR exact original structure.
parent=list(range(5572))
def find(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
seen_id={};seen_structure={}
for i,(mid,_)in enumerate(ids):
 for value,lookup in [(mid,seen_id),(structures[i],seen_structure)]:
  if value in lookup:parent[find(i)]=find(lookup[value])
  else:lookup[value]=i
groups={}
for i in range(5572):groups.setdefault(find(i),[]).append(i)
clusters=list(groups.values());nc=len(clusters);count=np.array([len(g)for g in clusters],dtype=np.float64)
E=np.array([[pred[model,seed]-y for seed in seeds]for model in models])
AE=np.abs(E);SE=E**2;MA=AE.mean(axis=2);RM=np.sqrt(SE.mean(axis=2))
summary=[]
for k,model in enumerate(models):
 vals=MA[k];rv=RM[k]
 summary.append(dict(model=model,seeds='123,42,3407',training_seeds=3,count_per_seed=5572,mean_MAE=float(vals.mean()),MAE_sd_ddof1=float(vals.std(ddof=1)),MAE_min=float(vals.min()),MAE_max=float(vals.max()),mean_RMSE=float(rv.mean()),RMSE_sd_ddof1=float(rv.std(ddof=1)),unit='eV/atom',selection='FINAL_EPOCH500',qualification='custom in-memory loop,workers0vsDR10,unmatched initial/RNG/order'if model=='TRAIN_SHUFFLE'else'Historical-reference training; shared init/RNG not authenticated'))
table('JARVIS_FE_FINAL500_MODEL_SUMMARY.csv',summary)
compar=[];win={};influence=[]
for c,control in enumerate(models):
 if control=='DR':continue
 d=AE[c]-AE[1];win[control]=dict(MAE=int(np.sum(MA[c]>MA[1])),RMSE=int(np.sum(RM[c]>RM[1])))
 for j,seed in enumerate(seeds):
  dm=MA[c,j]-MA[1,j];dr=RM[c,j]-RM[1,j]
  compar.append(dict(control=control,seed=seed,DR_MAE=float(MA[1,j]),control_MAE=float(MA[c,j]),MAE_improvement_control_minus_DR=float(dm),relative_MAE_improvement_percent=float(100*dm/MA[c,j]),DR_RMSE=float(RM[1,j]),control_RMSE=float(RM[c,j]),RMSE_improvement_control_minus_DR=float(dr),relative_RMSE_improvement_percent=float(100*dr/RM[c,j]),DR_better_materials=int((d[j]>0).sum()),ties=int((d[j]==0).sum()),DR_worse_materials=int((d[j]<0).sum())))
 dm=MA[c].mean()-MA[1].mean();dr=RM[c].mean()-RM[1].mean()
 compar.append(dict(control=control,seed='THREE_SEED_MEAN',DR_MAE=float(MA[1].mean()),control_MAE=float(MA[c].mean()),MAE_improvement_control_minus_DR=float(dm),relative_MAE_improvement_percent=float(100*dm/MA[c].mean()),DR_RMSE=float(RM[1].mean()),control_RMSE=float(RM[c].mean()),RMSE_improvement_control_minus_DR=float(dr),relative_RMSE_improvement_percent=float(100*dr/RM[c].mean()),MAE_seed_win_count=win[control]['MAE'],RMSE_seed_win_count=win[control]['RMSE']))
 pooled=d.mean(axis=0);order=np.argsort(np.abs(pooled),kind='stable');keep=order[:-math.ceil(.01*5572)]
 influence.append(dict(control=control,all_materials_mean_effect=float(pooled.mean()),top1percent_removed_mean_effect=float(pooled[keep].mean()),removed_count=5572-len(keep),rule='Remove largest absolute per-material seed-mean paired error differences; descriptive sensitivity, primary unchanged'))
table('JARVIS_FE_FINAL500_PAIRWISE_DIFFERENCES.csv',compar);table('OUTLIER_INFLUENCE_SENSITIVITY.csv',influence)
material=[]
for j,seed in enumerate(seeds):
 for i,(jid,pos)in enumerate(ids):
  r=dict(seed=seed,test_index=i,jid=jid,raw_pos=pos,structure_SHA256=structures[i],y_true=float(y[i]))
  for k,m in enumerate(models):r[m+'_prediction']=float(pred[m,seed][i]);r[m+'_AE']=float(AE[k,j,i])
  material.append(r)
table('PER_MATERIAL_PAIRED_ERRORS.csv',material)
# Freeze resampling settings before calculating intervals; no search for favorable method.
reps=10000;random_seed=150202611
put('BOOTSTRAP_PRE_SPECIFICATION.json',dict(replicates=reps,random_seed=random_seed,unit='Connected materialID/structureSHA components; retain complete same-crystal3seed5model block',clusters=nc,CI='percentile95%',primary='Equal-seed mean(controlMAE-DRMAE); positive means DR better',RMSE='Recompute sqrt of per-seed sampled squared errors before averaging seeds',weighting='Original material weighting; repeated clusters carry all rows',conditional_on_existing_models=True,seed_population_significance=False))
agAE=np.stack([AE[:,:,g].sum(axis=2).reshape(-1)for g in clusters]);agSE=np.stack([SE[:,:,g].sum(axis=2).reshape(-1)for g in clusters])
rng=np.random.default_rng(random_seed);bootMA=np.empty((reps,5,3));bootRM=np.empty_like(bootMA)
for start in range(0,reps,200):
 n=min(200,reps-start);draw=rng.integers(0,nc,size=(n,nc));weights=np.zeros((n,nc),dtype=np.int32)
 np.add.at(weights,(np.repeat(np.arange(n),nc),draw.reshape(-1)),1)
 den=weights@count
 bootMA[start:start+n]=(weights@agAE/den[:,None]).reshape(n,5,3)
 bootRM[start:start+n]=np.sqrt(weights@agSE/den[:,None]).reshape(n,5,3)
bootstrap=[]
for k,model in enumerate(models):
 if model=='DR':continue
 for metric,real,boot in [('MAE',MA,bootMA),('RMSE',RM,bootRM)]:
  d=boot[:,k,:]-boot[:,1,:]
  for j,seed in enumerate(seeds+['THREE_SEED_MEAN']):
   values=d[:,j]if j<3 else d.mean(axis=1);effect=real[k,j]-real[1,j]if j<3 else real[k].mean()-real[1].mean()
   lo,hi=np.quantile(values,[.025,.975])
   bootstrap.append(dict(control=model,metric=metric,seed=seed,effect_control_minus_DR=float(effect),CI95_low=float(lo),CI95_high=float(hi),replicates=reps,random_seed=random_seed,clusters=nc,interval='Percentile material-cluster bootstrap conditional on current trained models',training_seed_population_significance=False))
table('JARVIS_FE_FINAL500_MATERIAL_BOOTSTRAP.csv',bootstrap)
# Warning audit: do not infer element presence from table-construction warnings.
affected={'Md':0,'No':0,'Lr':0};affected_materials=[]
for jid,pos in ids:
 ee=raw[pos]['atoms']['elements'];hit=False
 for symbol in affected:
  n=ee.count(symbol);affected[symbol]+=n;hit|=n>0
 if hit:affected_materials.append(jid)
core=Path(binding['code_root']);specie=Path(binding['archive']).parents[1]/'core/specie.py'
# archive is jarvis/db/file.zip -> jarvis/core/specie.py
assert specie.is_file()
spec=specie.read_text();graph=(core/'matformer/graphs.py').read_text();sha(specie);sha(core/'matformer/graphs.py');sha(core/'matformer/features.py')
assert 'return i["100"]'in spec and 'for element, v in chem_data.items()'in graph
put('CGCNN_FALLBACK_COUNTS.json',dict(Test_atoms_101_Md=affected['Md'],Test_atoms_102_No=affected['No'],Test_atoms_103_Lr=affected['Lr'],affected_materials=affected_materials,actual_fallback_feature_key='100,not103 despite warning text',lookup_builds_all_elements=True,specie_source=str(specie),specie_SHA256=sha(specie)))
# Preserve method/evidence references without repeating mechanisms.
refs=[S13/'JARVIS_ABLATION_COMPARABILITY_MATRIX.csv',S13/'CONTROL_INPUT_SEMANTICS.md',S13/'HYPERPARAMETER_EXECUTION_AUDIT.csv',R/'08_jarvis_fe_final500_pair_audit/A0_DR_CLUSTER_BOOTSTRAP.json',R/'08_jarvis_fe_final500_pair_audit/JARVIS_FE_FINAL_ACCEPTANCE.json',R/'11_cms_paper_draft_and_gap_review/CMS_INNOVATION_ASSESSMENT.md',R/'11_cms_paper_draft_and_gap_review/CMS_JOURNAL_FIT_ASSESSMENT.md']
for q in refs:sha(q);q.read_text()
prior=read(R/'11_cms_paper_draft_and_gap_review/SOURCE_INPUTS.json')
for item in prior.get('sources',[]):
 path=item['path'] if isinstance(item,dict)else item
 if '/09_jarvis_fe_mechanism/'in path and any(n in path for n in ['FINAL_ACCEPTANCE','REPLICATION_MATRIX','GLOBAL_ERROR_ASSOCIATION']):
  if Path(path).is_file():sha(path);Path(path).read_text()
put('SCIENTIFIC_FINDINGS.json',dict(seed_win_counts=win,mean_metrics=summary,bootstrap=bootstrap,influence=influence))
print('AUDIT_AND_STATS_READY',json.dumps(summary),flush=True)
# Reports are produced from these actual findings, not historical Best means.
lines=['|Model|Seed123 MAE|Seed42 MAE|Seed3407 MAE|Mean MAE|Mean RMSE|','|---|---:|---:|---:|---:|---:|']
for k,m in enumerate(models):lines.append('|'+m+'|'+'|'.join(f'{v:.10f}'for v in [*MA[k],MA[k].mean(),RM[k].mean()])+'|')
text('JARVIS_FE_ABLATION_COMPARABILITY_FINAL.md','''# JARVIS FE Final500 comparison\n\n## Executive Summary\n\nAll six new EP/Mask Tests passed current file/checkpoint/manifest/strict-load/state/identity/metric checks. These are NEW_FINAL500_EVALUATION,not recovery of old Best exports. Fifteen existing result arrays now support a common Final500,5572ordered-material,three-seed descriptive table in eV/atom.\n\n'''+ '\n'.join(lines)+'''\n\nSelection: exactly Final500/348000steps for all5models. Allocated parameters: Standard2,880,641;DR/EP/Mask/TrainShuffle3,026,881. All raw64 metrics recomputed from existing saved predictions. Seed123 native normalized-float32MAE stays separately in completion audit; no tolerance or metric definition is changed. Train44578/Validation5572/Test5572,original training drop_last,validation5568tail rule,Train-only normalization and graph source are preserved. No new inference or model parameter initialization in Stage15.\n\nEP tests one endpoint-product branch,Mask suppresses only directRBF and leaves main radial backbone. Shared initialization/RNG is not authenticated across historical model fits. TRAIN_SHUFFLE has actual workers0versusDR10,a manual in-memory randperm training loop and separate order generator versus original Ignite/DataLoader; it is qualified descriptive historical-reference evidence,not a strict causal same-state intervention. All5models now agree in Final selection,which closes one gap but does not remove these execution/capacity limitations.\n\nEP3407 uses the newly evaluated full final state with its ownStage14SHA,not the older Best file or copied Best metric. Same epoch/numerically close results would not by themselves establish provenance; nativeStage14manifest binds the actual final state. Historical reports/Best outputs remain untouched.\n\nPrimary benchmark retains all5572and known24Train/Test exact overlaps. Material bootstrap groups same material/structure across all3seeds. It conditions on the existing trained models and cannot establish precise population-level seed significance from3fits. RMSE win directions and negative/near-null contrasts are retained,not replaced byMAE-only headlines.\n''')
text('CGCNN_FEATURE_FALLBACK_AND_TEST_PROTOCOL_AUDIT.md',f'''# CGCNN features and Test protocol\n\n## Executive Summary\n\nThe frozen graph/feature sources and Stage14 code/source manifests rehash identically. The101/102/103warnings arise while building the lookup for every chem_data element,not proof these atoms occur in Test. Actual frozenTestatom counts:Md101={affected['Md']},No102={affected['No']},Lr103={affected['Lr']}; affected materials={len(affected_materials)}. All5572structures were scanned.\n\nThe actual fallback source returns CGCNN dictionary key100,despite the warning saying103. No source was changed. {'Since no affected atoms occur in this Test,these three fallback rows are unused in the observed Test inputs;the warnings do not introduce a model-specific feature intervention here.'if not affected_materials else'The affected structures must be interpreted with this shared fallback representation;no assumption of harmlessness is made.'} This conclusion concerns this frozenTestonly,not arbitrary data.\n\nThe slowlist-of-NumPy-arrays→Tensor warning concerns unchanged original construction. Runtime source fixes dtypefloat32,original vector/feature conversion and periodic graph tracing are shared with verifiedDR. No accelerated conversion,feature replacement or cleanup was performed. A warning alone is not proof of different predictions; source equality,actual element coverage and exact material/structure binding are the evidence.\n\nAll six state audits confirm strict loading,no missing/unexpected keys,finite weights,eval/no-grad and unchanged parameter/buffer digests. Saved CSV and evaluator JSONL predictions match row-for-row. Archive labels and inverse normalization come from the frozenTrain-onlyscalars. Where normalized intermediate predictions were not saved,Stage15does not pretend to independently reconstruct network outputs: denormalization is source-/manifest-bound and its physical predictions are independently recomputed into raw64metrics. Primary/raw64 and nativefloat32MAE remain separate.\n''')
def effect(model):
 k=models.index(model);return float(MA[k].mean()-MA[1].mean()),float(100*(MA[k].mean()-MA[1].mean())/MA[k].mean())
def interval(model,metric):
 return next(x for x in bootstrap if x['control']==model and x['metric']==metric and x['seed']=='THREE_SEED_MEAN')
ep=effect('EP');mask=effect('Mask');epci=interval('EP','MAE');mci=interval('Mask','MAE')
text('CMS_NOVELTY_EVIDENCE_AFTER_FINAL500_ABLATIONS.md',f'''# CMS evidence after new Final500 ablations\n\n## Executive Summary\n\nSix source-bound Final500EP/MaskTests close the earlier Best/Final gap. DR beats EP in{win['EP']['MAE']}/3MAE directions and{win['EP']['RMSE']}/3RMSE directions;DR beatsMask in{win['Mask']['MAE']}/3MAE and{win['Mask']['RMSE']}/3RMSE. MeanMAE advantages:{ep[0]:.10f}eV/atom({ep[1]:.4f}%)overEP,{mask[0]:.10f}({mask[1]:.4f}%)overMask. EPmaterialCI=[{epci['CI95_low']:.10f},{epci['CI95_high']:.10f}],Mask=[{mci['CI95_low']:.10f},{mci['CI95_high']:.10f}]. These are conditional material intervals,not seed-population significance.\n\n|Claim|Judgment|Scope|\n|---|---|---|\n|Observed MAE advantage over the tested allocated-parameter endpoint-product branch|SUPPORTED|Three fixed seeds,Final500,this exactEPdesign;see allRMSEdirections and materialCIs|\n|Additional predictive value of radial-conditioned residual information beyond every capacity/optimization explanation|CONDITIONAL|MAEpatterns support the specified architecture,not a uniquely isolated causal effect|\n|DirectRBF masking causes a stable loss under every metric/seed|CONDITIONAL|Report actualMAE/RMSEdirections;activeinputdimensions and optimization trajectories change|\n|Correct radial correspondence matters under the tested trainingShuffle|CONDITIONAL|Complementary toEP/Mask,with workers,customloop,order and initialization limitations|\n|DR is the unique necessary radial design or beats all ordinary extraMLPs|NOT_SUPPORTED|Only one endpoint-product alternative tested;backbone remains radial|\n|Cautious CMS contribution centered on audited response analysis and bounded predictive evidence|SUPPORTED|Not a claim of acceptance,universalSOTA,new foundational operator or complete causality|\n\nA.EP has equal allocated parameter count but replacesRBF with endpoint products. Observed advantage weakens a parameter-count-only account for this tested alternative;it does not prove equal active expressivity or eliminate every ordinary parallelMLP/widenedStandard model. It also does not authenticate matched initial states from equal integerseed.\n\nB.Mask keeps the branch but zeros directRBFcolumns,so some allocated weights receive no signal through those columns and effective activeinputdimension changes. Other geometry pathways can compensate. Tinyseed effects,mixedRMSEorintervalsoverlap must remain visible. Do not call this perfect equal-capacity isolation.\n\nC.TrainShuffle retains the same broad architecture but changes correspondence,inputcorrelations and optimization difficulty. Its full500epoch historical fits are not inference-only perturbations. Its execution differences prevent a uniquely isolated information effect,even if mean directions align.\n\nD.The earlier mechanisms trace actual gatedresidual,show short-distance responses,partly replicated layer shares/contrasts,and localCrystalNNassociations. These add representation-level evidence alongside predictive ablations. Globalresidualnorm/error-improvement associations were weak;internalnorm is neitherbondenergy norcausalperformanceimportance. Combining descriptivemechanisms with thesecontrols is scientific triangulation,not a causal proof. No mechanism was rerun and previoussource conclusions remain unchanged.\n\nUseful paper wording:under frozenFinal500evaluation,DRshows the reportedMAEadvantage over the testedendpoint-product andmasked-direct-RBF alternatives across the three fixedseeds,with fullRMSEandmaterial-uncertainty reporting. Its response patterns motivate a radial-conditioning interpretation,while untestedarchitectures,activecapacity and optimization/random-trajectory explanations remain.\n''')
text('NEXT_EXPERIMENT_GO_NO_GO.md','''# Next experiment GO / NO-GO\n\n## Executive Summary\n\nNO_GO_NOW for automatic newGPUtraining. The requestedFinal500evaluation gap is now closed using existingweights;prioritize an honestFinaltable,CIs,negativeRMSEdirections,source release,licenses andmanuscriptrevision. Existing evidence can support cautiousCMSclaims,but does not guarantee acceptance or every strongarchitecturalclaim.\n\nA new parameter-matched genericmessagebranch or widenedStandard is OPTIONAL if thepaper insists thatDRbeats a broader family of ordinaryMLPs. EPis one actual alternative and cannot speak for all suchmodels. Either narrow thatclaim or preregister a comparator thatdiscriminates it;do not launchtraining simply because aTestcomparison is weaker than hoped.\n\nIf one genuinely worthwhile NEW TRAINING study is later authorized for an information-causalityclaim,the best-targeted design is matched-initializationDR NORMAL versus training-time correspondenceShuffle,three fixedseedpairs,sameworkers/loader/order/optimizer/runtime and savedfullinitialRNGstates. This requires up to6new500epochfits and doesnot remove inputstatistics/optimizationdifficultyconfounding. It is an optional separatepreregisteredstudy,not an immediate adjustment ofmodels based onTestresults,and is not startedhere.\n\nDo not replace failedMPShuffleSeed123orStandard3407,changeSeed,chooseBest,retune learningrate or seek significance by expandingreplicates. FAIR/provenance gaps require releasework,not retraining. Stage15doesnot authorize latertraining,Test,mechanisms,queues or Windowsbackup.\n''')
# Current source and table closure, science limitations remain explicitly conditional.
status='JARVIS_FE_FINAL500_ABLATION_EVIDENCE_CONDITIONAL'
put('STAGE15_FINAL_ACCEPTANCE.json',dict(status=status,stage14_six_Tests='PASS',new_EP_Mask_Final500_source_gap_closed=True,source_model_loads_strict=6,full_Final500_model_seed_results=15,seeds=seeds,Test_materials=5572,seed_material_observations=16716,epoch=500,global_step=348000,all_new_metric_recomputations_pass=True,material_bootstrap_replicates=reps,material_bootstrap_seed=random_seed,clusters=nc,seed_win_counts=win,formal_best_metrics_substituted=False,TRAIN_SHUFFLE_comparison='CONDITIONAL:workers0vs10,customloop,dedicatedorder,unmatchedinitRNG',parameter_matched_universal_capacity_claim='NOT_SUPPORTED',conditional_on_trained_models=True,training_seed_population_significance=False,source_inputs_read_only=True,write_root=str(O),no_new_home_files_enforced=True,Torch_imported='torch'in sys.modules,GPU_used=False,training_or_Test_run=False,Windows_backup=False,overall_reason='Files and metric closure passed; causal/capacity/Shuffleexecution interpretation remains conditional'))
assert 'torch'not in sys.modules
put('SOURCE_HASH_MANIFEST.json',dict(sources=sources,read_only=True,write_guard_root=str(O),no_home_writes=True))
put('ARTIFACT_INDEX.json',dict(root=str(O),files=[dict(path=str(q.relative_to(O)),SHA256=hashlib.sha256(q.read_bytes()).hexdigest(),bytes=q.stat().st_size)for q in sorted(O.rglob('*'))if q.is_file()and q.name not in ['SHA256SUMS','ARTIFACT_INDEX.json']],no_original_asset_copies_except_source_indexes=True))
with(O/'SHA256SUMS').open('x')as f:
 for q in sorted(O.rglob('*')):
  if q.is_file()and q.name!='SHA256SUMS':f.write(hashlib.sha256(q.read_bytes()).hexdigest()+'  '+str(q.relative_to(O))+'\n')
print(status,str(O),json.dumps(win),flush=True)
