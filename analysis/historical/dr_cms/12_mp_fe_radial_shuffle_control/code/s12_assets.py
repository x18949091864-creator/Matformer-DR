"""Read-only local candidate inventory and label availability audit; not a new split."""
import os,json,csv,hashlib,math,statistics,zipfile,gc,re,time,sys
from pathlib import Path
O=Path(sys.argv[1]);R=O.parent;HOME=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', ''));LAB=Path(__import__('matformer_public.paths', fromlist=['location']).location('lab', ''))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(n,x):
 with(O/n).open('x',encoding='utf-8')as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def csvout(n,x):
 keys=list(dict.fromkeys(k for r in x for k in r))
 with(O/n).open('x',encoding='utf-8',newline='')as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(x)
def finite(v):return isinstance(v,(float,int))and not isinstance(v,bool)and math.isfinite(v)
def targets(x,prefix=''):
 out=[]
 if isinstance(x,dict):
  for k,v in x.items():
   if k in ['target','dataset','task','status','random_seed','seed','epochs','global_step','model']and not isinstance(v,(list,dict)):out.append((prefix+k,v))
   elif isinstance(v,(dict,list)):out.extend(targets(v,prefix+k+'.'))
 elif isinstance(x,list)and len(x)<32:
  for i,v in enumerate(x):out.extend(targets(v,prefix+str(i)+'.'))
 return out
def labels(db,p,member,fields,fold):
 print('READING_ARCHIVE',db,str(p),flush=True)
 with zipfile.ZipFile(p)as z:ar=json.loads(z.read(member))
 h=sha(p);out=[]
 for task,key in fields:
  good=[(i,x.get('id',x.get('jid')),float(x[key]))for i,x in enumerate(ar)if finite(x.get(key))]
  missing={}
  for x in ar:
   v=x.get(key)
   if not finite(v):s='nonfinite_numeric'if isinstance(v,(int,float))else repr(v);missing[s]=missing.get(s,0)+1
  sets={};norms={}
  for part,ix in fold.items():
   vals=[float(ar[i][key])for i in ix if finite(ar[i].get(key))]
   sets[part]={'frozen_fold_members':len(ix),'finite_labels':len(vals),'missing':len(ix)-len(vals)}
   if part=='train'and vals:norms=dict(raw_target_train_mean=statistics.fmean(vals),raw_target_train_std_ddof0=statistics.pstdev(vals),count=len(vals),descriptive_only='Not a new task config or normalization authorization; transform/protocol must be frozen before future training')
  vals=[x[2]for x in good]
  out.append(dict(database=db,task=task,target_column=key,archive=str(p),archive_member=member,archive_SHA256=h,archive_rows=len(ar),finite_labels=len(good),missing_labels=len(ar)-len(good),missing_kinds=missing,minimum=min(vals)if vals else None,maximum=max(vals)if vals else None,nonpositive=sum(v<=0 for v in vals),valid_ID_position_label_SHA256=hashlib.sha256(json.dumps(good,separators=(',',':'),allow_nan=False).encode()).hexdigest(),fold_coverage=sets,raw_train_statistics=norms,ID_rule='Archive raw position plus original id/jid; unchanged original structure records',new_split_created=False))
 del ar;gc.collect();print('ARCHIVE_AUDITED',db,[(x['task'],x['finite_labels'])for x in out],flush=True)
 return out
def main():
 B=HOME/'mp_fe_five_task_batch32_v1_runs/batch_20261105_182955_857701';p=json.loads((B/'MP_TRAINING_PROTOCOL.json').read_text())
 # Frozen existing memberships, not randomly repartitioned candidate data.
 folds={}
 for part in ['train','validation','test']:
  with(B/'data'/('FE_'+part+'.jsonl')).open()as f:folds[part]=[json.loads(l)['raw_pos']for l in f]
 stats=labels('MP',Path(p['archive_path']),'megnet.json',[('FE','e_form'),('Bandgap','gap pbe'),('Bulk Modulus','bulk modulus'),('Shear Modulus','shear modulus')],folds)
 # Existing FE Test manifest gives a reliable intersection, not a proposed MBJ split.
 with(R/'07_jarvis_fe_baseline_final500_retest/FROZEN_TEST_IDENTITY.csv').open()as f:
  tt=list(csv.DictReader(f));testpos=[int(x['raw_pos'])for x in tt]
 J=LAB/'matformer_env/lib/python3.10/site-packages/jarvis/db/jdft_3d-8-18-2021.json.zip'
 with zipfile.ZipFile(J)as z:member=z.namelist()[0]
 stats+=labels('JARVIS',J,member,[('FE','formation_energy_peratom'),('BG OPT','optb88vdw_bandgap'),('BG MBJ','mbj_bandgap'),('Ehull','ehull'),('Total Energy','optb88vdw_total_energy')],{'existing_FE_Test':testpos})
 dump('CANDIDATE_LABEL_AVAILABILITY.json',stats)
 # Metadata-first inventory. Exclude caches, dependency trees and test fixtures, not scientific assets.
 skip={'.git','__pycache__','node_modules','graph_cache','python_dependencies','matformer_env','venv','.venv','tests','cpu_artifacts','runtime','runtime_plot_config'}
 pattern=re.compile(r'mbj|ehull|e_hull|total.?energy|bulk|shear|megnet|mp.*bandgap|MP_Matformer_DR_Training',re.I)
 candidates=[];configs=[];walked=0;skipped=0
 for root in [HOME,LAB]:
  for dn,dirs,names in os.walk(root,followlinks=False):
   excluded=[d for d in dirs if d in skip or Path(dn,d).is_symlink()];skipped+=len(excluded);dirs[:]=[d for d in dirs if d not in excluded]
   for name in names:
    walked+=1;q=Path(dn,name);path=str(q)
    if not pattern.search(path)or not q.is_file():continue
    ext=q.suffix.lower()
    if ext not in ['.py','.sh','.json','.pt','.pth','.ckpt','.csv','.md','.txt','.jsonl']:continue
    if ext in ['.pt','.pth','.ckpt']or any(s in name.lower()for s in ['config','protocol','complete','manifest','identity','train','run_','readme','requirements','license']):
     info=dict(path=path,bytes=q.stat().st_size,role='CHECKPOINT_CANDIDATE_NOT_IDENTITY_PROOF'if ext in ['.pt','.pth','.ckpt']else'SOURCE_OR_PROTOCOL_CANDIDATE',SHA256=sha(q)if q.stat().st_size<512000 else'NOT_HASHED_METADATA_CANDIDATE',identity='UNVERIFIED_NAME_ONLY')
     candidates.append(info)
     if ext=='.json'and q.stat().st_size<512000:
      try:metadata=targets(json.loads(q.read_text()))
      except (OSError,ValueError,UnicodeError,RecursionError):continue
      if any(k.endswith('target')for k,v in metadata):configs.append(dict(path=path,SHA256=info['SHA256'],fields=metadata))
 csvout('MULTITASK_SEARCH_CANDIDATES.csv',candidates)
 dump('MULTITASK_CONFIG_TARGET_BINDINGS.json',configs)
 dump('SEARCH_SCOPE.json',dict(roots=[str(HOME),str(LAB)],files_examined_metadata=walked,candidates=len(candidates),target_configs=len(configs),excluded_directory_names=sorted(skip),excluded_subtrees=skipped,archive_read_exceptions='Two exact provenance-bound DB archives read explicitly even though environment/dependency trees are not recursively inventoried',no_symlink_following=True,no_new_tasks=True,scope_limit='Metadata/config audit is not model deserialization; name-only checkpoint candidates are not counted as reusable formal weights.'))
 print('SEARCH_COMPLETE',walked,'metadata files',len(candidates),'candidates',len(configs),'target-configs',flush=True)
if __name__=='__main__':main()
