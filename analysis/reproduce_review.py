"""Candidate reviewer reproduction: standard-library CPU only, saved observations only."""
import argparse,csv,json,math,statistics,random,hashlib,sys,os,importlib.util
from pathlib import Path
def rows(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def number(x):
 try:return float(x)
 except (ValueError,TypeError):return float('nan')
def ranks(x):
 order=sorted(range(len(x)),key=x.__getitem__);r=[0.0]*len(x);i=0
 while i<len(x):
  j=i+1
  while j<len(x) and x[order[j]]==x[order[i]]:j+=1
  for k in range(i,j):r[order[k]]=(i+j+1)/2
  i=j
 return r
def corr(x,y):
 mx=statistics.fmean(x);my=statistics.fmean(y)
 a=[z-mx for z in x];bb=[z-my for z in y]
 den=math.sqrt(sum(v*v for v in a)*sum(v*v for v in bb))
 return sum(v*w for v,w in zip(a,bb))/den if den else float('nan')
def spearman(x,y):return corr(ranks(x),ranks(y))
def partial(x,y,cols):
 # Modified Gram-Schmidt residualization: independent of NumPy least-squares.
 basis=[[1/math.sqrt(len(x))]*len(x)]
 for c in cols:
  v=ranks(c)
  for q in basis:
   z=sum(a*b for a,b in zip(v,q));v=[a-z*b for a,b in zip(v,q)]
  norm=math.sqrt(sum(a*a for a in v))
  if norm>1e-9:basis.append([a/norm for a in v])
 def resid(v):
  v=ranks(v)
  for q in basis:
   z=sum(a*b for a,b in zip(v,q));v=[a-z*b for a,b in zip(v,q)]
  return v
 return corr(resid(x),resid(y))
def quantile(a,p):
 a=sorted(a);v=(len(a)-1)*p;i=int(v)
 return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(v-i)
def metrics(a,pred):
 e=[number(x[pred])-number(x['y_true']) for x in a]
 assert all(math.isfinite(z) for z in e)
 return dict(count=len(a),MAE=statistics.fmean(abs(z) for z in e),RMSE=math.sqrt(statistics.fmean(z*z for z in e)))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--bootstrap-draws',type=int,default=10000);args=ap.parse_args()
 assert args.bootstrap_draws>=999
 p=args.package;assert not args.output.exists(),'Refusing to overwrite output'
 for line in (p/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1);assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
 assert importlib.util.find_spec('torch') is None and importlib.util.find_spec('numpy') is None,'Not a clean stdlib-only environment'
 j=rows(p/'data/predictions_jarvis_fe.csv');m=rows(p/'data/predictions_mp_fe.csv')
 expected=rows(p/'data/expected_official_metrics.csv');raw_expected=rows(p/'data/expected_mp_raw64.csv')
 result=dict(status='PASS',scope='saved-prediction/statistic reproduction, NOT training/model-forward reproduction',python_version=sys.version.split()[0],isolated_flag=sys.flags.isolated,no_torch_or_numpy_available=True,metrics=[],MP_precision_differences=[],contrasts=[],sensitivity=[],environment_checks=0,environment_max_abs_difference=0.0)
 for dataset,data,seeds,models in [
 ('JARVIS_FE',j,['123','42','3407'],['Standard Matformer','DR','EP','Mask','TRAIN_SHUFFLE']),
 ('MP_FE',m,['123','42','2025'],['Standard Matformer','DR'])]:
  for seed in seeds:
   a=[x for x in data if x['seed']==seed];assert len(a)==(5572 if dataset=='JARVIS_FE' else 4239)
   idkey='jid' if dataset=='JARVIS_FE' else 'material_id';assert len({x[idkey] for x in a})==len(a)
   for model in models:
    key=model+'_prediction' if dataset=='JARVIS_FE' else {'Standard Matformer':'y_matformer','DR':'y_dr'}[model]
    z=metrics(a,key);result['metrics'].append(dict(dataset=dataset,seed=seed,model=model,**z))
    e=next(x for x in (expected if dataset=='JARVIS_FE' else raw_expected) if x['dataset']==dataset and x['seed']==seed and x['model']==model)
    assert abs(z['MAE']-number(e['MAE']))<1e-14 and abs(z['RMSE']-number(e['RMSE']))<1e-14
    if dataset=='MP_FE':
     formal=next(x for x in expected if x['dataset']==dataset and x['seed']==seed and x['model']==model)
     result['MP_precision_differences'].append(dict(seed=seed,model=model,raw64_minus_official_MAE=z['MAE']-number(formal['MAE']),raw64_minus_official_RMSE=z['RMSE']-number(formal['RMSE'])))
 data=rows(p/'data/mechanism_material_seed_summary.csv')
 expected_contrasts=rows(p/'data/expected_mechanism_contrasts.csv')
 rng=random.Random(170202611)
 for dataset in ['MP','JARVIS_FE']:
  a=[x for x in data if x['dataset']==dataset]
  assert len(a)==(4239 if dataset=='MP' else 5572)*3
  for feature in ['short_contrast','layer2_minus_layer4']:
   grouped={}
   for x in a:
    v=number(x[feature])
    if math.isfinite(v):grouped.setdefault(x['material_id'],[]).append(v)
   assert all(len(v)==3 for v in grouped.values())
   vals=[statistics.fmean(v) for _,v in sorted(grouped.items())];mean=statistics.fmean(vals)
   e=next(x for x in expected_contrasts if x['dataset']==dataset and x['feature']==feature)
   assert abs(mean-number(e['mean']))<1e-12
   boot=[statistics.fmean(rng.choices(vals,k=len(vals))) for _ in range(999)]
   result['contrasts'].append(dict(dataset=dataset,feature=feature,crystals=len(vals),mean=mean,CI95=[quantile(boot,.025),quantile(boot,.975)],bootstrap=999,meaning='whole-material resampling of seed means; not training-seed inference'))
  byid={}
  for x in a:byid.setdefault(x['material_id'],[]).append(x)
  worst=sorted(byid,key=lambda mid:(max(abs(number(z['improvement'])) for z in byid[mid]),mid))
  # Reconstruct trim from saved prediction errors, not from response/outcome subgroup choice.
  pp=m if dataset=='MP' else j;key='material_id' if dataset=='MP' else 'jid';errors={}
  for x in pp:
   value=max(abs(number(x['y_matformer'])-number(x['y_true'])),abs(number(x['y_dr'])-number(x['y_true']))) if dataset=='MP' else max(number(x['Standard Matformer_AE']),number(x['DR_AE']))
   errors[x[key]]=max(errors.get(x[key],0),value)
  drop=math.ceil(.01*len(errors));order=sorted(errors,key=lambda mid:(errors[mid],mid));keep=set(order[:-drop])
  subsets={'all':a,'exclude_top1pct_max_AE':[x for x in a if x['material_id'] in keep],'has_short':[x for x in a if x['has_short']=='True'],'no_short':[x for x in a if x['has_short']=='False']}
  eall=rows(p/'data/expected_amplitude_sensitivity.csv')
  for name,sub in subsets.items():
   rr=[]
   for seed in sorted({x['seed'] for x in sub}):
    ss=[x for x in sub if x['seed']==seed]
    v=spearman([number(x['delta_mean']) for x in ss],[number(x['improvement']) for x in ss]);rr.append(v)
    e=next(x for x in eall if x['dataset']==dataset and x['subset']==name and x['seed']==seed)
    assert abs(v-number(e['spearman_delta_improvement']))<1e-12
   result['sensitivity'].append(dict(dataset=dataset,subset=name,crystals=len({x['material_id'] for x in sub}),mean_seed_Spearman=statistics.fmean(rr),exploratory=True))
  for e in rows(p/'data/expected_environment_partial.csv'):
   if e['dataset']!=dataset:continue
   cc=e['controls'].split('+');keys=list(dict.fromkeys([e['feature'],e['target'],'cn_mean','bond_cv','nearest_mean']+cc))
   aseed=[x for x in a if x['seed']==e['seed'] and all(math.isfinite(number(x.get(k))) for k in keys)]
   v=partial([number(x[e['feature']]) for x in aseed],[number(x[e['target']]) for x in aseed],[[number(x[k]) for x in aseed] for k in cc])
   diff=abs(v-number(e['partial_spearman']));assert diff<1e-10,(dataset,e,diff)
   result['environment_checks']+=1;result['environment_max_abs_difference']=max(result['environment_max_abs_difference'],diff)
 # Conditional paired MAE bootstrap, independent MT RNG rather than NumPy PCG64.
 seeds=['123','42','3407'];sequences={s:[x for x in j if x['seed']==s] for s in seeds}
 ids=[(x['jid'],x['structure_SHA256']) for x in sequences[seeds[0]]]
 assert all([(x['jid'],x['structure_SHA256']) for x in sequences[s]]==ids for s in seeds)
 assert len(set(ids))==5572 and len({x[1] for x in ids})==5572,'Needs structure clustering if duplicates occur'
 control=['Standard Matformer','EP','Mask','TRAIN_SHUFFLE']
 values={c:[statistics.fmean(number(sequences[s][i][c+'_AE'])-number(sequences[s][i]['DR_AE']) for s in seeds) for i in range(5572)] for c in control}
 # A negative result is preserved; no seed/population significance test.
 boots={c:[] for c in control};rr=random.Random(170202612)
 for _ in range(args.bootstrap_draws):
  ix=rr.choices(range(5572),k=5572)
  for c in control:boots[c].append(sum(values[c][i] for i in ix)/5572)
 result['JARVIS_MAE_cluster_bootstrap']={c:dict(point=statistics.fmean(values[c]),CI95=[quantile(boots[c],.025),quantile(boots[c],.975)],draws=args.bootstrap_draws,training_seed_population_inference=False,RNG='independent Python MT19937 seed170202612; finite-Monte-Carlo bounds need not equal PCG64 historical bounds') for c in control}
 assert 'torch' not in sys.modules
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps(dict(status=result['status'],metric_rows=len(result['metrics']),environment_comparisons=result['environment_checks'],environment_max_abs_difference=result['environment_max_abs_difference'],bootstrap_draws=args.bootstrap_draws,torch_imported=False)))
if __name__=='__main__':main()
