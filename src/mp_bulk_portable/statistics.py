"""Material-cluster paired bootstrap; keeps all three seeds together."""
import csv,numpy as np,json
from .common import *
ARMS=('Standard','DR')
def csvwrite(path,rows):
 with path.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def analyze(results,out,B=10000):
 require(len(results)==6,'All six required; no missing arm/seed')
 keys={(r[0]['arm'],int(r[0]['seed'])):r for r in results}
 require(len(keys)==6,'Duplicate model result')
 seeds=[123,42,2025];paired=[];diff=[];maes={a:[] for a in ARMS};perseed=[]
 ref=keys[('Standard',123)]
 ids=[(r['test_index'],r['material_id'],r['structure_SHA256']) for r in ref]
 require(len(ids)==393 and len(set(ids))==393,'Expected393unique rows')
 for seed in seeds:
  s=keys[('Standard',seed)];d=keys[('DR',seed)]
  for rows in [s,d]:
   require([(r['test_index'],r['material_id'],r['structure_SHA256']) for r in rows]==ids,'Pair identity/order mismatch')
   require(all(r['normalized_target']==x['normalized_target'] and r['raw_label_log10_GPa']==x['raw_label_log10_GPa'] for r,x in zip(rows,ref)),'Pair label mismatch')
  aeS=np.array([r['absolute_error'] for r in s]);aeD=np.array([r['absolute_error'] for r in d]);delta=aeS-aeD;diff.append(delta)
  for arm,arr in [('Standard',aeS),('DR',aeD)]:maes[arm].append(float(arr.mean()))
  perseed.append(dict(seed=seed,Standard_MAE=float(aeS.mean()),DR_MAE=float(aeD.mean()),improvement=float(delta.mean()),relative_improvement_percent=float(delta.mean()/aeS.mean()*100) if aeS.mean()!=0 else None,DR_win_rate=float((delta>0).mean()),DR_wins=int((delta>0).sum()),ties=int((delta==0).sum()),DR_losses=int((delta<0).sum())))
  for i,(x,z) in enumerate(zip(s,d)):
   paired.append(dict(seed=seed,test_index=i,material_id=x['material_id'],structure_SHA256=x['structure_SHA256'],AE_Standard=x['absolute_error'],AE_DR=z['absolute_error'],improvement=float(delta[i])))
 clusters={}
 for i,row in enumerate(ref):clusters.setdefault(row['structure_SHA256'],[]).append(i)
 # Cluster resampling includes every member row and every seed each time; unequal cluster size handled by denominator.
 ix=list(clusters.values());D=np.asarray(diff);sums=np.array([D[:,i].sum(axis=1) for i in ix]);sizes=np.array([len(i) for i in ix]);rng=np.random.default_rng(20261122);boots=[]
 for k in range(B):
  pick=rng.integers(0,len(ix),len(ix));boots.append(sums[pick].sum(axis=0)/sizes[pick].sum())
 boots=np.asarray(boots);overall=D.mean(axis=0);top=np.argsort(abs(overall))[::-1];tails=[]
 for k in [0,1,5,10,20]:
  keep=top[k:];tails.append(dict(excluded_largest_absolute_improvement=k,remaining=len(keep),mean_improvement=float(overall[keep].mean())))
 high_error_sensitivity=[]
 ranking=np.argsort(np.maximum(np.mean([[keys[('Standard',s)][i]['absolute_error'] for i in range(393)] for s in seeds],axis=0),np.mean([[keys[('DR',s)][i]['absolute_error'] for i in range(393)] for s in seeds],axis=0)))[::-1]
 for k in [0,1,5,10,20]:
  keep=ranking[k:];high_error_sensitivity.append(dict(excluded_highest_mean_error=k,remaining=len(keep),mean_improvement=float(D[:,keep].mean())))
 crystal=[]
 for i,x in enumerate(ref):crystal.append(dict(test_index=i,material_id=x['material_id'],mean_improvement=float(overall[i]),DR_win_rate_across_seeds=float((D[:,i]>0).mean()),DR_seed_wins=int((D[:,i]>0).sum()),mean_Standard_AE=float(np.mean([keys[('Standard',s)][i]['absolute_error'] for s in seeds])),mean_DR_AE=float(np.mean([keys[('DR',s)][i]['absolute_error'] for s in seeds]))))
 summary=dict(unit='log10(GPa)',seeds=seeds,seed_count=3,materials=393,structure_clusters=len(ix),MAE={a:dict(mean=float(np.mean(v)),sample_std_ddof1=float(np.std(v,ddof=1))) for a,v in maes.items()},mean_improvement=float(D.mean()),relative_improvement_percent=float(D.mean()/np.mean(maes['Standard'])*100) if np.mean(maes['Standard'])!=0 else None,overall_material_cluster_CI95=np.quantile(boots.mean(axis=1),[.025,.975]).tolist(),per_seed_CI95={str(seed):np.quantile(boots[:,j],[.025,.975]).tolist() for j,seed in enumerate(seeds)},bootstrap_replicates=B,bootstrap_seed=20261122,inference_limit='Material-cluster uncertainty conditional on three fixed trained seeds; not a training-seed population significance test. Same crystal across seeds never independently resampled.',distribution=dict(improvement_quantiles=np.quantile(D,[0,.05,.25,.5,.75,.95,1]).tolist()),outlier_sensitivity=tails,high_error_sensitivity=high_error_sensitivity)
 summary['RMSE']={a:dict(mean=float(np.mean([np.sqrt(np.mean([r['squared_error'] for r in keys[(a,s)]])) for s in seeds])),sample_std_ddof1=float(np.std([np.sqrt(np.mean([r['squared_error'] for r in keys[(a,s)]])) for s in seeds],ddof=1))) for a in ARMS}
 summary['AE_quantiles']={a:np.quantile([r['absolute_error'] for s in seeds for r in keys[(a,s)]],[0,.05,.25,.5,.75,.95,1]).tolist() for a in ARMS}
 if out:
  out.mkdir();csvwrite(out/'PAIRED_SEED_METRICS.csv',perseed);csvwrite(out/'PER_MATERIAL_PAIRED_ERRORS.csv',paired);csvwrite(out/'CRYSTAL_WIN_DISTRIBUTION.csv',crystal)
  csvwrite(out/'HIGH_ERROR_MATERIALS.csv',sorted(crystal,key=lambda x:max(x['mean_Standard_AE'],x['mean_DR_AE']),reverse=True)[:20]);write(out/'AGGREGATE_AND_BOOTSTRAP.json',summary)
 return summary
