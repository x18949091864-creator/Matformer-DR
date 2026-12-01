"""Finish only the previously declared but missing environment-ratio stratified CI."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1');sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import jfe_analysis as a
O=Path(sys.argv[1]);a.OUT=O;seeds=[123,42,3407]
env=pd.read_csv(O/'JARVIS_FE_ENVIRONMENT_FEATURES.csv').set_index('test_index');env=env[env.status=='OK']
rad=pd.read_parquet(O/'PER_CRYSTAL_RADIAL_FEATURES.parquet');rad=rad[rad.bin_id==-1]
corr,_=a.correlations_runtime();new=[]
for feature in ['cn_mean','bond_cv']:
 p=rad.pivot(index='test_index',columns='seed',values='ratio_mean').reindex(env.index).reindex(columns=seeds)
 z=env[['atom_count','density_g_cm3','mean_atomic_number','element_count','hydrogen_fraction']].copy()
 z.insert(1,'physical_edge_count',rad[rad.seed==123].set_index('test_index').reindex(env.index).physical_edge_count)
 ok=np.isfinite(env[feature])&np.isfinite(p).all(axis=1)&np.isfinite(z).all(axis=1);e=env[ok]
 x=np.repeat(e[feature].to_numpy()[:,None],3,axis=1);y=p.loc[e.index].to_numpy();zz=z.loc[e.index].to_numpy();labels=e.stratum.to_numpy();rng=np.random.default_rng(20261118)
 draw=np.column_stack([rng.choice(np.flatnonzero(labels==h),size=(999,np.sum(labels==h)),replace=True)for h in sorted(set(labels))])
 for method in ['spearman','pearson']:
  point=corr(x[None].copy(),y[None].copy(),zz[None].copy(),method=='spearman')[0]
  boot=np.concatenate([corr(x[d].copy(),y[d].copy(),zz[d].copy(),method=='spearman')for d in np.array_split(draw,64)])
  for k,adj in enumerate(['unadjusted','controlled']):
   for j,s in enumerate([*seeds,'three_seed_mean']):
    val=point[k,j]if j<3 else point[k].mean();v=boot[:,k,j]if j<3 else boot[:,k].mean(1);lo,hi=np.quantile(v,[.025,.975])
    new.append(dict(feature=feature,target='ratio_mean',method=method,adjustment=adj,seed=s,crystals=len(e),value=float(val),ci95_low=float(lo),ci95_high=float(hi),bootstrap='Within6fixedStrata_materialClusters_all3seeds'))
old=pd.read_csv(O/'ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION.csv');merged=pd.concat([old,pd.DataFrame(new)],ignore_index=True)
assert len(merged)==128 and not merged.duplicated(['feature','target','method','adjustment','seed']).any()
merged.to_csv(O/'ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION_v2.csv',index=False,mode='x')
record=dict(reason='Resume review found prespecified survey-uncertainty ratio_mean target absent from the prior supplemental table. Only32 missing rows computed;96 accepted old rows retained. No CrystalNN, sampling or existing main statistic rerun.',
 old_file_sha256=hashlib.sha256((O/'ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION.csv').read_bytes()).hexdigest(),new_rows=32,old_rows=96,combined_rows=128,
 authoritative_complete_table='ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION_v2.csv',sample_count=368,sample_sha256=hashlib.sha256((O/'ENVIRONMENT_SAMPLE_FROZEN.csv').read_bytes()).hexdigest(),GPU_used=False)
(O/'RESUME_ADDITIONAL_GAP_AND_COMPLETION.json').write_text(json.dumps(record,indent=2)+'\n')
print('MISSING_SUPPLEMENT_COMPLETED',32,'old rows preserved',96)
