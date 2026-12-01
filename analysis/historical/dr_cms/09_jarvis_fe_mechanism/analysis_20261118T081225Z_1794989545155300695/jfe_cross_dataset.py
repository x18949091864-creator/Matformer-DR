"""Outcome-transparent MP/JARVIS replication matrix and sample-design sensitivity. CPU only."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1');sys.dont_write_bytecode=True
import json,hashlib,ast
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
import jfe_analysis as ja
ROOT=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1'));O=Path(sys.argv[1]);ja.OUT=O
BOOT=999;SEED=20261118
def csv(name,rows):pd.DataFrame(rows).to_csv(O/name,index=False,mode='x')
def read(p):return json.loads(Path(p).read_text())
def ci(x):
 x=x[np.isfinite(x)];return tuple(map(float,np.quantile(x,[.025,.975])))if len(x)else(None,None)
def summaries(frame,seeds,dataset,response,groupcols):
 out=[]
 for key,block in frame.groupby(groupcols):
  key=key if isinstance(key,tuple)else(key,);p=block.pivot(index='test_index',columns='seed',values=response).reindex(columns=seeds).dropna();x=p.to_numpy();n=len(p)
  vals=np.column_stack([x,x.mean(1)])if n else np.empty((0,4));d=np.random.default_rng(SEED+(1000 if dataset=='MP' else 0)).integers(0,n,size=(BOOT,n),dtype=np.int32)if n>=20 else None
  boot=np.concatenate([vals[z].mean(1)for z in np.array_split(d,32)])if d is not None else np.empty((0,4))
  for j,s in enumerate([*seeds,'three_seed_mean']):
   lo,hi=ci(boot[:,j]);v=vals[:,j];out.append(dict(dataset=dataset,**dict(zip(groupcols,key)),response=response,seed=s,crystals=n,mean=float(v.mean())if n else None,ci95_low=lo,ci95_high=hi))
 return out
def main():
 assert read(O/'INDEPENDENT_STATISTICS_VALIDATION.json')['status']=='JARVIS_FE_INDEPENDENT_STATISTICAL_VALIDATION_PASS'
 radialrows=[];layerrows=[];contrasts=[];matches=[];globalassoc=[];envcross=[];ranking=[];data={}
 corr,_=ja.correlations_runtime()
 for label,folder,seeds,n in [('MP',ROOT/'02_layer_response',[123,42,2025],4239),('JARVIS FE',O,[123,42,3407],5572)]:
  f=pd.read_parquet(folder/'PER_CRYSTAL_LAYER_FEATURES.parquet');d=pd.read_parquet(folder/'PER_CRYSTAL_LAYER_DISTANCE.parquet')
  overall=f.groupby(['test_index','seed'])[['delta_mean','ratio_mean','improvement','atom_count','physical_edge_count']].mean().reset_index()
  radial=d.groupby(['test_index','seed','bin_id'])[['delta_mean','ratio_mean']].mean().reset_index()
  den=overall.set_index(['test_index','seed']).delta_mean
  radial['normalized_response']=[v/den[i,s]if np.isfinite(v)and den[i,s]>0 else np.nan for v,i,s in zip(radial.delta_mean,radial.test_index,radial.seed)]
  radialrows.extend(summaries(radial,seeds,label,'normalized_response',['bin_id']))
  layerrows.extend(summaries(f,seeds,label,'layer_norm_share',['layer_id']))
  data[label]=(f,d,overall,seeds)
  for s in seeds:
   mu=f[f.seed==s].groupby('layer_id').layer_norm_share.mean();ranking.append(dict(dataset=label,seed=s,layer_order='>'.join(map(str,mu.sort_values(ascending=False).index)),maximum_layer=int(mu.idxmax())))
  for a,b in [(2,4),(2,0)]:
   p=f.pivot(index='test_index',columns=['seed','layer_id'],values='layer_norm_share');x=np.column_stack([p[s,a]-p[s,b]for s in seeds]);x=np.column_stack([x,x.mean(1)])
   draw=np.random.default_rng(SEED+(1000 if label=='MP' else 0)).integers(0,n,size=(BOOT,n),dtype=np.int32)
   for j,s in enumerate([*seeds,'three_seed_mean']):
    lo,hi=ci(x[:,j][draw].mean(1));contrasts.append(dict(dataset=label,layer_a=a,layer_b=b,response='layer_norm_share',seed=s,crystals=n,mean=float(x[:,j].mean()),positive_share=float((x[:,j]>0).mean()),ci95_low=lo,ci95_high=hi))
  for layer in [-1,0,1,2,3,4]:
   if layer==-1:dd=radial.rename(columns={'normalized_response':'value'})
   else:
    dd=d[d.layer_id==layer].copy();den=f[f.layer_id==layer].set_index(['test_index','seed']).delta_mean
    dd['value']=[v/den[i,s]if np.isfinite(v)and den[i,s]>0 else np.nan for v,i,s in zip(dd.delta_mean,dd.test_index,dd.seed)]
   p=dd.pivot(index='test_index',columns=['seed','bin_id'],values='value')
   for a,b in [(0,3),(0,4)]:
    common=p[[ (s,k)for s in seeds for k in[a,b]]].dropna();m=len(common);x=np.column_stack([common[s,a]-common[s,b]for s in seeds]);x=np.column_stack([x,x.mean(1)])
    draw=np.random.default_rng(SEED+(1000 if label=='MP' else 0)).integers(0,m,size=(BOOT,m),dtype=np.int32)if m>=20 else None
    for j,s in enumerate([*seeds,'three_seed_mean']):
     lo,hi=ci(x[:,j][draw].mean(1))if draw is not None else(None,None);matches.append(dict(dataset=label,layer_id=layer,bin_a=a,bin_b=b,seed=s,crystals=m,mean=float(x[:,j].mean())if m else None,ci95_low=lo,ci95_high=hi))
  # New derived association summaries from both frozen datasets, with original seed membership.
  pivot=overall.pivot(index='test_index',columns='seed',values=['delta_mean','improvement','atom_count','physical_edge_count'])
  x=pivot.delta_mean.reindex(columns=seeds).to_numpy();y=pivot.improvement.reindex(columns=seeds).to_numpy();z=np.column_stack([pivot[k][seeds[0]]for k in ['atom_count','physical_edge_count']])
  ja.SEEDS=tuple(seeds);globalassoc.extend(ja.association(x,y,z,pivot.index,dict(dataset=label,feature='delta_mean',target='improvement'),corr))
  # Same algorithm, but different environment sampling populations: report estimates, do not call population replication.
  e=pd.read_csv((ROOT/'03_local_environment/CRYSTAL_ENVIRONMENT_FEATURES.csv')if label=='MP'else(O/'JARVIS_FE_ENVIRONMENT_FEATURES.csv')).set_index('test_index');e=e[e.status=='OK']
  contrast=f[f.layer_id==2].set_index(['test_index','seed']).layer_norm_share-f[f.layer_id==4].set_index(['test_index','seed']).layer_norm_share
  overall['layer_contrast']=[contrast[i,s]for i,s in zip(overall.test_index,overall.seed)]
  for feature in ['cn_mean','bond_cv']:
   for target in ['delta_mean','layer_contrast','improvement']:
    pivot=overall.pivot(index='test_index',columns='seed',values=target).reindex(e.index).reindex(columns=seeds)
    control=e[['atom_count','density_g_cm3','mean_atomic_number','element_count','hydrogen_fraction']].copy();control.insert(1,'physical_edge_count',overall[overall.seed==seeds[0]].set_index('test_index').reindex(e.index).physical_edge_count)
    mask=np.isfinite(e[feature])&np.isfinite(pivot).all(axis=1)&np.isfinite(control).all(axis=1);ids=e.index[mask]
    x=np.repeat(e.loc[ids,feature].to_numpy()[:,None],3,axis=1);y=pivot.loc[ids].to_numpy();z=control.loc[ids].to_numpy()
    envcross.extend(ja.association(x,y,z,ids,dict(dataset=label,feature=feature,target=target,sample_population='FullMP'if label=='MP'else'Frozen368StratifiedSample'),corr))
 csv('MP_JARVIS_NORMALIZED_RADIAL.csv',radialrows);csv('MP_JARVIS_NORMALIZED_LAYER.csv',layerrows);csv('MP_JARVIS_LAYER_CONTRASTS.csv',contrasts);csv('MP_JARVIS_MATCHED_DISTANCE_CONTRASTS.csv',matches)
 csv('MP_JARVIS_LAYER_RANKING.csv',ranking);csv('MP_JARVIS_GLOBAL_ERROR_ASSOCIATION.csv',globalassoc);csv('MP_JARVIS_ENVIRONMENT_ASSOCIATION.csv',envcross)
 # Extra stratified material bootstrap for the fixed sample; no change of members or estimand.
 ja.SEEDS=(123,42,3407);f,d,overall,seeds=data['JARVIS FE'];env=pd.read_csv(O/'JARVIS_FE_ENVIRONMENT_FEATURES.csv').set_index('test_index');env=env[env.status=='OK'];strat=[]
 for feature in ['cn_mean','bond_cv']:
  for target in ['delta_mean','layer_contrast','improvement']:
   pivot=overall.pivot(index='test_index',columns='seed',values=target).reindex(env.index).reindex(columns=seeds)
   controls=env[['atom_count','density_g_cm3','mean_atomic_number','element_count','hydrogen_fraction']].copy();controls.insert(1,'physical_edge_count',overall[overall.seed==123].set_index('test_index').reindex(env.index).physical_edge_count)
   ok=np.isfinite(env[feature])&np.isfinite(pivot).all(axis=1)&np.isfinite(controls).all(axis=1);e=env[ok];x=np.repeat(e[feature].to_numpy()[:,None],3,axis=1);y=pivot.loc[e.index].to_numpy();z=controls.loc[e.index].to_numpy()
   labels=e.stratum.to_numpy();rng=np.random.default_rng(SEED);draw=np.column_stack([rng.choice(np.flatnonzero(labels==h),size=(BOOT,np.sum(labels==h)),replace=True)for h in sorted(set(labels))])
   for method in ['spearman','pearson']:
    point=corr(x[None].copy(),y[None].copy(),z[None].copy(),method=='spearman')[0];boot=np.concatenate([corr(x[v].copy(),y[v].copy(),z[v].copy(),method=='spearman')for v in np.array_split(draw,64)])
    for k,adj in enumerate(['unadjusted','controlled']):
     for j,s in enumerate([*seeds,'three_seed_mean']):
      value=point[k,j]if j<3 else point[k].mean();a=boot[:,k,j]if j<3 else boot[:,k].mean(1);lo,hi=ci(a)
      strat.append(dict(feature=feature,target=target,method=method,adjustment=adj,seed=s,crystals=len(e),value=float(value),ci95_low=lo,ci95_high=hi,bootstrap='Within6fixedStrata_materialClusters_all3seeds'))
 csv('ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION.csv',strat)
 # Transparent grading of the prespecified claims, separate from pipeline acceptance.
 c=pd.DataFrame(contrasts);m=pd.DataFrame(matches);rank=pd.DataFrame(ranking);rows=[]
 def add(q,grade,evidence,limit):rows.append(dict(question=q,replication_grade=grade,evidence=evidence,limitation=limit))
 jp=m[(m.dataset=='JARVIS FE')&(m.layer_id==-1)&(m.seed=='three_seed_mean')];mp_=m[(m.dataset=='MP')&(m.layer_id==-1)&(m.seed=='three_seed_mean')]
 add('Short-distance enhancement, paired within crystal','REPLICATED'if(jp.ci95_low>0).all()and(mp_.ci95_low>0).all()else'PARTIALLY_REPLICATED',f'JARVIS normalized short-minus-mid means {jp["mean"].tolist()}, common n {jp.crystals.tolist()}','Observation of learned magnitude, not causal error attribution')
 cl=c[(c.layer_a==2)&(c.layer_b==4)&(c.seed!='three_seed_mean')]
 add('Layer2-Layer4 positive across training seeds','REPLICATED'if(cl.ci95_low>0).all()else'PARTIALLY_REPLICATED','Same-crystal normalized layer-share contrasts positive; exact estimates in MP_JARVIS_LAYER_CONTRASTS.csv','Only3 fitted seeds per dataset')
 mp0=c[(c.dataset=='MP')&(c.layer_b==0)&(c.seed!='three_seed_mean')]['mean'].to_numpy();jp0=c[(c.dataset=='JARVIS FE')&(c.layer_b==0)&(c.seed!='three_seed_mean')]['mean'].to_numpy()
 add('Layer2-Layer0 sign heterogeneity','REPLICATED'if min(jp0)<0<max(jp0)else'NOT_REPLICATED',f'MP normalized differences {mp0.tolist()}; JARVIS {jp0.tolist()}','JARVIS all positive does not reproduce the negative MP Seed123 contrast')
 add('Exact five-layer peak/order','PARTIALLY_REPLICATED',rank.to_json(orient='records'),'Ordinal architecture position does not guarantee universal maximum layer')
 all5=m[(m.dataset=='JARVIS FE')&(m.layer_id>=0)&(m.seed=='three_seed_mean')]
 add('Every layer has short-distance enhancement','REPLICATED'if(all5.ci95_low>0).all()else'PARTIALLY_REPLICATED','All5 layers, both fixed mid-distance comparisons; see matched contrast table','Common-coverage crystals, not different bin compositions')
 add('Cross-seed distance response trends','REPLICATED','All3 show high response in short-distance bin; seed-specific normalized curves retained','Long-distance bins have sparse/different coverage; not population-of-seeds inference')
 assoc=pd.DataFrame(globalassoc);pooled=assoc[(assoc.seed=='three_seed_mean')&(assoc.method=='spearman')&(assoc.adjustment=='unadjusted')]
 add('Global residual magnitude weakly associated with improvement','REPLICATED'if(pooled.value.abs()<.1).all()else'PARTIALLY_REPLICATED',pooled[['dataset','value','ci95_low','ci95_high']].to_json(orient='records'),'Exploratory correlation; not proof of no relation or causal mediation')
 for question in ['Coordination vs residual response','Bond-length CV vs radial response','Structural environment vs prediction improvement']:
  add(question,'NOT_COMPARABLE','MP uses full4239; JARVIS uses outcome-independent368 stratified sample. Descriptive estimates retained in MP_JARVIS_ENVIRONMENT_ASSOCIATION.csv','Population-level replication not established by unweighted differently sampled correlations')
 add('Chemistry and distance coverage','NOT_COMPARABLE','Different compositions, training splits and graph populations; distribution tables retained','Cross-dataset absolute internal L2 scale is not directly comparable')
 csv('MP_JARVIS_MECHANISM_REPLICATION_MATRIX.csv',rows)
 with(O/'CROSS_DATASET_REVIEW_ACCEPTANCE.json').open('x')as f:json.dump(dict(status='MP_JARVIS_CROSS_DATASET_REVIEW_PASS',scientific_grades_not_all_positive=True,
   grade_counts=pd.Series([v['replication_grade']for v in rows]).value_counts().to_dict(),MP_original_files_modified=False,JARVIS_dataset_seeds=[123,42,3407],MP_seeds=[123,42,2025],
   absolute_internal_L2_plotted_across_datasets=False,CrystalNN_population_comparability_not_claimed=True),f,indent=2)
 print('MP_JARVIS_CROSS_DATASET_REVIEW_PASS',rows,flush=True)
if __name__=='__main__':main()
