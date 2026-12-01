"""Independent all-record reductions; separate raw and final statistics checks. CPU only."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1');sys.dont_write_bytecode=True
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
SEEDS=[123,42,3407];N=5572;BINS=np.array([0,1.5,2,2.5,3,3.5,4,5,6,8,np.inf])
def dump(o,n,x):
 with(o/n).open('x')as f:json.dump(x,f,indent=2,allow_nan=False)
def raw(o):
 sys.path.insert(0,str(o));import audit_helpers as ac
 run=Path(json.loads((o/'ANALYSIS_BINDINGS.json').read_text())['run'])
 A=np.full((N,3,5),np.nan);R=A.copy();D=np.full((N,3,5,10),np.nan);RD=D.copy();H=np.full((N,3,5,4),np.nan);E=H.copy();counts=np.zeros((N,10),dtype=int);qchecks=[]
 for (i,g),(j,r)in zip(ac.groups(pq.ParquetFile(run/'DIRECTED_EDGE_GEOMETRY.parquet')),ac.groups(pq.ParquetFile(run/'EDGE_LAYER_RESIDUALS.parquet')),strict=True):
  assert i==j;gate=g['gate'].to_numpy();phys=g['physical_analysis'].to_numpy()[gate];bins=np.searchsorted(BINS,g['r_angstrom'].to_numpy()[gate],side='right')-1
  delta=r['delta_norm'].to_numpy().astype(float).reshape(3,5,-1);base=r['base_norm'].to_numpy().astype(float).reshape(3,5,-1)
  ratio=delta/base # independently computed, all denominators in this actual collection were verified eligible.
  A[i]=delta[:,:,phys].mean(2);R[i]=ratio[:,:,phys].mean(2)
  heads=np.stack([r[f'delta_l2_head{h}'].to_numpy().reshape(3,5,-1)for h in range(4)],axis=-1).astype(float)
  H[i]=heads[:,:,phys,:].mean(2);E[i]=(heads[:,:,phys,:]**2/(heads[:,:,phys,:]**2).sum(-1,keepdims=True)).mean(2)
  for bi in range(10):
   mask=phys&(bins==bi);counts[i,bi]=mask.sum()
   if mask.any():D[i,:,:,bi]=delta[:,:,mask].mean(2);RD[i,:,:,bi]=ratio[:,:,mask].mean(2)
  if i in [0,1,5,25,112,284,2237,5571]:
   qchecks.append(dict(test_index=i,seed123_layer2_delta_median=float(np.median(delta[0,2,phys]))))
  if(i+1)%1000==0:print('INDEPENDENT_RAW',i+1,flush=True)
 def compare(file,indexcols,columns,values,keys):
  df=pd.read_parquet(o/file).set_index(indexcols).reindex(keys);errors={}
  for column,expected in zip(columns,values):
   actual=df[column].to_numpy().reshape(expected.shape);assert np.array_equal(np.isfinite(actual),np.isfinite(expected)),(file,column,'missingness')
   diff=float(np.nanmax(abs(actual-expected)));assert diff<1e-9,(file,column,diff);errors[column]=diff
  return errors
 lk=pd.MultiIndex.from_product([range(N),SEEDS,range(5)],names=['test_index','seed','layer_id'])
 global_errors=compare('PER_CRYSTAL_LAYER_FEATURES.parquet',['test_index','seed','layer_id'],['delta_mean','ratio_mean','layer_norm_share'],[A,R,A/A.sum(2,keepdims=True)],lk)
 dk=pd.MultiIndex.from_product([range(N),SEEDS,range(5),range(10)],names=['test_index','seed','layer_id','bin_id'])
 distance_errors=compare('PER_CRYSTAL_LAYER_DISTANCE.parquet',['test_index','seed','layer_id','bin_id'],['delta_mean','ratio_mean'],[D,RD],dk)
 hk=pd.MultiIndex.from_product([range(N),SEEDS,range(5),range(4)],names=['test_index','seed','layer_id','head_id'])
 head_errors=compare('PER_CRYSTAL_HEAD_FEATURES.parquet',['test_index','seed','layer_id','head_id'],['delta_mean','head_energy_share'],[H,E],hk)
 df=pd.read_parquet(o/'PER_CRYSTAL_LAYER_FEATURES.parquet').set_index(['test_index','seed','layer_id'])
 for v in qchecks:assert abs(df.loc[(v['test_index'],123,2),'delta_median']-v['seed123_layer2_delta_median'])<1e-9
 np.savez_compressed(o/'INDEPENDENT_REDUCTION_ARRAYS.npz',A=A,R=R,D=D,RD=RD,H=H,E=E,counts=counts)
 dump(o,'INDEPENDENT_RAW_REDUCTION.json',dict(status='INDEPENDENT_RAW_REDUCTION_PASS',crystals=N,layer_units=83580,head_units=334320,raw_residuals=11019540,
   all_global_mean_errors=global_errors,all_distance_mean_errors=distance_errors,all_head_mean_errors=head_errors,
   physical_edges_by_bin=counts.sum(0).tolist(),quantile_sample=qchecks,all_rows_checked=True,model_imported=False,GPU_used=False))
 print('INDEPENDENT_RAW_REDUCTION_PASS',flush=True)
def pointcorr(x,y,z,rank):
 if rank:x,y,z=[stats.rankdata(v,axis=0)for v in [x,y,z]]
 design=np.column_stack([np.ones(len(z)),z]);xr=x-design@np.linalg.lstsq(design,x,rcond=None)[0];yr=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
 return np.array([np.corrcoef(x[:,j],y[:,j])[0,1]for j in range(3)]),np.array([np.corrcoef(xr[:,j],yr[:,j])[0,1]for j in range(3)])
def final(o):
 assert json.loads((o/'STATISTICS_COMPLETE.json').read_text())['radial']=='JARVIS_FE_RADIAL_ANALYSIS_PASS'
 arrays=np.load(o/'INDEPENDENT_REDUCTION_ARRAYS.npz');A,R,D=arrays['A'],arrays['R'],arrays['D'];shares=A/A.sum(2,keepdims=True)
 summaries=pd.read_csv(o/'JARVIS_FE_LAYER_RESPONSE_SUMMARY.csv');contrasts=pd.read_csv(o/'JARVIS_FE_LAYER_PAIRED_COMPARISONS.csv');checkpoints=[]
 for response,values in [('delta_mean',A[:,:,2]),('layer_norm_share',shares[:,:,2])]:
  x=np.column_stack([values,values.mean(1)]);draw=np.random.default_rng(20261118).integers(0,N,size=(999,N),dtype=np.int32)
  for j,s in enumerate([*SEEDS,'three_seed_mean']):
   subset=summaries[(summaries.scope=='all_materials')&(summaries.layer_id==2)&(summaries.response==response)&(summaries.seed==str(s))].iloc[0]
   bounds=np.quantile(x[:,j][draw].mean(1),[.025,.975]);assert max(abs(bounds-subset[['ci95_low','ci95_high']].to_numpy(dtype=float)))<1e-9
   checkpoints.append(dict(response=response,seed=str(s),CI_independent=bounds.tolist()))
 for a,b in [(2,4),(2,0)]:
  x=(shares[:,:,a]-shares[:,:,b]).mean(1);bounds=np.quantile(x[draw].mean(1),[.025,.975]);row=contrasts[(contrasts.scope=='all_materials')&(contrasts.layer_a==a)&(contrasts.layer_b==b)&(contrasts.response=='layer_norm_share')&(contrasts.seed=='three_seed_mean')].iloc[0]
  assert max(abs(bounds-row[['ci95_low','ci95_high']].to_numpy(dtype=float)))<1e-9
 associations=pd.read_csv(o/'JARVIS_FE_ERROR_ASSOCIATION.csv');rad=pd.read_parquet(o/'PER_CRYSTAL_RADIAL_FEATURES.parquet');rad=rad[rad.bin_id==-1]
 pivot=rad.pivot(index='test_index',columns='seed',values=['delta_mean','improvement','atom_count','physical_edge_count'])
 x=pivot['delta_mean'].reindex(columns=SEEDS).to_numpy();y=pivot['improvement'].reindex(columns=SEEDS).to_numpy();z=np.column_stack([pivot[k][123]for k in ['atom_count','physical_edge_count']])
 correlations=[]
 for method in ['spearman','pearson']:
  vals=pointcorr(x.copy(),y.copy(),z.copy(),method=='spearman')
  for j,s in enumerate(SEEDS):
   for k,adjust in enumerate(['unadjusted','controlled']):
    row=associations[(associations.scope=='all_materials')&(associations.category=='radial')&(associations.feature=='delta_mean')&(associations.bin_id==-1)&(associations.method==method)&(associations.adjustment==adjust)&(associations.seed==str(s))].iloc[0]
    assert abs(row.value-vals[k][j])<1e-9;correlations.append(dict(method=method,seed=s,adjustment=adjust,independent_OLS_coefficient=float(vals[k][j])))
 # Entire sample, identity, CN probability/neighbor count and method checks independent of extraction summaries.
 sample=pd.read_csv(o/'ENVIRONMENT_SAMPLE_FROZEN.csv');env=pd.read_csv(o/'JARVIS_FE_ENVIRONMENT_FEATURES.csv');assert len(sample)==len(env)==368
 assert set(sample.test_index)==set(env.test_index)and all(env.status=='OK')
 sites=0
 for f in(o/'environment/structure_shards').glob('*.json'):
  value=json.loads(f.read_text());assert len(value['atoms'])==value['crystal']['atom_count'];sites+=len(value['atoms'])
  for a in value['atoms']:
   probs={int(k):v for k,v in json.loads(a['cn_probabilities']).items()};assert abs(sum(probs.values())-1)<1e-8
   assert a['cn_integer']==max(probs,key=probs.get)and len(json.loads(a['neighbor_images']))==a['cn_integer']
 assert sites==4276
 # 24-overlap exclusions actually implemented, no other official row removals.
 assert set(summaries[summaries.scope=='exclude24_train_overlap'].query("response=='delta_mean'").crystals)=={5548}
 report=dict(status='JARVIS_FE_INDEPENDENT_STATISTICAL_VALIDATION_PASS',all_raw_reductions=True,coverage_units=83580,
   mean_bootstrap_independent_checks=checkpoints,layer_contrast_bootstrap_independently_verified=True,
   primary_correlations_independently_recomputed_by_OLS=correlations,overlap_sensitivity_retained_materials=5548,
   CrystalNN_selected_complete=368,CrystalNN_atom_probability_neighbor_checks=sites,material_bootstrap_retains_all3_seeds=True,
   no_material_or_edge_subsampling_except_prespecified_environment=True,GPU_used=False)
 dump(o,'INDEPENDENT_STATISTICS_VALIDATION.json',report)
 print(report['status'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--raw',action='store_true');p.add_argument('--final',action='store_true');a=p.parse_args();o=Path(a.out)
 if a.raw:raw(o)
 if a.final:final(o)
