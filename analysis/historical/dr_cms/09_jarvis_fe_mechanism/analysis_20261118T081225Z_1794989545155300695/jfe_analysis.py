"""Stream all saved residuals; crystal-weighted CPU analysis, clustered across3 seeds."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');sys.dont_write_bytecode=True
import argparse,json,csv,hashlib,ast,types,time,math
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats
ROOT=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1'))
SEEDS=(123,42,3407);N=5572;BOOT=999;BOOT_SEED=20261118
BINS=np.array([0,1.5,2,2.5,3,3.5,4,5,6,8,np.inf]);PAIRS=((2,4),(2,0),(1,0),(2,1),(3,2),(4,3))
NUM=['delta_mean','delta_median','delta_sd','delta_p10','delta_p25','delta_p75','delta_p90','delta_p99','base_mean',
 'ratio_mean','ratio_median','ratio_sd','ratio_p10','ratio_p25','ratio_p75','ratio_p90','ratio_p99',
 'layer_norm_share','layer_ratio_share','delta_within_crystal_normalized','head_energy_share','head_hhi','effective_heads',
 'improvement','ae_matformer','ae_dr','y_true']
IDS=['seed','test_index','layer_id','head_id','bin_id','atom_count','physical_edge_count','edge_count','ratio_count']
SCHEMA=pa.schema([(k,pa.int32())for k in IDS]+[(k,pa.float64())for k in NUM]+[('material_id',pa.string()),('structure_sha256',pa.string())])
OUT=None;DRAWS={};DESIGNS={}
def read(p):return json.loads(Path(p).read_text())
def dump(n,x):
 with(OUT/n).open('x')as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def csvout(n,x):
 df=x if isinstance(x,pd.DataFrame)else pd.DataFrame(x);df.to_csv(OUT/n,index=False,mode='x')
def require(x,s):
 if not x:raise ValueError(s)
def load_ast(path,names,env):
 t=Path(path).read_text();nodes=[n for n in ast.parse(t).body if isinstance(n,ast.FunctionDef)and n.name in names]
 require(len(nodes)==len(names),'Source functions missing');exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
 return {n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()for n in nodes}
class Writer:
 def __init__(self,name):self.file=pq.ParquetWriter(OUT/name,SCHEMA,compression='zstd');self.cache=[];self.rows=0
 def add(self,rows):
  self.cache.extend(rows);self.rows+=len(rows)
  if len(self.cache)>=8192:self.flush()
 def flush(self):
  if self.cache:self.file.write_table(pa.Table.from_pylist(self.cache,schema=SCHEMA),row_group_size=32768);self.cache=[]
 def close(self):self.flush();self.file.close()
def desc(x,prefix):
 x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
 keys=['mean','median','sd','p10','p25','p75','p90','p99']
 if not len(x):return {prefix+k:None for k in keys}
 q=np.quantile(x,[.5,.1,.25,.75,.9,.99])
 return dict(zip([prefix+k for k in keys],[float(x.mean()),float(q[0]),float(x.std(ddof=1))if len(x)>1 else None,*map(float,q[1:])]))
def derive(i,g,r,meta,paired,ac):
 gate=ac.array(g,'gate');sel=np.flatnonzero(gate);physical=ac.array(g,'physical_analysis')[gate];distance=ac.array(g,'r_angstrom')[gate];bins=np.searchsorted(BINS,distance,side='right')-1
 shape=(3,5,len(sel));delta,base,ratio=(ac.array(r,k).reshape(shape).astype(float)for k in ['delta_norm','base_norm','ratio'])
 dh=np.stack([ac.array(r,f'delta_l2_head{h}').reshape(shape)for h in range(4)],axis=-1).astype(float)
 bh=np.stack([ac.array(r,f'base_l2_head{h}').reshape(shape)for h in range(4)],axis=-1).astype(float)
 means=delta[:,:,physical].mean(2);rmeans=np.nanmean(ratio[:,:,physical],axis=2)
 shares=np.divide(means,means.sum(1,keepdims=True),out=np.full_like(means,np.nan),where=means.sum(1,keepdims=True)>0)
 rshares=np.divide(rmeans,rmeans.sum(1,keepdims=True),out=np.full_like(rmeans,np.nan),where=rmeans.sum(1,keepdims=True)>0)
 energy=np.divide(dh**2,(dh**2).sum(-1,keepdims=True),out=np.full_like(dh,np.nan),where=(dh**2).sum(-1,keepdims=True)>0)
 entropy=-np.sum(np.where(energy>0,energy*np.log(np.maximum(energy,1e-300)),0),axis=-1)
 layers=[];heads=[];radial=[]
 baseinfo=dict(test_index=i,material_id=meta['material_id'],structure_sha256=meta['structure_sha256'],atom_count=int(ac.array(g,'atom_count')[0]),physical_edge_count=int(physical.sum()))
 for si,seed in enumerate(SEEDS):
  pair=paired[seed,i];identity=dict(**baseinfo,seed=seed,improvement=float(pair['improvement']),ae_matformer=float(pair['AE_A0']),ae_dr=float(pair['AE_DR']),y_true=float(pair['y_true']))
  for bi in range(-1,10):
   mask=physical&((bins==bi)if bi>=0 else True);n=int(mask.sum())
   for l in range(5):
    d,b,rr=delta[si,l,mask],base[si,l,mask],ratio[si,l,mask]
    row=dict(**identity,layer_id=l,head_id=-1,bin_id=bi,edge_count=n,ratio_count=int(np.isfinite(rr).sum()),base_mean=float(b.mean())if n else None,
     layer_norm_share=float(shares[si,l])if bi==-1 else None,layer_ratio_share=float(rshares[si,l])if bi==-1 else None,
     delta_within_crystal_normalized=float(d.mean()/means[si,l])if n and means[si,l]>0 else None,
     **desc(d,'delta_'),**desc(rr,'ratio_'))
    if bi==-1:
     en=energy[si,l,mask];row.update(head_hhi=float(np.nanmean((en**2).sum(-1))),effective_heads=float(np.nanmean(np.exp(entropy[si,l,mask]))))
    layers.append(row)
   dm=delta[si,:,mask] if False else delta[si][:,mask].mean(0)
   bm=base[si][:,mask].mean(0);rm=ratio[si][:,mask].mean(0)
   globalmean=float(means[si].mean())
   radial.append(dict(**identity,layer_id=-1,head_id=-1,bin_id=bi,edge_count=n,ratio_count=int(np.isfinite(rm).sum()),base_mean=float(bm.mean())if n else None,
     delta_within_crystal_normalized=float(dm.mean()/globalmean)if n and globalmean>0 else None,**desc(dm,'delta_'),**desc(rm,'ratio_')))
  for l in range(5):
   for h in range(4):
    b=bh[si,l,:,h];pos=b[b>0];threshold=.001*np.median(pos)if len(pos)else np.inf
    hr=np.divide(dh[si,l,:,h],b,out=np.full_like(b,np.nan),where=b>threshold)
    d,bp,rr=dh[si,l,physical,h],b[physical],hr[physical]
    heads.append(dict(**identity,layer_id=l,head_id=h,bin_id=-1,edge_count=int(physical.sum()),ratio_count=int(np.isfinite(rr).sum()),
      base_mean=float(bp.mean()),head_energy_share=float(np.nanmean(energy[si,l,physical,h])),**desc(d,'delta_'),**desc(rr,'ratio_')))
 return layers,heads,radial
def features():
 b=read(OUT/'ANALYSIS_BINDINGS.json');p=read(b['input_bindings']);require(read(OUT/'JARVIS_FE_COLLECTION_FINAL_AUDIT.json')['status']=='JARVIS_FE_COLLECTION_FINAL_AUDIT_PASS','Audit gate')
 import audit_helpers as ac
 meta=pd.read_csv(OUT/'CRYSTAL_GEOMETRY_COUNTS.csv').to_dict('records');paired={(int(x['seed']),int(x['test_index'])):x for x in pd.read_csv(p['paired_predictions']).to_dict('records')}
 run=Path(b['run']);writers={k:Writer(k+'.parquet')for k in ['PER_CRYSTAL_LAYER_FEATURES','PER_CRYSTAL_LAYER_DISTANCE','PER_CRYSTAL_HEAD_FEATURES','PER_CRYSTAL_RADIAL_FEATURES']}
 units=0
 for (i,g),(j,r)in zip(ac.groups(pq.ParquetFile(run/'DIRECTED_EDGE_GEOMETRY.parquet')),ac.groups(pq.ParquetFile(run/'EDGE_LAYER_RESIDUALS.parquet')),strict=True):
  require(i==j==units,'Group order mismatch');layer,head,radial=derive(i,g,r,meta[i],paired,ac)
  writers['PER_CRYSTAL_LAYER_FEATURES'].add([x for x in layer if x['bin_id']==-1]);writers['PER_CRYSTAL_LAYER_DISTANCE'].add([x for x in layer if x['bin_id']>=0])
  writers['PER_CRYSTAL_HEAD_FEATURES'].add(head);writers['PER_CRYSTAL_RADIAL_FEATURES'].add(radial);units+=1
  if units%1000==0:print('FEATURE_CRYSTALS',units,flush=True)
 for w in writers.values():w.close()
 require(units==N and writers['PER_CRYSTAL_LAYER_FEATURES'].rows==83580,'Feature grid mismatch')
 pd.read_parquet(OUT/'PER_CRYSTAL_RADIAL_FEATURES.parquet').to_csv(OUT/'JARVIS_FE_CRYSTAL_RADIAL_FEATURES.csv',index=False,mode='x')
 dump('FEATURE_EXTRACTION_COMPLETE.json',dict(crystals=units,rows={k:w.rows for k,w in writers.items()},raw_residual_rows=11019540,
   head_distance_features='Not generated; all original per-edge/per-head data retained, full-distance head summaries generated. No edge sampling.',CPU_only=True))
 print('FEATURE_EXTRACTION_COMPLETE',flush=True)
def draws(index):
 ids=np.asarray(index,dtype='<i4');key=hashlib.sha256(ids.tobytes()).hexdigest()
 if key not in DRAWS:
  rng=np.random.default_rng(BOOT_SEED);d=rng.integers(0,len(ids),size=(BOOT,len(ids)),dtype=np.int32)
  DRAWS[key]=d;DESIGNS[key]=dict(materials=len(ids),rng_seed=BOOT_SEED,replicates=BOOT,material_ids_sha256=key,draw_matrix_sha256=hashlib.sha256(d.astype('<i4').tobytes()).hexdigest())
 return DRAWS[key]
def interval(a):
 a=np.asarray(a);a=a[np.isfinite(a)];return tuple(map(float,np.quantile(a,[.025,.975])))if len(a)else(None,None)
def means(x,index):
 if len(x)<20:return [(None,None)]*x.shape[1]
 d=draws(index);m=np.concatenate([x[z].mean(1)for z in np.array_split(d,32)])
 return [interval(m[:,j])for j in range(m.shape[1])]
def summary(df,keys,responses,scope='all_materials'):
 result=[]
 for k,block in df.groupby(keys,sort=True):
  identity=dict(zip(keys,k if isinstance(k,tuple)else(k,)))
  for feature in responses:
   pivot=block.pivot(index='test_index',columns='seed',values=feature).reindex(columns=SEEDS).dropna();a=pivot.to_numpy()
   allx=np.column_stack([a,a.mean(1)])if len(a)else np.empty((0,4));cis=means(allx,pivot.index)
   for j,seed in enumerate((*SEEDS,'three_seed_mean')):
    v=allx[:,j];raw=block[block.test_index.isin(pivot.index)];raw=raw if j==3 else raw[raw.seed==seed]
    w=raw.ratio_count if feature=='ratio_mean'else raw.edge_count
    q=np.quantile(v,[.1,.5,.9])if len(v)else[None]*3
    result.append(dict(scope=scope,**identity,response=feature,seed=seed,crystals=len(v),crystal_coverage=len(v)/N,
      mean=float(v.mean())if len(v)else None,median=float(q[1])if len(v)else None,sd=float(v.std(ddof=1))if len(v)>1 else None,p10=float(q[0])if len(v)else None,p90=float(q[2])if len(v)else None,
      ci95_low=cis[j][0],ci95_high=cis[j][1],edge_seed_observations=int(raw.edge_count.sum()),
      physical_edges_per_seed=int(raw[raw.seed==SEEDS[0]].edge_count.sum())if j==3 else int(raw.edge_count.sum()),
      edge_weighted_mean=float(np.sum(raw[feature]*w)/w.sum())if w.sum()>0 else None))
 return result
def contrast_rows(frame,kind,scope):
 result=[]
 if kind=='layer':
  for feature in ['delta_mean','ratio_mean','layer_norm_share']:
   pivot=frame.pivot(index='test_index',columns=['seed','layer_id'],values=feature)
   for a,b in PAIRS:
    matrix=np.column_stack([(pivot[s,a]-pivot[s,b]).to_numpy()for s in SEEDS]);matrix=np.column_stack([matrix,matrix.mean(1)])
    ci=means(matrix,pivot.index)
    for j,s in enumerate((*SEEDS,'three_seed_mean')):
     v=matrix[:,j];result.append(dict(scope=scope,kind='layer',layer_a=a,layer_b=b,response=feature,seed=s,crystals=len(v),mean=float(v.mean()),
      positive_share=float((v>0).mean()),ci95_low=ci[j][0],ci95_high=ci[j][1]))
 else:
  for layer,part in frame.groupby('layer_id'):
   for feature in ['delta_mean','ratio_mean','delta_within_crystal_normalized']:
    p=part.pivot(index='test_index',columns=['seed','bin_id'],values=feature)
    for a,b in [(0,3),(0,4)]:
     common=p[[ (s,i)for s in SEEDS for i in[a,b]]].dropna();x=np.column_stack([common[s,a]-common[s,b]for s in SEEDS]);x=np.column_stack([x,x.mean(1)])
     ci=means(x,common.index)
     for j,s in enumerate((*SEEDS,'three_seed_mean')):
      v=x[:,j];result.append(dict(scope=scope,kind='distance',layer_id=layer,bin_a=a,bin_b=b,response=feature,seed=s,crystals=len(v),mean=float(v.mean())if len(v)else None,
       positive_share=float((v>0).mean())if len(v)else None,ci95_low=ci[j][0],ci95_high=ci[j][1]))
 return result
def correlations_runtime():
 env={'np':np,'stats':stats};hashes=load_ast(ROOT/'03_local_environment/environment_analysis.py',['centered','correlations'],env)
 return env['correlations'],hashes
def association(x,y,z,index,metadata,corr):
 out=[];n=len(x);design=draws(index)if n>=20 else None
 for method in ['spearman','pearson']:
  if design is None:point=np.full((2,3),np.nan);boot=np.empty((0,2,3))
  else:
   point=corr(x[None].copy(),y[None].copy(),z[None].copy(),method=='spearman')[0]
   boot=np.concatenate([corr(x[d].copy(),y[d].copy(),z[d].copy(),method=='spearman')for d in np.array_split(design,64)])
  for adj in range(2):
   for j,seed in enumerate((*SEEDS,'three_seed_mean')):
    value=point[adj,j]if j<3 else point[adj].mean();samples=boot[:,adj,j]if j<3 else boot[:,adj].mean(1);lo,hi=interval(samples)
    out.append(dict(**metadata,method=method,adjustment='unadjusted'if adj==0 else'controlled',controls='atom_count+physical_edge_count'if z.shape[1]==2 else'atom_count+physical_edge_count+density+meanZ+element_count+hydrogen_fraction',
      seed=seed,crystals=n,value=float(value)if np.isfinite(value)else None,ci95_low=lo,ci95_high=hi,valid_bootstrap_replicates=int(np.isfinite(samples).sum()),exploratory=True))
 return out
def assoc_frame(block,feature,corr,metadata,target='improvement'):
 p=block.pivot(index='test_index',columns='seed',values=[feature,target,'atom_count','physical_edge_count']).dropna()
 x=p[feature].reindex(columns=SEEDS).to_numpy();y=p[target].reindex(columns=SEEDS).to_numpy();z=np.column_stack([p[k][SEEDS[0]]for k in ['atom_count','physical_edge_count']])
 return association(x,y,z,p.index,metadata,corr)
def stats_main():
 allf=pd.read_parquet(OUT/'PER_CRYSTAL_LAYER_FEATURES.parquet');distance=pd.read_parquet(OUT/'PER_CRYSTAL_LAYER_DISTANCE.parquet')
 radial=pd.read_parquet(OUT/'PER_CRYSTAL_RADIAL_FEATURES.parquet');heads=pd.read_parquet(OUT/'PER_CRYSTAL_HEAD_FEATURES.parquet')
 p=read(read(OUT/'ANALYSIS_BINDINGS.json')['input_bindings']);over=read(p['overlap_audit']);exclude={v['test_index']for v in over['cross_split_overlap_records']if v['other_split']=='train'and v['same_exact_atoms_raw_positions']}
 require(len(exclude)==24,'Known overlap set changed')
 corr,hashes=correlations_runtime();associations=[];layercontrasts=[];distancecontrasts=[];summaries=[]
 for scope,drop in [('all_materials',set()),('exclude24_train_overlap',exclude)]:
  af,df,rf=(v[~v.test_index.isin(drop)]for v in [allf,distance,radial])
  rs=summary(rf,['bin_id'],['delta_mean','base_mean','ratio_mean','delta_within_crystal_normalized'],scope)
  ls=summary(af,['layer_id'],['delta_mean','base_mean','ratio_mean','layer_norm_share'],scope)
  ds=summary(df,['layer_id','bin_id'],['delta_mean','ratio_mean','delta_within_crystal_normalized'],scope)
  summaries.append((scope,rs,ls,ds));layercontrasts.extend(contrast_rows(af,'layer',scope));distancecontrasts.extend(contrast_rows(pd.concat([df,rf],ignore_index=True),'distance',scope))
  # All prespecified radial-bin and layer-bin correlations, no favorable selection.
  for category,frame,keys in [('radial',rf,['bin_id']),('layer',pd.concat([af,df],ignore_index=True),['layer_id','bin_id'])]:
   for key,block in frame.groupby(keys,sort=True):
    key=key if isinstance(key,tuple)else(key,);identity=dict(zip(keys,map(int,key)))
    for feature in ['delta_mean','ratio_mean']:
     associations.extend(assoc_frame(block,feature,corr,dict(scope=scope,category=category,feature=feature,**identity)))
   print('ASSOCIATIONS',scope,category,flush=True)
  for a,b in [(2,4),(2,0)]:
   block=af[af.layer_id==a].copy().set_index(['seed','test_index']);other=af[af.layer_id==b].set_index(['seed','test_index'])
   for feature in ['delta_mean','ratio_mean','layer_norm_share']:
    z=block.copy();z[feature]=block[feature]-other[feature]
    associations.extend(assoc_frame(z.reset_index(),feature,corr,dict(scope=scope,category='layer_contrast',layer_id=a,other_layer_id=b,bin_id=-1,feature=feature)))
 for filename,k in [('JARVIS_FE_RADIAL_DISTANCE_BINS.csv',1),('JARVIS_FE_LAYER_RESPONSE_SUMMARY.csv',2),('JARVIS_FE_LAYER_DISTANCE_RESPONSE.csv',3)]:csvout(filename,[v for x in summaries for v in x[k]])
 csvout('JARVIS_FE_LAYER_PAIRED_COMPARISONS.csv',layercontrasts);csvout('JARVIS_FE_DISTANCE_PAIRED_COMPARISONS.csv',distancecontrasts)
 hs=summary(heads,['layer_id','head_id'],['delta_mean','ratio_mean','head_energy_share']);csvout('JARVIS_FE_HEAD_RESPONSE_SUMMARY.csv',hs)
 consistency=[]
 for category,frame,keys in [('radial',radial,['bin_id']),('layer',pd.concat([allf,distance],ignore_index=True),['layer_id','bin_id'])]:
  for key,block in frame.groupby(keys,sort=True):
   key=key if isinstance(key,tuple)else(key,)
   for feature in ['delta_mean','ratio_mean']:
    pivot=block.pivot(index='test_index',columns='seed',values=feature)
    for a,b in combinations(SEEDS,2):
     v=pivot[[a,b]].dropna();rho=stats.spearmanr(v[a],v[b]).statistic if len(v)>=20 and v[a].nunique()>1 and v[b].nunique()>1 else np.nan
     consistency.append(dict(category=category,**dict(zip(keys,key)),feature=feature,seed_a=a,seed_b=b,crystals=len(v),spearman_rho=rho))
 csvout('JARVIS_FE_SEED_CONSISTENCY.csv',consistency)
 # Environment is descriptive for the frozen sample; original stratum weights only for population summaries.
 env=pd.read_csv(OUT/'JARVIS_FE_ENVIRONMENT_FEATURES.csv');env=env[env.status=='OK'].set_index('test_index')
 globalrad=radial[radial.bin_id==-1].copy();contrast=allf[allf.layer_id==2].set_index(['seed','test_index'])['layer_norm_share']-allf[allf.layer_id==4].set_index(['seed','test_index'])['layer_norm_share']
 globalrad['layer2_minus_layer4_share']=[contrast[s,i]for s,i in zip(globalrad.seed,globalrad.test_index)]
 envrows=[]
 for scope,drop in [('all_sampled',set()),('exclude24_train_overlap',exclude)]:
  e=env[~env.index.isin(drop)]
  for target in ['delta_mean','ratio_mean','layer2_minus_layer4_share','improvement']:
   pivot=globalrad.pivot(index='test_index',columns='seed',values=target).reindex(e.index).reindex(columns=SEEDS)
   for feature in ['cn_mean','cn_std','cn_entropy','bond_cv','local_bond_cv_mean','nearest_mean','true_short_atom_fraction']:
    cols=['atom_count','density_g_cm3','mean_atomic_number','element_count','hydrogen_fraction'];control=e[cols].copy();control.insert(1,'physical_edge_count',globalrad[globalrad.seed==123].set_index('test_index').reindex(e.index).physical_edge_count)
    ok=np.isfinite(e[feature])&np.isfinite(pivot).all(axis=1)&np.isfinite(control).all(axis=1);ids=e.index[ok]
    x=np.repeat(e.loc[ids,feature].to_numpy()[:,None],3,axis=1);y=pivot.loc[ids].to_numpy();z=control.loc[ids].to_numpy()
    envrows.extend(association(x,y,z,ids,dict(scope=scope,category='environment',feature=feature,target=target,weighted=False,population='Prespecified stratified sample only'),corr))
 csvout('JARVIS_FE_ENVIRONMENT_ASSOCIATION.csv',envrows);csvout('JARVIS_FE_ERROR_ASSOCIATION.csv',associations)
 weighted=[]
 for feature in ['cn_mean','cn_std','bond_cv','local_bond_cv_mean','nearest_mean','density_g_cm3','true_short_atom_fraction']:
  e=env[np.isfinite(env[feature])];weighted.append(dict(feature=feature,sampled_crystals=len(e),unweighted_sample_mean=float(e[feature].mean()),
    design_weighted_population_mean=float(np.average(e[feature],weights=e.inclusion_weight)),interpretation='Stratum N_h/n_h design weight; requires successful sampled observations representative within each frozen stratum'))
 csvout('ENVIRONMENT_DESIGN_WEIGHTED_DESCRIPTIVES.csv',weighted)
 dump('BOOTSTRAP_DESIGN.json',dict(replicates=BOOT,seed=BOOT_SEED,unit='Unique material; same draw retains all3 seeds, layers, paired models',designs=DESIGNS,
   correlation_helper_AST_from_MP=hashes,exploratory_pointwise_intervals_no_multiplicity_correction=True,no_training_seed_population_significance_claim=True))
 dump('STATISTICS_COMPLETE.json',dict(radial='JARVIS_FE_RADIAL_ANALYSIS_PASS',layer='JARVIS_FE_LAYER_ANALYSIS_PASS',environment=read(OUT/'ENVIRONMENT_EXTRACTION_ACCEPTANCE.json')['status'],
   raw_sources_not_modified=True,all_materials=5572,seeds=list(SEEDS),layer_units=83580,known_overlap_sensitivity_count=24,environment_sample=len(env),
   error_association_rows=len(associations),environment_association_rows=len(envrows),head_distance_features_generated=False,all_raw_head_records_retained=True))
 print('STATISTICS_COMPLETE',len(associations),len(envrows),flush=True)
def main():
 global OUT
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--features',action='store_true');ap.add_argument('--statistics',action='store_true');a=ap.parse_args();OUT=Path(a.out);sys.path.insert(0,str(OUT))
 if a.features:features()
 if a.statistics:stats_main()
 require('torch'not in sys.modules,'Unexpected model import')
if __name__=='__main__':main()
