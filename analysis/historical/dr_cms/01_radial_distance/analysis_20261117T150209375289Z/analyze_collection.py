"""CPU-only summaries of the sealed radial tables. No model or extraction imports."""
import argparse
from itertools import combinations
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.update(CUDA_VISIBLE_DEVICES='-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
import audit_radial_collection as ac
import radial_stats as rs

OUT = Path(__file__).resolve().parent
AUDIT = 'RADIAL_COLLECTION_FINAL_AUDIT.json'
SEEDS = ac.SEEDS
AGG = 'mean_of_three_seed_estimates'
RAW = 'unadjusted'
ADJUSTED = 'adjusted_for_atom_and_physical_edge_counts'
RESPONSES = ('delta','ratio','base')


def crop_features(out, manifest):
    materials, _, paired, _ = ac.records_and_pairs(manifest)
    with pq.ParquetFile(ac.RUN/ac.GEOMETRY) as gf, pq.ParquetFile(ac.RUN/ac.RESIDUAL) as rf, rs.FeatureWriter(out/'CRYSTAL_RADIAL_FEATURES.csv') as writer:
        geoms=ac.groups(gf,['test_index','atom_count','gate','r_angstrom','physical_analysis'])
        residuals=ac.groups(rf,['test_index','edge_row','delta_norm','base_norm','ratio'])
        for (i,g),(j,r) in zip(geoms,residuals,strict=True):
            ac.need(i==j,f'Crystal key mismatch at {i}')
            gate=ac.array(g,'gate'); mask=ac.array(g,'physical_analysis')
            edges=np.flatnonzero(gate)
            graph=SimpleNamespace(atoms=int(ac.array(g,'atom_count')[0]),edges_total=g.num_rows,physical=int(mask.sum()),
                                  edges={'physical_analysis':mask,'r_angstrom':ac.array(g,'r_angstrom')})
            shape=(len(SEEDS),5,len(edges))
            delta,base,ratio=(ac.array(r,k).reshape(shape) for k in ('delta_norm','base_norm','ratio'))
            for k,seed in enumerate(SEEDS):
                layers=[dict(edge_row=edges,stats=np.column_stack((delta[k,l],base[k,l])),ratio=ratio[k,l]) for l in range(5)]
                rs.add_features(writer,seed,i,materials[i],graph,layers,paired[seed,i])
    print('Reconstructed frozen crystal features using radial_stats.add_features',flush=True)


def features_frame(out):
    frame=pd.read_csv(out/'CRYSTAL_RADIAL_FEATURES.csv')
    ac.need(len(frame)==ac.COUNT*len(SEEDS)*6*rs.BIN_COUNT
            and not frame.duplicated(['seed','test_index','layer_id','bin_id']).any()
            and set(frame.seed)==set(SEEDS) and set(frame.layer_id)==set(range(-1,5))
            and set(frame.bin_id)==set(range(rs.BIN_COUNT)),'Crystal feature product is incomplete')
    additive=['edge_count','ratio_edge_count','delta_edge_sum','ratio_edge_sum','base_edge_sum']
    metadata=['material_id','structure_sha256','repeat_structure','atom_count','physical_edge_count','all_edge_count','y_true','ae_matformer','ae_dr','improvement']
    frame['base_edge_sum']=frame['base_mean'].fillna(0)*frame['edge_count']
    method={k:'sum' for k in additive} | {k:'first' for k in metadata}
    whole=frame.groupby(['seed','test_index','layer_id'],sort=True).agg(method).reset_index()
    whole['bin_id']=-1
    for response,denominator in [('delta','edge_count'),('base','edge_count'),('ratio','ratio_edge_count')]:
        whole[response+'_mean']=whole[response+'_edge_sum']/whole[denominator].where(whole[denominator]>0)
    return frame,whole


def bin_record(i):
    if i==-1:
        return dict(bin_id=-1,lower_angstrom=None,upper_angstrom=None,interval='All distances')
    d=rs.bin_fields(i)
    if np.isinf(d['upper_angstrom']): d['upper_angstrom']=None
    return d


def material_mean_ci(values, rng):
    if not len(values): return (None,None)
    draw=rng.integers(0,len(values),size=(rs.BOOTSTRAPS,len(values)),dtype=np.int32)
    return rs.interval(values[draw].mean(axis=1))


def curve_row(d,block,matrix,response,seed,rng):
    raw=block if seed=='three_seed_mean' else block[block.seed==seed]
    x=matrix.dropna().mean(axis=1) if seed=='three_seed_mean' else matrix[seed].dropna()
    kept=raw[raw.test_index.isin(x.index)]
    denom='ratio_edge_count' if response=='ratio' else 'edge_count'
    n=int(kept[denom].sum()); total=int(raw.edge_count.sum()); valid=int(raw.ratio_edge_count.sum())
    ratiosher=(total-valid)/total if total else None
    m=x.to_numpy()
    low,high=material_mean_ci(m,rng)
    qs=np.quantile(m,[.1,.25,.5,.75,.9]).tolist() if len(m) else [None]*5
    return dict(**d,response=response,seed=seed,crystal_count=len(m),crystal_coverage=len(m)/ac.COUNT,
                physical_edges_per_seed=int(raw[raw.seed==SEEDS[0]].edge_count.sum()) if seed=='three_seed_mean' else total,
                valid_edge_seed_observations=n,candidate_edge_seed_observations=total,valid_ratio_edge_seed_observations=valid,
                missing_ratio_edge_share=ratiosher,crystal_mean=rs.simple(m),crystal_sd=float(np.std(m,ddof=1)) if len(m)>1 else None,
                crystal_p10=qs[0],crystal_p25=qs[1],crystal_median=qs[2],crystal_p75=qs[3],crystal_p90=qs[4],
                ci95_low=low,ci95_high=high,edge_weighted_mean=float(kept[response+'_edge_sum'].sum()/n) if n else None,
                empty_bin=total==0,ci_unit='whole material; three seeds kept together')


def curves(out, frame, whole):
    rng=np.random.default_rng(rs.BOOT_SEED)
    distance=[]; layer_rows=[]; agreement=[]
    for l in range(-1,5):
        cut=pd.concat([whole[whole.layer_id==l],frame[frame.layer_id==l]],ignore_index=True)
        for i,block in cut.groupby('bin_id',sort=True):
            d=dict(**bin_record(i),layer_id=l)
            for response in RESPONSES:
                matrix=block.pivot(index='test_index',columns='seed',values=response+'_mean').reindex(columns=SEEDS)
                for seed in (*SEEDS,'three_seed_mean'):
                    row=curve_row(d,block,matrix,response,seed,rng)
                    (distance if l==-1 else layer_rows).append(row)
                if response=='base': continue
                for s,t in combinations(SEEDS,2):
                    pair=matrix[[s,t]].dropna(); x,y=pair[s].to_numpy(),pair[t].to_numpy()
                    eligible=len(pair)>=rs.MIN_CORR and np.ptp(x)>0 and np.ptp(y)>0
                    agreement.append(dict(**d,response=response,seed_a=s,seed_b=t,paired_materials=len(pair),
                        spearman_rho=float(stats.spearmanr(x,y).statistic) if eligible else None,
                        mean_absolute_response_difference=rs.simple(abs(x-y)),
                        status='estimated' if eligible else 'empty_small_or_constant'))
    rs.write_rows(out/'RADIAL_DISTANCE_BINS.csv',distance)
    rs.write_rows(out/'RADIAL_LAYER_RESPONSE.csv',layer_rows)
    rs.write_rows(out/'RADIAL_SEED_CONSISTENCY.csv',agreement)
    return distance,layer_rows,agreement


def center(x):
    return x-x.mean(axis=1,keepdims=True)


def unit(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>1e-12)


def correlations(x,y,z,rank):
    """Rows are bootstrap draws, axis 1 is the sampled material, axis 2 is seed."""
    if rank:
        x,y,z=(stats.rankdata(a,axis=1) for a in (x,y,z))
    x,y,z=map(center,(x,y,z))
    def coefficient(u,v):
        numer=np.sum(u*v,axis=1)
        denom=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        return np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>1e-12)
    raw=coefficient(x,y)
    # Gram-Schmidt estimates the orthogonal projection, including singular controls.
    a=unit(z[:,:,:1]); b=z[:,:,1:2]
    b=unit(b-a*np.sum(a*b,axis=1,keepdims=True))
    def remove_controls(v):
        return v-a*np.sum(a*v,axis=1,keepdims=True)-b*np.sum(b*v,axis=1,keepdims=True)
    return np.stack((raw,coefficient(remove_controls(x),remove_controls(y))),axis=1)


def corr_bootstrap(x,y,z,draw,rank):
    point=correlations(x[None],y[None],z[None],rank)[0]
    boot=np.concatenate([correlations(x[d],y[d],z[d],rank) for d in np.array_split(draw,(len(draw)+31)//32)])
    return np.c_[point,point.mean(axis=1)],np.concatenate([boot,boot.mean(axis=2,keepdims=True)],axis=2)


def statistic_row(d,method,seed,adjustment,point,samples,n,group='',cuts=''):
    finite=np.isfinite(point)
    good=int(np.isfinite(samples).sum())
    low,high=rs.interval(samples) if finite and good else (None,None)
    return dict(**d,analysis=method,seed=seed,adjustment=adjustment,materials=n,group=group,
                response_cutpoints=cuts,value=float(point) if finite else None,ci95_low=low,ci95_high=high,
                unit='eV/atom' if group else 'correlation',valid_ci_replicates=good,
                status='estimated' if finite else 'empty_small_or_constant')


def association(out,frame,whole):
    entries=[]; design=[]
    sample=pd.concat([whole[whole.layer_id==-1],frame[frame.layer_id==-1]],ignore_index=True)
    for i,block in sample.groupby('bin_id',sort=True):
        pivot=block.pivot(index='test_index',columns='seed',values=['delta_mean','ratio_mean','improvement','atom_count','physical_edge_count'])
        for response in ('delta','ratio'):
            d=dict(**bin_record(i),response=response)
            q=pivot[[response+'_mean','improvement','atom_count','physical_edge_count']].dropna()
            n=len(q)
            x=q[response+'_mean'].reindex(columns=SEEDS).to_numpy()
            y=q['improvement'].reindex(columns=SEEDS).to_numpy()
            z=np.column_stack([q[k][SEEDS[0]] for k in ('atom_count','physical_edge_count')]).astype(float)
            seed=rs.BOOT_SEED+(i+1)*2+(response=='ratio')
            draw=np.random.default_rng(seed).integers(0,n,size=(rs.BOOTSTRAPS,n),dtype=np.int32) if n>=rs.MIN_CORR else None
            design.append(dict(**d,eligible_materials=n,eligible_fraction=n/ac.COUNT,seed_order='123|42|2025',
                bootstrap_rng_seed=seed,bootstrap_draws=0 if draw is None else len(draw),
                material_keys_sha256=hashlib.sha256(np.asarray(q.index,dtype='<i4').tobytes()).hexdigest(),
                draw_positions_sha256=None if draw is None else hashlib.sha256(draw.astype('<i4',copy=False).tobytes()).hexdigest(),
                resampling_unit='test_index drawn once per row; carry all three seeds'))
            for method in ('spearman_rank','pearson'):
                if draw is None: point=np.full((2,4),np.nan); boot=np.empty((0,2,4))
                else: point,boot=corr_bootstrap(x,y,z,draw,method=='spearman_rank')
                for a,mode in enumerate((RAW,ADJUSTED)):
                    for j,s in enumerate((*SEEDS,AGG)):
                        entries.append(statistic_row(d,method,s,mode,point[a,j],boot[:,a,j],n))
            if n:
                cuts=np.quantile(x,[1/3,2/3],axis=0)
                ranks=(x>cuts[0]).astype(np.int8)+(x>cuts[1]).astype(np.int8)
            for group,name in enumerate(('low','mid','high')):
                enough=n>0
                mask=ranks==group if enough else np.empty((0,3),dtype=bool)
                count=mask.sum(axis=0)
                point=np.divide((y*mask).sum(axis=0),count,out=np.full(3,np.nan),where=count>0)
                if draw is not None:
                    sampled=mask[draw]; c=sampled.sum(axis=1)
                    boot=np.divide((y[draw]*sampled).sum(axis=1),c,out=np.full((len(draw),3),np.nan),where=c>0)
                else:boot=np.empty((0,3))
                for j,s in enumerate((*SEEDS,AGG)):
                    group_count=int(count[j]) if j<3 else int(mask.any(axis=1).sum())
                    vals=boot[:,j] if j<3 else boot.mean(axis=1)
                    v=point[j] if j<3 else point.mean()
                    ct='|'.join(f'{cuts[0,k]:.9g},{cuts[1,k]:.9g}' for k in ([j] if j<3 else range(3))) if enough else ''
                    entries.append(statistic_row(d,'mean_improvement_in_response_tertile',s,RAW,v,vals,group_count,name,ct))
            print(f'Association bin {i}, {response}, n={n}',flush=True)
    rs.write_rows(out/'RADIAL_ERROR_ASSOCIATION.csv',entries)
    rs.write_rows(out/'RADIAL_ASSOCIATION_BOOTSTRAP_DESIGN.csv',design)
    return entries,design


def rankings(out,whole):
    all_layers=whole[whole.layer_id==-1]
    wide=all_layers.pivot(index='test_index',columns='seed',values=['delta_mean','ratio_mean','base_mean','improvement'])
    reference=all_layers[all_layers.seed==SEEDS[0]].set_index('test_index')
    results=reference[['material_id','structure_sha256','repeat_structure','atom_count','physical_edge_count']].copy()
    for field in ('delta_mean','base_mean','ratio_mean','improvement'):
        for s in SEEDS:results[f'{field}_seed{s}']=wide[field][s]
        results[field+'_three_seed_mean']=wide[field].mean(axis=1,skipna=False)
    results=results.sort_values('delta_mean_three_seed_mean',ascending=False,kind='stable').reset_index()
    results.insert(0,'rank_by_absolute_response',np.arange(1,1+len(results)))
    results.to_csv(out/'RADIAL_MATERIAL_RANKINGS.csv',index=False,mode='x')


def main():
    p=argparse.ArgumentParser()
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--check',action='store_true'); m.add_argument('--run',action='store_true')
    p.add_argument('--output',type=Path,default=OUT)
    a=p.parse_args()
    out=a.output.resolve()
    ac.need(out.parent==ac.HERE and out.name.startswith('analysis_'),'Use an independent analysis_ directory beside the raw run')
    out.mkdir(exist_ok=True)
    if a.check:
        print(ac.audit(out)['status'])
        return
    proof=ac.read_json(out/AUDIT)
    ac.need(proof['status']==ac.PASS and proof['collection_path']==str(ac.RUN),'Full collection audit is required')
    marker=ac.marker()
    ac.need(proof['source_file_sha256']==marker['files'] and proof['completion_sha256']==ac.sha(ac.RUN/'COLLECTION_COMPLETE.json')
            and proof['stage0_manifest_sha256']==ac.sha(ac.FROZEN/'SOURCE_MANIFEST.json'),'Collection changed after audit')
    manifest=ac.read_json(ac.FROZEN/'SOURCE_MANIFEST.json')
    crop_features(out,manifest)
    frame,whole=features_frame(out)
    rankings(out,whole)
    distance,layer,agreement=curves(out,frame,whole)
    print('Distance, layer and seed summaries finished',flush=True)
    results,design=association(out,frame,whole)
    from plot_radial_results import figures
    figures(out,distance,agreement,results,design)
    import sys
    ac.need('torch' not in sys.modules,'CPU-only analysis unexpectedly imported torch')
    print('CPU_RADIAL_ANALYSIS_COMPLETE',out,flush=True)


if __name__=='__main__':
    main()
