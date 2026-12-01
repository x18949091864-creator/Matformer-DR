"""Independent CPU reconciliation of radial features, statistics and figure inputs."""
import hashlib
import os
from pathlib import Path
import subprocess

os.environ.update(CUDA_VISIBLE_DEVICES='-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')

import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq
from scipy import stats
import audit_radial_collection as ac

OUT=Path(__file__).resolve().parent
BOUNDARIES=(0,1.5,2,2.5,3,3.5,4,5,6,8,float('inf'))
SEEDS=(123,42,2025)
POOL='mean_of_three_seed_estimates'


def equal(x,y,note):
    np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10,equal_nan=True,err_msg=note)


def by_interval(r,lo,hi):
    return (r>=lo) & (r<hi)


def compare_real_edges(f,rank,summary):
    cols=['test_index','r_angstrom','physical_analysis','origin','zero_shift_self']
    g=pq.read_table(ac.RUN/ac.GEOMETRY,columns=cols).to_pandas()
    physical=(g.origin.to_numpy()==1)&(g.r_angstrom.to_numpy()>0)&(~g.zero_shift_self.to_numpy())
    assert np.array_equal(physical,g.physical_analysis)
    r=g.r_angstrom.to_numpy(); idx=g.test_index.to_numpy()
    counts=np.column_stack([np.bincount(idx[physical&by_interval(r,lo,hi)],minlength=ac.COUNT) for lo,hi in zip(BOUNDARIES[:-1],BOUNDARIES[1:])])
    assert counts.sum()==int(physical.sum())
    assert np.array_equal([next(j for j,(lo,hi) in enumerate(zip(BOUNDARIES[:-1],BOUNDARIES[1:])) if lo<=v<hi) for v in BOUNDARIES[:-1]],np.arange(10))
    bins=f.bin_id.to_numpy(); ids=f.test_index.to_numpy()
    observed=f.edge_count.to_numpy(); ratio=f.ratio_edge_count.to_numpy()
    assert np.array_equal(counts[ids,bins],observed) and np.array_equal(observed,ratio)
    assert np.array_equal(f.physical_edge_count.to_numpy(),counts.sum(axis=1)[ids])
    for j,k in enumerate(counts.T):
        block=summary[summary.bin_id==j]
        assert np.all(block.physical_edges_per_seed==k.sum()) and np.all(block.crystal_count==(k>0).sum())
        assert np.all(block.candidate_edge_seed_observations==np.where(block.seed=='three_seed_mean',3,1)*k.sum())
        assert np.all(block.valid_ratio_edge_seed_observations==block.candidate_edge_seed_observations)
    random=np.random.default_rng(6617).choice(ac.COUNT,size=12,replace=False).tolist()
    sample=sorted(set(random+rank.test_index.iloc[:5].tolist()))
    geometry=g[physical & g.test_index.isin(sample)].copy()
    geometry['edge_row']=pq.read_table(ac.RUN/ac.GEOMETRY,columns=['edge_row']).column(0).to_numpy()[geometry.index]
    raw=pq.read_table(ac.RUN/ac.RESIDUAL,columns=['test_index','seed','layer_id','edge_row','base_norm','delta_norm','ratio_valid'],
                      filters=[('test_index','in',sample)]).to_pandas()
    paired=pd.read_csv(ac.FROZEN/'MP_FE_PAIRED_PREDICTIONS.csv').set_index(['seed','test_index'])
    assert set(paired.index.get_level_values('seed'))==set(SEEDS) and len(paired)==ac.COUNT*3 and paired.index.is_unique
    recalculated=(paired.y_true-paired.y_matformer).abs()-(paired.y_true-paired.y_dr).abs()
    equal(recalculated,paired.improvement,'Frozen improvement formula')
    features=f.set_index(['seed','test_index','layer_id','bin_id'])
    common=f[f.layer_id==-1].sort_values(['seed','test_index','bin_id']).drop_duplicates(['seed','test_index']).set_index(['seed','test_index']).sort_index()
    assert common.index.equals(paired.sort_index().index) and (common.material_id==paired.sort_index().material_id).all()
    equal(common.improvement,paired.sort_index().improvement,'Frozen improvement joined to geometry')
    for i in sample:
        geo=geometry[geometry.test_index==i].set_index('edge_row').sort_index()
        rr=raw[raw.test_index==i]
        assert geo.index.is_unique
        for s in SEEDS:
            sr=rr[rr.seed==s].set_index(['layer_id','edge_row']).sort_index()
            norm=sr.delta_norm.unstack(0).loc[geo.index].to_numpy(dtype=float)
            base=sr.base_norm.unstack(0).loc[geo.index].to_numpy(dtype=float)
            valid=sr.ratio_valid.unstack(0).loc[geo.index].to_numpy(dtype=bool)
            ratio=np.divide(norm,base,out=np.full(norm.shape,np.nan),where=valid)
            for j,(lo,hi) in enumerate(zip(BOUNDARIES[:-1],BOUNDARIES[1:])):
                m=by_interval(geo.r_angstrom.to_numpy(),lo,hi)
                for l in range(-1,5):
                    row=features.loc[s,i,l,j]
                    assert row.edge_count==int(m.sum())
                    if not m.any():
                        assert pd.isna(row.delta_mean) and pd.isna(row.ratio_mean)
                        continue
                    ds=norm.mean(axis=1) if l==-1 else norm[:,l]
                    bs=base.mean(axis=1) if l==-1 else base[:,l]
                    ps=ratio.mean(axis=1) if l==-1 else ratio[:,l]
                    equal([ds[m].mean(),bs[m].mean(),ps[m].mean(),np.median(ds[m]),np.median(ps[m])],
                          [row.delta_mean,row.base_mean,row.ratio_mean,row.delta_median,row.ratio_median],f'Real-edge sample {i}/{s}/{l}/{j}')
            top=rank[rank.test_index==i].iloc[0]
            equal(norm.mean(),top[f'delta_mean_seed{s}'],'All-distance ranking from raw edges')
    return dict(physical_geometry_rows=int(physical.sum()),edges_by_bin=counts.sum(axis=0).tolist(),
                crystals_by_bin=(counts>0).sum(axis=0).tolist(),random_test_indices=random,
                independently_recomputed_test_indices=sample,seed_layer_bin_units=len(sample)*3*6*10,
                frozen_pairs=len(paired),boundary_assignment='Left closed, right open, tested at all finite endpoints')


def stat(x,y,z,method,adjusted):
    if method=='spearman_rank':
        if not adjusted:return float(stats.spearmanr(x,y).statistic)
        x,y,z=(stats.rankdata(m,axis=0) for m in (x,y,z))
    if adjusted:
        design=np.column_stack((np.ones(len(x)),z))
        x=x-design@np.linalg.lstsq(design,x,rcond=None)[0]
        y=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    return float(stats.pearsonr(x,y).statistic)


def verify_numeric_statistics(f,summary,layer,consistency,association,design):
    columns=['edge_count','ratio_edge_count','delta_edge_sum','ratio_edge_sum','base_edge_sum']
    f=f.copy(); f['base_edge_sum']=f.base_mean.fillna(0)*f.edge_count
    every=f.groupby(['seed','test_index','layer_id'],as_index=False).agg({k:'sum' for k in columns}|{
        'improvement':'first','physical_edge_count':'first','atom_count':'first'})
    every['bin_id']=-1
    for response in ('delta','ratio','base'):
        count='ratio_edge_count' if response=='ratio' else 'edge_count'
        every[response+'_mean']=every[response+'_edge_sum']/every[count]
    panel=pd.concat([f,every],ignore_index=True)
    look={(l,b):a for (l,b),a in panel.groupby(['layer_id','bin_id'])}
    checked_curves=0
    for (l,b,response),tbl in pd.concat([summary,layer]).groupby(['layer_id','bin_id','response']):
        block=look[l,b]
        vect=block.pivot(index='test_index',columns='seed',values=response+'_mean')
        for row in tbl.itertuples():
            if row.seed=='three_seed_mean':values=vect.dropna().mean(axis=1).to_numpy()
            else: values=vect[int(row.seed)].dropna().to_numpy()
            assert len(values)==row.crystal_count
            if len(values):
                equal([np.mean(values),np.median(values)],[row.crystal_mean,row.crystal_median],'Crystal mean/median')
                equal(np.percentile(values,[10,25,75,90]),[row.crystal_p10,row.crystal_p25,row.crystal_p75,row.crystal_p90],'Crystal quantiles')
                if len(values)>1:equal(np.std(values,ddof=1),row.crystal_sd,'Crystal standard deviation')
                assert np.isfinite(row.ci95_low) and np.isfinite(row.ci95_high) and row.ci95_low<=row.ci95_high
            else:assert np.isnan(row.crystal_mean) and np.isnan(row.ci95_low)
            checked_curves+=1
    for (l,b,response),tbl in consistency.groupby(['layer_id','bin_id','response']):
        vect=look[l,b].pivot(index='test_index',columns='seed',values=response+'_mean')
        for row in tbl.itertuples():
            v=vect[[row.seed_a,row.seed_b]].dropna()
            assert len(v)==row.paired_materials
            if row.status=='estimated':
                equal(stats.spearmanr(*v.to_numpy().T).statistic,row.spearman_rho,'Seed agreement')
    verified=0; bootstrap_intervals=[]
    for row in design.itertuples():
        b=row.bin_id; response=row.response
        slab=look[-1,b]
        keys=slab.pivot(index='test_index',columns='seed',values=[response+'_mean','improvement','physical_edge_count','atom_count']).dropna()
        n=len(keys)
        assert n==row.eligible_materials and row.seed_order=='123|42|2025'
        assert hashlib.sha256(np.asarray(keys.index,dtype='<i4').tobytes()).hexdigest()==row.material_keys_sha256
        section=association[(association.bin_id==b)&(association.response==response)]
        x=keys[response+'_mean'].loc[:,list(SEEDS)].to_numpy()
        y=keys['improvement'].loc[:,list(SEEDS)].to_numpy()
        z=np.column_stack((keys['atom_count'][SEEDS[0]],keys['physical_edge_count'][SEEDS[0]]))
        if n<20:
            assert row.bootstrap_draws==0 and section[section.group.isna()].value.isna().all()
            assert section.ci95_low.isna().all()
            continue
        selections=np.random.default_rng(row.bootstrap_rng_seed).integers(0,n,(999,n),dtype=np.int32)
        assert row.bootstrap_draws==999 and selections.shape==(999,n)
        assert hashlib.sha256(selections.astype('<i4',copy=False).tobytes()).hexdigest()==row.draw_positions_sha256
        for (method,mode), part in section[section.group.isna()].groupby(['analysis','adjustment']):
            adjusted=mode.startswith('adjusted')
            vals=[stat(x[:,j],y[:,j],z,method,adjusted) for j in range(3)]
            for i,s in enumerate((*SEEDS,POOL)):
                got=part.loc[part.seed==str(s),'value'].item()
                equal(vals[i] if i<3 else np.mean(vals),got,f'Independent association {b}/{response}/{method}/{mode}/{s}')
                verified+=1
            if (b,response,method,mode) in ((-1,'delta','spearman_rank','unadjusted'),(4,'ratio','pearson','unadjusted')):
                # Sample a material once and advance all three seed records using the same index vector.
                boot=[np.mean([stat(x[d,j],y[d,j],z[d],method,False) for j in range(3)]) for d in selections]
                bounds=np.quantile(boot,[.025,.975]); measured=part[part.seed==POOL].iloc[0]
                equal(bounds,[measured.ci95_low,measured.ci95_high],'Independent joint cluster confidence interval')
                bootstrap_intervals.append(dict(bin_id=b,response=response,method=method,materials=n,replicates=999,ci95=bounds.tolist()))
    return dict(crystal_curve_rows_recomputed=checked_curves,association_points_recomputed=verified,
                independent_full_cluster_intervals=bootstrap_intervals,material_only_draws_verified_for_all_strata=True)


def verify_figures():
    mapping={
        'FIG_RADIAL_RESPONSE':['RADIAL_DISTANCE_BINS.csv'],
        'FIG_RADIAL_RELATIVE_RESPONSE':['RADIAL_DISTANCE_BINS.csv'],
        'FIG_RADIAL_SEED_CONSISTENCY':['RADIAL_SEED_CONSISTENCY.csv','RADIAL_ASSOCIATION_BOOTSTRAP_DESIGN.csv'],
        'FIG_RADIAL_ERROR_ASSOCIATION':['RADIAL_ERROR_ASSOCIATION.csv','RADIAL_ASSOCIATION_BOOTSTRAP_DESIGN.csv'],
        'FIG_RADIAL_DISTANCE_COVERAGE':['RADIAL_DISTANCE_BINS.csv'],
    }
    figs={}
    for name,links in mapping.items():
        png=OUT/(name+'.png'); pdf=OUT/(name+'.pdf')
        with Image.open(png) as image:
            image.verify()
        with Image.open(png) as image:
            size=image.size
            assert min(size)>1000 and min(image.info.get('dpi',(0,0)))>299
        info=subprocess.run(['pdfinfo',str(pdf)],check=True,text=True,capture_output=True).stdout
        assert next(l.split()[-1] for l in info.splitlines() if l.startswith('Pages:'))=='1'
        figs[name]=dict(source_tables={file:ac.sha(OUT/file) for file in links},
                        png=dict(path=png.name,sha256=ac.sha(png),size_px=list(size)),pdf=dict(path=pdf.name,sha256=ac.sha(pdf),pages=1))
    return figs


def main():
    names=('CRYSTAL_RADIAL_FEATURES','RADIAL_DISTANCE_BINS','RADIAL_LAYER_RESPONSE','RADIAL_SEED_CONSISTENCY',
           'RADIAL_ERROR_ASSOCIATION','RADIAL_ASSOCIATION_BOOTSTRAP_DESIGN','RADIAL_MATERIAL_RANKINGS')
    frames=[pd.read_csv(OUT/(k+'.csv')) for k in names]
    for name,f in zip(names,frames):
        assert not np.isinf(f.select_dtypes(include='number').to_numpy()).any(),name
    f,summary,layer,consistency,association,design,rank=frames
    assert not f.duplicated(['seed','test_index','layer_id','bin_id']).any() and len(f)==4239*3*6*10
    assert not f[['seed','test_index','layer_id','bin_id','material_id','atom_count','improvement','edge_count','ratio_edge_count']].isna().any().any()
    assert np.array_equal(f.delta_mean.isna(),f.edge_count==0) and np.array_equal(f.ratio_mean.isna(),f.ratio_edge_count==0)
    assert len(association)==616 and set(association.seed)=={'123','42','2025',POOL}
    assert len(summary)==132 and len(layer)==660 and len(consistency)==396
    assert len(rank)==4239 and rank.test_index.is_unique and rank.delta_mean_three_seed_mean.is_monotonic_decreasing
    geometry=compare_real_edges(f,rank,summary)
    statistics=verify_numeric_statistics(f,summary,layer,consistency,association,design)
    figs=verify_figures()
    ac.write_json(OUT/'FIGURE_SOURCE_INDEX.json',figs)
    ac.write_json(OUT/'INDEPENDENT_STATISTICAL_VALIDATION.json',dict(status='PASS',numeric_csv_contains_infinities=False,
                  raw_geometry_reconciliation=geometry,statistics=statistics,figure_count=len(figs),
                  figure_sources='FIGURE_SOURCE_INDEX.json',frozen_paired_seeds=list(SEEDS),seed3407_used=False))
    print('INDEPENDENT_STATISTICAL_VALIDATION_PASS',flush=True)


if __name__=='__main__':
    main()
