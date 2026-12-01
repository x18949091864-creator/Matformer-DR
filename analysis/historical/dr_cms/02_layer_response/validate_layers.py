"""Independent raw-data reconciliation of layer and head statistics."""
import hashlib
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
OUT=Path(__file__).resolve().parent
S1=OUT.parent/'01_radial_distance/analysis_20261117T150209375289Z'
sys.path.insert(0,str(S1))
import audit_radial_collection as ac
import validate_radial_outputs as v1
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

SEEDS=(123,42,2025)
N=4239


def equal(a,b,note):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=True,err_msg=note)


def load(name):return pd.read_csv(OUT/(name+'.csv'))


def raw_validation(allf,headf,dist):
    checked=0;total=0;bins=np.zeros(10,dtype=np.int64);chosen=set(np.random.default_rng(20260218).choice(N,12,replace=False).tolist()+[0,216,251])
    layer=allf.set_index(['test_index','seed','layer_id'])
    head=headf.set_index(['test_index','seed','layer_id','head_id'])
    distance=dist.set_index(['test_index','seed','layer_id','bin_id'])
    with pq.ParquetFile(ac.RUN/ac.GEOMETRY) as gf,pq.ParquetFile(ac.RUN/ac.RESIDUAL) as rf:
        for (i,g),(j,r) in zip(ac.groups(gf,['test_index','gate','physical_analysis','r_angstrom']),ac.groups(rf),strict=True):
            assert i==j==checked
            gate=ac.array(g,'gate');physical=ac.array(g,'physical_analysis')[gate]
            radius=ac.array(g,'r_angstrom')[gate];n=int(gate.sum());shape=(3,5,n)
            expected_ids=np.flatnonzero(gate)
            assert np.array_equal(ac.array(r,'edge_row').reshape(shape),np.broadcast_to(expected_ids,shape))
            assert np.all(ac.array(r,'seed').reshape(shape)==np.array(SEEDS)[:,None,None])
            assert np.all(ac.array(r,'layer_id').reshape(shape)==np.arange(5)[None,:,None])
            delta,base,ratio=(ac.array(r,k).reshape(shape).astype(float) for k in ('delta_norm','base_norm','ratio'))
            dh=np.stack([ac.array(r,f'delta_l2_head{k}').reshape(shape).astype(float) for k in range(4)],axis=-1)
            bh=np.stack([ac.array(r,f'base_l2_head{k}').reshape(shape).astype(float) for k in range(4)],axis=-1)
            all_delta=delta[:,:,physical].mean(axis=2);all_ratio=ratio[:,:,physical].mean(axis=2)
            for bi,(lo,hi) in enumerate(zip(v1.BOUNDARIES[:-1],v1.BOUNDARIES[1:])):bins[bi]+=int(np.sum(physical&(radius>=lo)&(radius<hi)))
            for s,seed in enumerate(SEEDS):
                for l in range(5):
                    row=layer.loc[i,seed,l]
                    equal([row.delta_mean,row.base_mean,row.ratio_mean],[all_delta[s,l],base[s,l,physical].mean(),all_ratio[s,l]],'Full raw layer mean')
                    equal([row.layer_norm_share,row.layer_ratio_share],[all_delta[s,l]/all_delta[s].sum(),all_ratio[s,l]/all_ratio[s].sum()],'Layer allocation')
                    assert row.maximum_layer==all_delta[s].argmax() and row.maximum_layer_ties==int((all_delta[s]==all_delta[s].max()).sum())
                    energy=dh[s,l]**2/(dh[s,l]**2).sum(axis=-1,keepdims=True)
                    equal(row.head_hhi,np.mean(np.sum(energy[physical]**2,axis=-1)),'Head concentration')
                    equal(row.effective_heads,np.mean(np.exp(-np.sum(energy[physical]*np.log(np.maximum(energy[physical],1e-300)),axis=-1))),'Head entropy')
                    for h in range(4):
                        hr=head.loc[i,seed,l,h]
                        b=bh[s,l,:,h];positive=b[b>0];floor=.001*np.median(positive) if len(positive) else np.inf
                        mask=physical&(b>floor)
                        equal([hr.delta_mean,hr.base_mean,hr.ratio_mean,hr.head_energy_share],
                              [dh[s,l,physical,h].mean(),b[physical].mean(),(dh[s,l,mask,h]/b[mask]).mean(),energy[physical,h].mean()], 'Raw head amplitude/ratio/allocation')
                        assert hr.ratio_count==int(mask.sum())
                    if i in chosen:
                        for bi,(lo,hi) in enumerate(zip(v1.BOUNDARIES[:-1],v1.BOUNDARIES[1:])):
                            m=physical&(radius>=lo)&(radius<hi)
                            dr=distance.loc[i,seed,l,bi];assert dr.edge_count==int(m.sum())
                            if m.any():
                                equal([dr.delta_mean,dr.ratio_mean,dr.delta_median,dr.ratio_median],
                                      [delta[s,l,m].mean(),ratio[s,l,m].mean(),np.median(delta[s,l,m]),np.median(ratio[s,l,m])],'Independent distance feature')
                            else:assert pd.isna(dr.delta_mean) and pd.isna(dr.ratio_mean)
            checked+=1;total+=r.num_rows
            if checked%1000==0:print('Independent raw scan',checked,flush=True)
    assert checked==N and total==24664470
    return dict(full_crystals=checked,residual_rows=total,independent_layer_units=checked*15,independent_head_units=checked*60,
                sampled_distance_test_indices=sorted(chosen),independent_distance_units=len(chosen)*3*5*10,
                directed_physical_edges_by_bin=bins.tolist())


def group_distributions(frame,table,keys):
    checked=0
    for key,part in table.groupby(keys+['response'],sort=True):
        *selected,response=key
        raw=frame.copy()
        for k,v in zip(keys,selected):raw=raw[raw[k]==v]
        pivot=raw.pivot(index='test_index',columns='seed',values=response).reindex(columns=SEEDS)
        for row in part.itertuples():
            x=pivot.dropna().mean(axis=1).to_numpy() if row.seed=='three_seed_mean' else pivot[int(row.seed)].dropna().to_numpy()
            assert len(x)==row.crystals
            if len(x):
                equal([x.mean(),np.median(x),np.quantile(x,.99),stats.trim_mean(x,.1)],[row.mean,row.median,row.p99,row.trimmed_mean10],'Summary distribution')
                if len(x)>1:equal(x.std(ddof=1),row.sd,'Summary ddof')
                assert row.ci95_low<=row.ci95_high
            else:assert pd.isna(row.mean) and pd.isna(row.ci95_low)
            checked+=1
    return checked


def paired_check(frame,table):
    count=0;ci=[]
    for (a,b,r),group in table.groupby(['layer_a','layer_b','response']):
        matrix=frame.pivot(index='test_index',columns=['seed','layer_id'],values=r)
        difference=np.column_stack([matrix[s,a]-matrix[s,b] for s in SEEDS])
        for row in group.itertuples():
            x=difference.mean(axis=1) if row.seed=='three_seed_mean' else difference[:,SEEDS.index(int(row.seed))]
            equal([np.mean(x),np.median(x),np.mean(x>0)],[row.mean,row.median,row.positive_share],'Same-material layer contrast')
            count+=1
    # Recover the actual frozen RNG progression independently for the primary contrasts.
    rng=np.random.default_rng(20251118)
    for r in ('delta_mean','ratio_mean'):
        p=frame.pivot(index='test_index',columns=['seed','layer_id'],values=r)
        for a,b in ((2,4),(2,0),(1,0),(2,1),(3,2),(4,3)):
            draw=rng.integers(0,N,(999,N),dtype=np.int32)
            x=np.column_stack([p[s,a]-p[s,b] for s in SEEDS]).mean(axis=1)
            bounds=np.percentile(x[draw].mean(axis=1),[2.5,97.5])
            row=table[(table.layer_a==a)&(table.layer_b==b)&table.response.eq(r)&table.seed.eq('three_seed_mean')].iloc[0]
            equal(bounds,[row.ci95_low,row.ci95_high],'Independent paired material bootstrap')
            if (a,b) in ((2,4),(2,0)):ci.append(dict(layer_a=int(a),layer_b=int(b),response=r,ci95=bounds.tolist()))
    return dict(contrast_points=count,independent_all_pooled_contrast_intervals=12,primary_intervals=ci)


def association_check(frame,distance,heads,table,design):
    checked=0;intervals=[]
    for d in design.itertuples():
        if d.scope=='layer':
            data=frame if d.bin_id==-1 else distance
            block=data[(data.layer_id==d.layer_id)&(data.bin_id==d.bin_id)].copy()
        elif d.scope=='head_auxiliary':block=heads[(heads.layer_id==d.layer_id)&(heads.head_id==d.head_id)].copy()
        else:
            first=frame[frame.layer_id==d.layer_id].set_index(['seed','test_index'])
            second=frame[frame.layer_id==int(d.other_layer_id)].set_index(['seed','test_index'])
            block=first.copy();block[d.feature]-=second[d.feature];block=block.reset_index()
        p=block.pivot(index='test_index',columns='seed',values=[d.feature,'improvement','atom_count','physical_edge_count']).dropna()
        n=len(p);assert n==d.crystals
        assert hashlib.sha256(np.asarray(p.index,dtype='<i4').tobytes()).hexdigest()==d.material_key_sha256
        part=table[table.scope.eq(d.scope)&table.layer_id.eq(d.layer_id)&table.head_id.eq(d.head_id)&table.bin_id.eq(d.bin_id)&table.feature.eq(d.feature)]
        if d.scope=='layer_contrast':part=part[part.other_layer_id.eq(d.other_layer_id)]
        assert len(part)==16
        if n<20:
            assert part.value.isna().all() and part.ci95_low.isna().all() and d.bootstrap_replicates==0
            continue
        draws=np.random.default_rng(d.rng_seed).integers(0,n,(999,n),dtype=np.int32)
        assert hashlib.sha256(draws.astype('<i4',copy=False).tobytes()).hexdigest()==d.draw_positions_sha256
        x=p[d.feature].reindex(columns=SEEDS).to_numpy();y=p.improvement.reindex(columns=SEEDS).to_numpy()
        z=np.column_stack([p[k][SEEDS[0]] for k in ('atom_count','physical_edge_count')])
        for (method,adjustment),rows in part.groupby(['analysis','adjustment']):
            vals=[v1.stat(x[:,j],y[:,j],z,method,adjustment.startswith('adjusted')) for j in range(3)]
            for row in rows.itertuples():
                target=np.mean(vals) if row.seed=='mean_of_three_seed_estimates' else vals[SEEDS.index(int(row.seed))]
                equal(row.value,target,'Independent scalar Pearson/Spearman/partial coefficient');checked+=1
                assert row.valid_ci_replicates==999 and row.ci95_low<=row.ci95_high
            if (d.scope,d.layer_id,d.bin_id,d.feature,method,adjustment) in (
                ('layer',2,-1,'delta_mean','spearman_rank','unadjusted'),
                ('layer_contrast',2,-1,'delta_mean','pearson','unadjusted')):
                if d.scope=='layer_contrast' and d.other_layer_id!=4:continue
                boot=[np.mean([v1.stat(x[q,j],y[q,j],z[q],method,False) for j in range(3)]) for q in draws]
                bounds=np.percentile(boot,[2.5,97.5]);row=rows[rows.seed=='mean_of_three_seed_estimates'].iloc[0]
                equal(bounds,[row.ci95_low,row.ci95_high],'Independent association cluster interval')
                intervals.append(dict(scope=d.scope,layer=int(d.layer_id),feature=d.feature,ci95=bounds.tolist()))
    return dict(coefficients=checked,independent_cluster_intervals=intervals,draws_cluster_all_three_seeds=True)


def head_consistency(frame,distance):
    entries=[]
    for key,block in pd.concat([frame,distance],ignore_index=True).groupby(['layer_id','head_id','bin_id'],sort=True):
        for r in ('delta_mean','ratio_mean'):
            p=block.pivot(index='test_index',columns='seed',values=r).reindex(columns=SEEDS)
            for a,b in ((123,42),(123,2025),(42,2025)):
                q=p[[a,b]].dropna();n=len(q)
                entries.append(dict(layer_id=int(key[0]),head_id=int(key[1]),bin_id=int(key[2]),response=r,
                    seed_a=a,seed_b=b,crystals=n,spearman_rho=float(stats.spearmanr(q[a],q[b]).statistic) if n>=20 else None))
    import radial_stats
    radial_stats.write_rows(OUT/'LAYER_HEAD_SEED_CONSISTENCY.csv',entries)
    return len(entries)


def main():
    f=pd.read_parquet(OUT/'PER_CRYSTAL_LAYER_FEATURES.parquet')
    d=pd.read_parquet(OUT/'PER_CRYSTAL_LAYER_DISTANCE.parquet')
    h=pd.read_parquet(OUT/'PER_CRYSTAL_HEAD_FEATURES.parquet')
    hd=pd.read_parquet(OUT/'PER_CRYSTAL_HEAD_DISTANCE.parquet',columns=['seed','test_index','layer_id','head_id','bin_id','delta_mean','ratio_mean'])
    assert len(f)==63585 and len(d)==635850 and len(h)==254340 and len(hd)==2543400
    for table,keys in ((f,['seed','test_index','layer_id']),(d,['seed','test_index','layer_id','bin_id']),
                       (h,['seed','test_index','layer_id','head_id']),(hd,['seed','test_index','layer_id','head_id','bin_id'])):
        assert not table.duplicated(keys).any() and set(table.seed)==set(SEEDS)
        assert set(table.layer_id)==set(range(5))
        assert not np.isinf(table.select_dtypes(include='number').to_numpy()).any()
    assert np.all(f.ratio_count==f.edge_count) and np.all(h.ratio_count==h.edge_count)
    frozen=pd.read_csv(ac.FROZEN/'MP_FE_PAIRED_PREDICTIONS.csv').set_index(['seed','test_index'])
    join=f.join(frozen[['material_id','structure_sha256','improvement']],on=['seed','test_index'],rsuffix='_frozen',validate='many_to_one')
    assert (join.material_id==join.material_id_frozen).all() and (join.structure_sha256==join.structure_sha256_frozen).all()
    equal(join.improvement,join.improvement_frozen,'Performance pairing')
    cache=OUT/'LAYER_RAW_RECOMPUTATION.json'
    inputs={n:ac.sha(OUT/n) for n in ('PER_CRYSTAL_LAYER_FEATURES.parquet','PER_CRYSTAL_HEAD_FEATURES.parquet','PER_CRYSTAL_LAYER_DISTANCE.parquet')}
    if cache.exists():
        saved=ac.read_json(cache);assert saved['derived_sha256']==inputs
        raw=saved['checks']
    else:
        raw=raw_validation(f,h,d)
        ac.write_json(cache,dict(status='PASS',derived_sha256=inputs,checks=raw))
    summary=load('LAYER_RESPONSE_SUMMARY');distance=load('LAYER_DISTANCE_RESPONSE');head=load('LAYER_HEAD_SUMMARY')
    for table in (summary,distance,head):table['seed']=table.seed.astype(str)
    curves=group_distributions(f,summary,['layer_id'])+group_distributions(d,distance,['layer_id','bin_id'])+group_distributions(h,head,['layer_id','head_id'])
    # Reconcile each range and seed with the independently accepted first-stage aggregation.
    stage1=pd.read_csv(S1/'RADIAL_LAYER_RESPONSE.csv')
    for r in ('delta','ratio','base'):
        a=distance[distance.response.eq(r+'_mean')].copy();b=stage1[stage1.response.eq(r)&stage1.bin_id.ge(0)].copy()
        keys=['seed','layer_id','bin_id'];a.seed=a.seed.astype(str);b.seed=b.seed.astype(str)
        a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index()
        assert a.index.equals(b.index)
        equal(a['mean'],b.crystal_mean,'Layer-distance agreement to Stage 1')
        equal(a.crystals,b.crystal_count,'Layer-distance coverage to Stage 1')
    stage1_crystal=pd.read_csv(S1/'CRYSTAL_RADIAL_FEATURES.csv',usecols=['seed','test_index','layer_id','bin_id','delta_mean','ratio_mean','base_mean'])
    averaged=d.groupby(['seed','test_index','bin_id'])[['delta_mean','ratio_mean','base_mean']].mean().sort_index()
    prior=stage1_crystal[stage1_crystal.layer_id==-1].set_index(['seed','test_index','bin_id']).sort_index()
    assert averaged.index.equals(prior.index)
    for key in ('delta_mean','ratio_mean','base_mean'):equal(averaged[key],prior[key],'Reconstructed original five-layer edge mean')
    pair=load('LAYER_PAIRED_COMPARISONS');pair.seed=pair.seed.astype(str)
    paired=paired_check(f,pair)
    assoc=load('LAYER_ERROR_ASSOCIATION');assoc.seed=assoc.seed.astype(str)
    design=load('LAYER_BOOTSTRAP_DESIGN')
    association=association_check(f,d,h,assoc,design)
    head_records=head_consistency(h,hd)
    ranks=[]
    for response in ('delta_mean','ratio_mean'):
        matrix=summary[summary.response==response].pivot(index='layer_id',columns='seed',values='mean')
        for a,b in ((123,42),(123,2025),(42,2025)):
            ranks.append(dict(response=response,seed_a=a,seed_b=b,layers=5,
                              five_layer_mean_spearman=float(stats.spearmanr(matrix[str(a)],matrix[str(b)]).statistic)))
    import radial_stats
    radial_stats.write_rows(OUT/'LAYER_RANK_PATTERN_CONSISTENCY.csv',ranks)
    report=dict(status='LAYER_INDEPENDENT_VALIDATION_PASS',raw=raw,summary_rows_recomputed=curves,
        layer_distance_reconciles_stage1=True,stage1_average_reconstructed=True,
        paired=paired,association=association,head_seed_consistency_records=head_records,
        raw_head_ratios_missing=0,raw_layer_ratios_missing=0,seed3407_used=False,
        torch_imported='torch' in sys.modules)
    assert not report['torch_imported']
    ac.write_json(OUT/'LAYER_INDEPENDENT_VALIDATION.json',report)
    print('LAYER_INDEPENDENT_VALIDATION_PASS',flush=True)


if __name__=='__main__':main()
