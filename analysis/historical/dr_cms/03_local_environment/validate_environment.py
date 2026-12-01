"""Independent structure, atom/edge join, subgroup and cluster-statistics checks."""
import environment_core as e
from environment_core import HERE,S1,S2,ac
import json
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

SEEDS=(123,42,2025)
CONTROLS=['atom_count','density_g_cm3','mean_atomic_number','element_count','physical_edge_count','hydrogen_fraction']


def equal(a,b,name):np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=1e-8,atol=1e-9,equal_nan=True,err_msg=name)


def structures():
    meta,originals,p,err=e.parse_inputs()
    c=pd.read_csv(HERE/'CRYSTAL_ENVIRONMENT_FEATURES.csv').set_index('test_index')
    atom=pd.read_parquet(HERE/'ATOM_ENVIRONMENT_FEATURES.parquet')
    bonds=pd.read_parquet(HERE/'COORDINATION_NEIGHBORS.parquet')
    assert len(c)==4239 and len(atom)==126366 and atom.status.ne('FAILED').all()
    assert not atom.duplicated(['test_index','atom_index']).any()
    assert not bonds.duplicated(['test_index','center_atom','neighbor_atom','shift_a','shift_b','shift_c']).any()
    bybond={i:b for i,b in bonds.groupby('test_index',sort=False)}
    maximum_error=0.
    for i,a in atom.groupby('test_index',sort=True):
        a=a.sort_values('atom_index');o=originals[i]['atoms'];m=meta[i];n=len(o['elements'])
        assert np.array_equal(a.atom_index,np.arange(n)) and a.element.tolist()==o['elements']
        assert a.material_id.eq(m['material_id']).all() and a.structure_sha256.eq(m['structure_sha256']).all()
        b=bybond.get(i,pd.DataFrame(columns=bonds.columns));selected=b.loc[b['selected'].astype(bool)]
        counts=np.bincount(selected.center_atom.to_numpy(dtype=int),minlength=n)
        expected=np.bincount(b.center_atom.to_numpy(dtype=int),weights=b.probability_weight,minlength=n)
        equal(a.cn_integer,counts,'Integer CN from selected neighbor identities')
        equal(a.cn_expected,expected,'Continuous CN from integrated neighbor weights')
        for row in a.itertuples():
            probs={int(k):v for k,v in json.loads(row.cn_probabilities).items()}
            assert max(probs,key=probs.get)==row.cn_integer
            equal([sum(probs.values()),sum(k*v for k,v in probs.items())],[1,row.cn_expected],'CN probability normalization')
        lattice=np.asarray(o['lattice_mat']);coords=np.asarray(o['coords'])
        frac=coords@np.linalg.inv(lattice) if o.get('cartesian',False) else coords
        src=b.center_atom.to_numpy(dtype=int);dst=b.neighbor_atom.to_numpy(dtype=int)
        image=b[['shift_a','shift_b','shift_c']].to_numpy(dtype=int)
        distances=np.linalg.norm((frac[dst]+image-frac[src])@lattice,axis=1)
        equal(distances,b.distance_angstrom,'Independent periodic coordination distance')
        maximum_error=max(maximum_error,float(np.max(abs(distances-b.distance_angstrom))) if len(b) else 0)
        equal([np.mean(counts),np.std(counts),np.mean(expected),abs(np.linalg.det(lattice))],
              [c.loc[i,'cn_mean'],c.loc[i,'cn_std'],c.loc[i,'cn_expected_mean'],c.loc[i,'volume_angstrom3']], 'Crystal aggregation')
        lengths=selected.distance_angstrom.to_numpy()
        if len(lengths):equal([lengths.mean(),lengths.std(ddof=0),lengths.std()/lengths.mean()],
                             [c.loc[i,'bond_mean'],c.loc[i,'bond_std'],c.loc[i,'bond_cv']],'Crystal bond lengths')
    sample=[0,12,216,251,893,1553,*np.random.default_rng(337).choice(4239,6,replace=False).tolist()]
    for i in sample:
        s=e.structure(originals[i]);crystal=e.CrystalNN(**e.PARAMS)
        a=atom[atom.test_index.eq(i)].set_index('atom_index')
        for j in sorted(set([0,len(s)//2,len(s)-1])):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');integer=crystal.get_nn_info(s,j)
                weighted=e.CrystalNN(**dict(e.PARAMS,weighted_cn=True)).get_nn_info(s,j)
            equal([len(integer),sum(x['weight'] for x in weighted)],[a.loc[j,'cn_integer'],a.loc[j,'cn_expected']], 'Independent official CN interfaces')
            b=bonds[bonds.test_index.eq(i)&bonds.center_atom.eq(j)&bonds.selected]
            keys={(int(r.neighbor_atom),(int(r.shift_a),int(r.shift_b),int(r.shift_c))) for r in b.itertuples()}
            assert keys=={e.nn_key(x) for x in integer}
        for cutoff in (7,14,28,56,112):
            first,second,images,length=s.get_neighbor_list(cutoff,exclude_self=True)
            nearest=np.full(len(s),np.inf);m=length>1e-8;np.minimum.at(nearest,first[m],length[m])
            if np.isfinite(nearest).all():break
        equal(nearest,a.nearest_distance_angstrom,'Independent nearest periodic contact')
    short=pd.read_parquet(HERE/'SHORT_DISTANCE_EDGE_CLASSIFICATION.parquet')
    assert len(short)==31356 and short.test_index.nunique()==738
    contact={(r.test_index,r.center_atom,r.neighbor_atom,r.shift_a,r.shift_b,r.shift_c):r for r in bonds.itertuples()}
    for row in short.itertuples():
        k=(row.test_index,row.src_atom,row.dst_atom,row.shift_a,row.shift_b,row.shift_c)
        reverse=(row.test_index,row.dst_atom,row.src_atom,-row.shift_a,-row.shift_b,-row.shift_c)
        left=contact.get(k);right=contact.get(reverse)
        assert row.selected_from_source==bool(left and left.selected)
        assert row.selected_from_destination==bool(right and right.selected)
    counts=short.groupby('element_pair').agg(edges=('edge_row','size'),crystals=('test_index','nunique'),selected=('selected_from_destination','sum'))
    chem=pd.read_csv(HERE/'SHORT_DISTANCE_CHEMISTRY.csv').set_index('element_pair')
    for r in counts.itertuples():
        equal([r.edges,r.crystals,r.selected],[chem.loc[r.Index,'directed_model_edges'],chem.loc[r.Index,'crystals'],chem.loc[r.Index,'selected_destination_edges']], 'Short chemistry counts')
    return c,dict(crystals=4239,atomic_sites=126366,neighbor_rows=len(bonds),periodic_max_abs_error=maximum_error,
                  official_interface_sample_test_indices=sample,short_rows=31356,short_crystals=738,
                  selected_recipient_short=int(short.selected_from_destination.sum()))


def original_target_table(frame):
    layer=pd.read_parquet(S2/'PER_CRYSTAL_LAYER_FEATURES.parquet')
    targets={'improvement':pd.read_csv(ac.FROZEN/'MP_FE_PAIRED_PREDICTIONS.csv').pivot(index='test_index',columns='seed',values='improvement')}
    for response in ('delta_mean','ratio_mean'):
        targets[response]=layer.groupby(['test_index','seed'])[response].mean().unstack('seed')
        pivot=layer.pivot(index='test_index',columns=['seed','layer_id'],values=response)
        for a,b in ((2,0),(2,4)):
            targets[f'L{a}-L{b}:{response}']=pd.DataFrame({s:pivot[s,a]-pivot[s,b] for s in SEEDS})
    return {key:value.reindex(index=frame.index,columns=SEEDS).to_numpy() for key,value in targets.items()}


def coefficient(x,y,z,rank,adjusted):
    if rank:x,y,z=stats.rankdata(x),stats.rankdata(y),stats.rankdata(z,axis=0)
    if adjusted:
        design=np.column_stack([np.ones(len(x)),z])
        x=x-design@np.linalg.lstsq(design,x,rcond=None)[0]
        y=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    return float(stats.pearsonr(x,y).statistic) if np.ptp(x)>1e-12 and np.ptp(y)>1e-12 else np.nan


def associations(frame):
    targets=original_target_table(frame);checked=0;intervals=[]
    for name in ('ENVIRONMENT_ERROR_ASSOCIATION','ENVIRONMENT_RESIDUAL_ASSOCIATION','ENVIRONMENT_LAYER_ASSOCIATION'):
        f=pd.read_csv(HERE/(name+'.csv'));f.seed=f.seed.astype(str);f=f[f.analysis.eq('feature_correlation')]
        keys=['feature','target']+(['response'] if 'response' in f and name=='ENVIRONMENT_LAYER_ASSOCIATION' else [])
        for key,part in f.groupby(keys,sort=False):
            feature,target=key[:2];lookup=target+':'+key[2] if len(key)==3 else target
            x=frame[feature].to_numpy(dtype=float);y=targets[lookup]
            m=np.isfinite(x)&np.isfinite(y).all(axis=1)&np.isfinite(frame[CONTROLS]).all(axis=1)
            z=frame.loc[m,CONTROLS].to_numpy(dtype=float);x=x[m];y=y[m];n=len(x)
            h=__import__('hashlib').sha256(np.asarray(frame.index[m],dtype='<i4').tobytes()).hexdigest()
            assert part.crystals.eq(n).all() and part.material_key_sha256.eq(h).all()
            for (method,adjustment),rows in part.groupby(['method','adjustment']):
                rank=method=='spearman';adjusted=adjustment!='unadjusted'
                vals=[coefficient(x,y[:,j],z,rank,adjusted) for j in range(3)]
                for r in rows.itertuples():
                    value=np.mean(vals) if r.seed=='three_seed_mean' else vals[SEEDS.index(int(r.seed))]
                    equal(r.value,value,'Independent scalar generalized-control correlation');checked+=1
                if (feature,lookup,method,adjustment) in (('cn_mean','improvement','spearman','unadjusted'),('bond_cv','delta_mean','pearson','unadjusted')):
                    draws=np.random.default_rng(e.BOOT_SEED).integers(0,n,(999,n),dtype=np.int32)
                    boot=[np.mean([coefficient(x[d],y[d,j],z[d],rank,False) for j in range(3)]) for d in draws]
                    bounds=np.percentile(boot,[2.5,97.5]);r=rows[rows.seed.eq('three_seed_mean')].iloc[0]
                    equal(bounds,[r.ci95_low,r.ci95_high],'Independent material-cluster interval')
                    intervals.append(dict(feature=feature,target=lookup,ci95=bounds.tolist(),draws=999))
    return dict(association_points=checked,independent_intervals=intervals,controls=CONTROLS)


def groups(frame):
    performance=pd.read_csv(HERE/'ENVIRONMENT_ERROR_ASSOCIATION.csv');performance=performance[performance.analysis.eq('paired_group_performance')]
    pairs=pd.read_csv(ac.FROZEN/'MP_FE_PAIRED_PREDICTIONS.csv')
    imp=pairs.pivot(index='test_index',columns='seed',values='improvement').reindex(index=frame.index,columns=SEEDS).to_numpy()
    left=pairs.pivot(index='test_index',columns='seed',values='ae_matformer').reindex(index=frame.index,columns=SEEDS).to_numpy()
    right=pairs.pivot(index='test_index',columns='seed',values='ae_dr').reindex(index=frame.index,columns=SEEDS).to_numpy()
    planned=e.ac.read_json(HERE/'ENVIRONMENT_STATISTICS_COMPLETE.json')['groups']
    rng=np.random.default_rng(e.BOOT_SEED);checked=0
    for kind,label,n in planned:
        if kind=='all':m=np.ones(4239,dtype=bool)
        elif kind=='crystal_mean_CN':m=frame.cn_group.eq(label).to_numpy()
        elif kind=='model_short_contact':m=frame.model_short_present.eq(label=='short_present').to_numpy()
        elif kind=='density':
            bounds=label.strip('[]()').split(',');lo,hi=map(float,bounds);m=frame.density_g_cm3.ge(lo)&frame.density_g_cm3.lt(hi)
        elif kind=='composition':m=frame.elements.map(lambda x:label[4:] in json.loads(x)).to_numpy()
        elif kind=='element_count':m=frame.element_count.ge(3) if label=='3+' else frame.element_count.eq(int(label))
        elif kind=='crystal_system':m=frame.crystal_system.eq(label)
        else:m=frame.coverage.eq(1) if label=='complete' else frame.coverage.lt(1)
        m=np.asarray(m);assert m.sum()==n
        draw=rng.integers(0,n,(999,n),dtype=np.int32) if n else None
        rows=performance[performance.group_kind.eq(kind)&performance.group.eq(label)]
        assert len(rows)==4
        for r in rows.itertuples():
            s=str(r.seed);j=SEEDS.index(int(s)) if s!='three_seed_mean' else None
            x=imp[m,j] if j is not None else imp[m].mean(axis=1)
            if n:
                equal([x.mean(),np.median(x),(x>0).mean()],[r.value,r.median,r.positive_share],'Independent subgroup improvement')
                equal([left[m,j].mean() if j is not None else left[m].mean(),right[m,j].mean() if j is not None else right[m].mean()],
                      [r.matformer_mae,r.dr_mae],'Independent subgroup MAEs')
                if n>=20:equal(np.percentile(x[draw].mean(axis=1),[2.5,97.5]),[r.ci95_low,r.ci95_high],'Subgroup whole-material CI')
            else:assert pd.isna(r.value)
            checked+=1
        # The two pre-specified group response summaries advance the same RNG.
        if n:
            rng.integers(0,n,(999,n),dtype=np.int32);rng.integers(0,n,(999,n),dtype=np.int32)
    return checked


def atom_message_samples():
    chosen=[0,12,216,251,*np.random.default_rng(43).choice(4239,8,replace=False).tolist()]
    g=pq.read_table(ac.RUN/ac.GEOMETRY,columns=['test_index','dst_atom','gate','physical_analysis'],filters=[('test_index','in',chosen)]).to_pandas()
    r=pq.read_table(ac.RUN/ac.RESIDUAL,columns=['test_index','delta_norm','ratio'],filters=[('test_index','in',chosen)]).to_pandas()
    saved=pd.read_parquet(HERE/'ATOM_LAYER_RESPONSE.parquet',filters=[('test_index','in',chosen)]).set_index(['test_index','seed','layer_id','atom_index'])
    atom=pd.read_parquet(HERE/'ATOM_ENVIRONMENT_FEATURES.parquet').set_index(['test_index','atom_index'])
    nested=pd.read_csv(HERE/'CRYSTAL_COORDINATION_RESPONSE.csv').set_index(['test_index','seed','layer_id','cn_group'])
    tested=0
    for i in chosen:
        gi=g[g.test_index.eq(i)];gate=gi.gate.to_numpy();physical=gi.physical_analysis.to_numpy()[gate]
        dst=gi.dst_atom.to_numpy()[gate][physical];ri=r[r.test_index.eq(i)]
        n=len(atom.loc[i]);degree=np.bincount(dst,minlength=n)
        cn=atom.loc[i].sort_index().cn_integer.to_numpy()
        group=np.array([e.CN_EDGES[np.searchsorted(e.CN_EDGES,x,side='right')-1] for x in cn])
        for col in ('delta_norm','ratio'):
            values=ri[col].to_numpy().reshape(3,5,int(gate.sum()))[:,:,physical]
            field='delta_mean' if col=='delta_norm' else 'ratio_mean'
            for s,seed in enumerate(SEEDS):
                for l in range(5):
                    mean=np.bincount(dst,weights=values[s,l],minlength=n)/degree
                    got=saved.loc[i,seed,l].sort_index()
                    equal(mean,got[field],'Independent recipient-atom message mean')
                    for label,b in got.groupby('cn_group'):
                        equal(b[field].mean(),nested.loc[i,seed,l,label][field],'Nested crystal environment mean')
                    tested+=n
    return dict(test_indices=chosen,atomic_statistic_values=tested)


def main():
    frame,raw=structures()
    short=pd.read_csv(HERE/'SHORT_DISTANCE_ENVIRONMENT.csv').set_index('test_index')
    frame=frame.join(short.drop(columns=['material_id','structure_sha256']))
    frame['physical_edge_count']=frame.model_physical_edges
    labels=('0–<2','2–<4','4–<6','6–<8','8–<12','12+')
    frame['cn_group']=[labels[np.searchsorted(e.CN_EDGES,x,side='right')-1] if pd.notna(x) else 'FAILED' for x in frame.cn_mean]
    paired=groups(frame);associated=associations(frame);messages=atom_message_samples()
    for q in HERE.glob('*.csv'):
        f=pd.read_csv(q);assert not np.isinf(f.select_dtypes(include='number').to_numpy()).any(),q.name
    assert 'torch' not in sys.modules
    e.write('ENVIRONMENT_INDEPENDENT_VALIDATION.json',dict(status='ENVIRONMENT_INDEPENDENT_VALIDATION_PASS',
        raw_geometry=raw,subgroup_performance_rows=paired,associations=associated,atom_message_checks=messages,
        raw_cn_method_matches_official=True,all_periodic_distances_recomputed=True,material_seed_clusters_preserved=True,
        no_models_imported=True))
    print('ENVIRONMENT_INDEPENDENT_VALIDATION_PASS',flush=True)


if __name__=='__main__':main()
