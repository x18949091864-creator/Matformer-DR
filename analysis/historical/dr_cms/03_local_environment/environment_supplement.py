"""Prespecified same-material distance checks, joint exploratory controls, and cases."""
import environment_analysis as a
from environment_analysis import HERE,S1,S2,ac,e,rs,SEEDS
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
import json
import validate_environment as independent


def main():
    frame,pairs,layer,whole=a.joined()
    frozen=pd.read_csv(S1/'CRYSTAL_RADIAL_FEATURES.csv',usecols=['seed','test_index','layer_id','bin_id','delta_mean','ratio_mean'])
    frozen=frozen[frozen.layer_id.eq(-1)]
    records=[];rng=np.random.default_rng(e.BOOT_SEED)
    for response in ('delta_mean','ratio_mean'):
        matrix=frozen.pivot(index='test_index',columns=['seed','bin_id'],values=response)
        for other in (3,4):
            common=matrix[[(s,b) for s in SEEDS for b in (0,other)]].dropna()
            difference=np.column_stack([common[s,0]-common[s,other] for s in SEEDS])
            for result in a.means(difference,rng):
                records.append(dict(response=response,short_bin=0,comparison_bin=other,**result))
    a.csv('SHORT_DISTANCE_WITHIN_CRYSTAL_COMPARISON.csv',records)
    source=pd.read_parquet(HERE/'SHORT_DISTANCE_EDGE_CLASSIFICATION.parquet')
    _,originals,_,_=e.parse_inputs();matched=0
    for i,block in source.groupby('test_index'):
        structure=e.structure(originals[i]);centers,destinations,images,distances=structure.get_neighbor_list(1.5,exclude_self=True)
        physical=(distances>1e-8)&(distances<1.5)
        expected={(int(s),int(t),*map(int,image)) for s,t,image in zip(centers[physical],destinations[physical],images[physical])}
        observed={(int(r.src_atom),int(r.dst_atom),int(r.shift_a),int(r.shift_b),int(r.shift_c)) for r in block.itertuples()}
        assert observed==expected and len(observed)==len(block),'Raw periodic short-contact identity differs'
        matched+=len(observed)
    targets={};improvement=pairs.improvement.unstack('seed').reindex(columns=SEEDS).to_numpy()
    controls=a.CONTROLS+['cn_mean','local_bond_cv_mean']
    result=[];checked=0
    for response in ('delta_mean','ratio_mean'):
        bylayer=layer.pivot(index='test_index',columns=['seed','layer_id'],values=response)
        for l in (0,4):
            x=np.column_stack([bylayer[s,2]-bylayer[s,l] for s in SEEDS])
            mask=np.isfinite(x).all(axis=1)&np.isfinite(frame[controls]).all(axis=1)
            u=x[mask];v=improvement[mask];z=frame.loc[mask,controls].to_numpy(dtype=float);n=len(u)
            draw=np.random.default_rng(e.BOOT_SEED).integers(0,n,(999,n),dtype=np.int32)
            for rank in (True,False):
                point=a.correlations(u[None],v[None],z[None],rank)[0]
                boot=np.concatenate([a.correlations(u[d],v[d],z[d],rank) for d in np.array_split(draw,125)])
                for mode,adjustment in enumerate(('unadjusted','counts_density_composition_and_CN_bond_variability')):
                    actual=[independent.coefficient(u[:,j],v[:,j],z,rank,mode==1) for j in range(3)]
                    independent.equal(point[mode],actual,'Independent joint environment/layer/error coefficient')
                    for j,seed in enumerate((*SEEDS,'three_seed_mean')):
                        estimate=point[mode,j] if j<3 else point[mode].mean()
                        draws=boot[:,mode,j] if j<3 else boot[:,mode].mean(axis=1);low,high=rs.interval(draws)
                        result.append(dict(target=f'L2-L{l}',response=response,method='spearman' if rank else 'pearson',
                            adjustment=adjustment,seed=seed,crystals=n,value=float(estimate),ci95_low=low,ci95_high=high,
                            controls='|'.join(controls)))
                        checked+=1
    a.csv('ENVIRONMENT_LAYER_PERFORMANCE_ASSOCIATION.csv',result)
    selection=ac.read_json(HERE/'CASE_SELECTION.json')['cases']
    cases=pd.read_csv(HERE/'REPRESENTATIVE_CASES.csv')
    neighbors=pd.read_csv(HERE/'CASE_COORDINATION_NEIGHBORS.csv')
    assert len(selection)==6 and len({r['test_index'] for r in selection})==6 and len(cases)==18
    for record in selection:
        i=record['test_index'];site=record['central_atom'];structure=e.structure(originals[i])
        case=cases[cases.test_index.eq(i)];assert set(case.seed)==set(SEEDS)
        actual=neighbors[neighbors.test_index.eq(i)]
        for row in actual.itertuples():
            displacement=(structure[row.neighbor_atom].frac_coords+np.array([row.shift_a,row.shift_b,row.shift_c])-structure[site].frac_coords)@structure.lattice.matrix
            independent.equal(np.linalg.norm(displacement),row.distance_angstrom,'True-coordinate case image')
        assert case.central_cn.eq(len(actual)).all()
        for row in case.itertuples():
            reference=pairs.loc[row.seed,i]
            independent.equal([row.matformer_ae,row.dr_ae,row.improvement],[reference.ae_matformer,reference.ae_dr,reference.improvement],'Representative case errors')
    e.write('ENVIRONMENT_SUPPLEMENT_VALIDATION.json',dict(status='PASS',raw_short_contact_sets_equal_model_short_contacts=True,
        matched_short_periodic_keys=matched,within_crystal_short_comparisons=len(records),joint_layer_environment_error_points_checked=checked,
        joint_controls=controls,joint_complete_crystals=4235,unique_cases=6,case_seed_rows=18,real_case_neighbor_images_verified=True))
    print('ENVIRONMENT_SUPPLEMENT_VALIDATION_PASS',flush=True)


if __name__=='__main__':main()
