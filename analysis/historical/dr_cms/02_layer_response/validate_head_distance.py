"""Supplementary independent checks of every head-distance summary and raw samples."""
from pathlib import Path
import sys
import validate_layers as v
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

p=Path(__file__).resolve().parent
indices=v.ac.read_json(p/'LAYER_RAW_RECOMPUTATION.json')['checks']['sampled_distance_test_indices']
g=pq.read_table(v.ac.RUN/v.ac.GEOMETRY,columns=['test_index','gate','physical_analysis','r_angstrom'],filters=[('test_index','in',indices)]).to_pandas()
r=pq.read_table(v.ac.RUN/v.ac.RESIDUAL,columns=['test_index',*[f'{k}_l2_head{h}' for k in ('delta','base') for h in range(4)]],filters=[('test_index','in',indices)]).to_pandas()
fields=['seed','test_index','layer_id','head_id','bin_id','edge_count','ratio_count','delta_mean','ratio_mean']
d=pd.read_parquet(p/'PER_CRYSTAL_HEAD_DISTANCE.parquet',columns=fields)
small=d[d.test_index.isin(indices)].set_index(['seed','test_index','layer_id','head_id','bin_id'])
count=0
for i in indices:
    gi=g[g.test_index.eq(i)]
    mask=gi.physical_analysis.to_numpy()[gi.gate.to_numpy()]
    radius=gi.r_angstrom.to_numpy()[gi.gate.to_numpy()]
    ri=r[r.test_index.eq(i)];shape=(3,5,len(mask))
    for s,seed in enumerate(v.SEEDS):
        for l in range(5):
            for h in range(4):
                delta=ri[f'delta_l2_head{h}'].to_numpy().reshape(shape)[s,l].astype(float)
                base=ri[f'base_l2_head{h}'].to_numpy().reshape(shape)[s,l].astype(float)
                floor=.001*np.median(base[base>0]);valid=base>floor
                for b,(lo,hi) in enumerate(zip(v.v1.BOUNDARIES[:-1],v.v1.BOUNDARIES[1:])):
                    chosen=mask&(radius>=lo)&(radius<hi);row=small.loc[seed,i,l,h,b]
                    assert row.edge_count==chosen.sum() and row.ratio_count==(chosen&valid).sum()
                    if chosen.any():
                        v.equal([delta[chosen].mean(),(delta[chosen&valid]/base[chosen&valid]).mean()],
                                [row.delta_mean,row.ratio_mean],'Independent per-head distance')
                    else:assert pd.isna(row.delta_mean) and pd.isna(row.ratio_mean)
                    count+=1
summary=pd.read_csv(p/'LAYER_HEAD_DISTANCE_RESPONSE.csv');summary.seed=summary.seed.astype(str)
total=0
for (l,h,b),block in d.groupby(['layer_id','head_id','bin_id']):
    for response in ('delta_mean','ratio_mean'):
        matrix=block.pivot(index='test_index',columns='seed',values=response)
        for seed in (*v.SEEDS,'three_seed_mean'):
            values=matrix.dropna().mean(axis=1).to_numpy() if seed=='three_seed_mean' else matrix[seed].dropna().to_numpy()
            row=summary[summary.layer_id.eq(l)&summary.head_id.eq(h)&summary.bin_id.eq(b)&summary.response.eq(response)&summary.seed.eq(str(seed))].iloc[0]
            assert len(values)==row.crystals
            if len(values):v.equal([values.mean(),np.median(values)],[row['mean'],row['median']],'Independent head distance summary')
            else:assert pd.isna(row['mean'])
            total+=1
maximum=pd.read_csv(p/'LAYER_MAXIMUM_FREQUENCY.csv');maximum.seed=maximum.seed.astype(str)
features=pd.read_parquet(p/'PER_CRYSTAL_LAYER_FEATURES.parquet',columns=['seed','test_index','layer_id','maximum_layer'])
matrix=features[features.layer_id.eq(0)].pivot(index='test_index',columns='seed',values='maximum_layer')
for row in maximum.itertuples():
    value=matrix.eq(row.layer_id).mean(axis=1).mean() if row.seed=='three_seed_mean' else matrix[int(row.seed)].eq(row.layer_id).mean()
    v.equal(value,row.maximum_layer_share,'Independent maximum layer frequency')
v.ac.write_json(p/'LAYER_HEAD_DISTANCE_VALIDATION.json',dict(status='PASS',real_test_indices=indices,
    sampled_seed_crystal_layer_head_bin_units=count,head_distance_summary_rows_recomputed=total,
    maximum_layer_frequency_rows=len(maximum)))
print('LAYER_HEAD_DISTANCE_VALIDATION_PASS',count,total,flush=True)
