"""CPU analysis of frozen layer and head residual norms; no model imports."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
OUT=Path(__file__).resolve().parent
S1=OUT.parent/'01_radial_distance/analysis_20261117T150209375289Z'
sys.path.insert(0,str(S1))
import audit_radial_collection as ac
import radial_stats as rs
import analyze_collection as prior
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats

SEEDS=(123,42,2025)
N=4239
BOOT=999
BOOT_SEED=20251118
PAIR_LAYERS=((2,4),(2,0),(1,0),(2,1),(3,2),(4,3))
NUMBERS=('delta_mean','delta_median','delta_sd','delta_p10','delta_p25','delta_p75','delta_p90',
         'delta_p99','base_mean','ratio_mean','ratio_median','ratio_sd','ratio_p10','ratio_p25',
         'ratio_p75','ratio_p90','layer_norm_share','layer_ratio_share','head_energy_share',
         'head_over_layer_base','head_hhi','head_max_share','effective_heads')
IDS=('seed','test_index','layer_id','head_id','bin_id','atom_count','physical_edge_count','edge_count',
     'ratio_count','maximum_layer','maximum_layer_ties')
SCHEMA=pa.schema([(k,pa.int32()) for k in IDS]+[(k,pa.float64()) for k in NUMBERS]+[
    ('material_id',pa.string()),('structure_sha256',pa.string()),('improvement',pa.float64())])


def dump(name,value):ac.write_json(OUT/name,value)


def verify_seals():
    for line in (S1/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        ac.need(ac.sha(S1/n)==h,'Stage-1 artifact changed: '+n)
    acceptance=ac.read_json(S1/'MECHANISM_01_FINAL_ACCEPTANCE.json')
    ac.need(acceptance['status']=='MECHANISM_STAGE1_FINAL_PASS','Stage-1 final acceptance missing')
    done=ac.marker()
    evidence,manifest,freeze,checkpoints=ac.sources(done)
    ac.need(acceptance['collection_residual_rows']==24664470 and evidence['residual_rows']==24664470
            and acceptance['seed_crystal_layer_units']==63585 and acceptance['crystals']==N
            and tuple(acceptance['seeds'])==SEEDS and acceptance['layers']==list(range(5)), 'Stage-1 scope changed')
    source=ac.read_json(S1/'RADIAL_COLLECTION_FINAL_AUDIT.json')
    ac.need(source['source_file_sha256']==done['files'] and source['status']==ac.PASS
            and source['source_hashes']['radial_extract.py']==ac.EXTRACT_SHA,'Stage-1 collection audit drift')
    proc=ac.launch_evidence()
    rows,originals,paired,err=ac.records_and_pairs(manifest)
    # The runtime shape is independently established by the sealed CPU acceptance and full head norm audit.
    ac.need(source['scanned']['rows']==24664470 and source['scanned']['invalid_physical']==0,
            'Unexpected coverage or denominator eligibility')
    report=dict(status='LAYER_SOURCE_AUDIT_PASS',stage0_status=freeze['status'],stage1_status=acceptance['status'],
        stage1_acceptance_sha256=ac.sha(S1/'MECHANISM_01_FINAL_ACCEPTANCE.json'),stage1_sums_sha256=ac.sha(S1/'SHA256SUMS'),
        raw_marker_sha256=ac.sha(ac.RUN/'COLLECTION_COMPLETE.json'),raw_files=done['files'],
        stage1_paths=str(S1),collection_path=str(ac.RUN),checkpoints=checkpoints,crystals=N,seeds=list(SEEDS),
        layers=list(range(5)),layer_numbering='zero-based backbone.att_layers order',heads=list(range(4)),
        head_channels=128,seed_crystal_pairs=N*3,seed_crystal_layer_units=N*3*5,residual_rows=24664470,
        tensor='gated source operand of GeometryConv.message index_add',layer_denominator='same edge, same-layer backbone message L2',
        threshold_rule='0.001 times positive median base norm within crystal and layer',
        auxiliary_head_ratio='head L2 / corresponding backbone-head L2, fixed 0.001 positive-median rule within crystal/layer/head',
        auxiliary_head_over_layer_base='head L2 / whole-layer base L2; inherits archived layer ratio_valid',
        physical_selection='pure kNN, positive distance, no zero-image self edge; periodic directed rows retained',
        process_evidence=proc,geometry_and_prediction_binding_verified=True,paired_improvement_error=err,
        no_new_inference=True,phase3_started=False,
        reused_source_hashes={n:ac.sha(S1/n) for n in ('analyze_collection.py','audit_radial_collection.py')},
        reused_frozen_statistics_sha256=ac.sha(ac.HERE/'radial_stats.py'))
    return report,rows,originals,paired


class Writer:
    def __init__(self,name):
        self.name=name;self.pending=[];self.rows=0;self.file=pq.ParquetWriter(OUT/name,SCHEMA,compression='zstd')
    def add(self,records):
        self.pending.extend(records);self.rows+=len(records)
        if len(self.pending)>=32768:self.flush()
    def flush(self):
        if self.pending:
            self.file.write_table(pa.Table.from_pylist(self.pending,schema=SCHEMA),row_group_size=32768)
        self.pending=[]
    def close(self):self.flush();self.file.close()


def describe(a,prefix):
    a=a[np.isfinite(a)]
    if not len(a):return {prefix+k:None for k in ('mean','median','sd','p10','p25','p75','p90','p99')}
    q=np.quantile(a,[.5,.1,.25,.75,.9,.99])
    return dict(zip((prefix+k for k in ('mean','median','sd','p10','p25','p75','p90','p99')),
                    [float(a.mean()),float(q[0]),float(a.std(ddof=1)) if len(a)>1 else None,*map(float,q[1:])]))


def crystal_records(i,g,r,meta,paired):
    gate=ac.array(g,'gate');selected=np.flatnonzero(gate);physical=ac.array(g,'physical_analysis')[gate]
    radii=ac.array(g,'r_angstrom')[gate];bin_ids=rs.bin_ids(radii)
    shape=(3,5,len(selected))
    delta,base,ratio=(ac.array(r,k).reshape(shape).astype(float) for k in ('delta_norm','base_norm','ratio'))
    dh=np.stack([ac.array(r,f'delta_l2_head{h}').reshape(shape) for h in range(4)],axis=-1).astype(float)
    bh=np.stack([ac.array(r,f'base_l2_head{h}').reshape(shape) for h in range(4)],axis=-1).astype(float)
    headratio=np.full_like(dh,np.nan)
    for s in range(3):
        for l in range(5):
            for h in range(4):
                b=bh[s,l,:,h];pos=b[b>0]
                t=.001*np.median(pos) if len(pos) else np.inf
                valid=b>t
                headratio[s,l,valid,h]=dh[s,l,valid,h]/b[valid]
    energy=np.divide(dh**2,(dh**2).sum(axis=-1,keepdims=True),out=np.zeros_like(dh),where=(dh**2).sum(axis=-1,keepdims=True)>0)
    # Four recorded head blocks partition the residual coordinates; squared norms partition its energy.
    hhi=(energy**2).sum(axis=-1)
    effective=np.exp(-np.sum(energy*np.log(np.maximum(energy,1e-300)),axis=-1))
    edge_mean=delta[:,:,physical].mean(axis=2)
    ratio_mean=ratio[:,:,physical].mean(axis=2)
    share=edge_mean/edge_mean.sum(axis=1,keepdims=True)
    relshare=ratio_mean/ratio_mean.sum(axis=1,keepdims=True)
    max_layer=edge_mean.argmax(axis=1);ties=(edge_mean==edge_mean.max(axis=1,keepdims=True)).sum(axis=1)
    base_info=dict(test_index=i,material_id=meta['material_id'],structure_sha256=meta['structure_sha256'],
                   atom_count=int(ac.array(g,'atom_count')[0]),physical_edge_count=int(physical.sum()))
    result=[];head_result=[]
    for bi in range(-1,rs.BIN_COUNT):
        m=physical & ((bin_ids==bi) if bi>=0 else True)
        n=int(m.sum())
        for s,seed in enumerate(SEEDS):
            for l in range(5):
                rr=ratio[s,l,m]
                head=dh[s,l,m];hb=bh[s,l,m];hr=headratio[s,l,m];en=energy[s,l,m]
                parent=dict(**base_info,seed=seed,layer_id=l,bin_id=bi,head_id=-1,edge_count=n,
                    ratio_count=int(np.isfinite(rr).sum()),improvement=float(paired[seed,i]['improvement']),
                    base_mean=float(base[s,l,m].mean()) if n else None,
                    **describe(delta[s,l,m],'delta_'),**{k:v for k,v in describe(rr,'ratio_').items() if k!='ratio_p99'})
                if bi==-1:parent.update(layer_norm_share=float(share[s,l]),layer_ratio_share=float(relshare[s,l]),
                    maximum_layer=int(max_layer[s]),maximum_layer_ties=int(ties[s]),head_hhi=float(hhi[s,l,m].mean()),
                    head_max_share=float(en.max(axis=-1).mean()),effective_heads=float(effective[s,l,m].mean()))
                result.append(parent)
                for h in range(4):
                    valid=np.isfinite(hr[:,h])
                    layer_valid=np.isfinite(rr)
                    head_result.append(dict(**base_info,seed=seed,layer_id=l,bin_id=bi,head_id=h,edge_count=n,
                        ratio_count=int(valid.sum()),improvement=parent['improvement'],
                        base_mean=float(hb[:,h].mean()) if n else None,
                        head_energy_share=float(en[:,h].mean()) if n else None,
                        head_over_layer_base=float((head[layer_valid,h]/base[s,l,m][layer_valid]).mean()) if layer_valid.any() else None,
                        **describe(head[:,h],'delta_'),**{k:v for k,v in describe(hr[:,h],'ratio_').items() if k!='ratio_p99'}))
    return result,head_result


def preflight():
    report,rows,originals,pairs=verify_seals()
    dump('LAYER_SOURCE_AUDIT.json',report)
    indices=[0,12,216,251,893,1553]
    filters=[('test_index','in',indices)]
    geometry=pq.read_table(ac.RUN/ac.GEOMETRY,filters=filters)
    residual=pq.read_table(ac.RUN/ac.RESIDUAL,filters=filters)
    old=pd.read_csv(S1/'CRYSTAL_RADIAL_FEATURES.csv').set_index(['seed','test_index','layer_id','bin_id'])
    differences=[];head_error=0
    for i in indices:
        g=geometry.filter(pa.compute.equal(geometry['test_index'],i));r=residual.filter(pa.compute.equal(residual['test_index'],i))
        gate,physical,_=ac.geometry_check(i,g,rows[i],originals[i]['atoms'])
        ac.residual_check(i,r,gate,physical)
        layer,heads=crystal_records(i,g,r,rows[i],pairs)
        for row in layer:
            if row['bin_id']==-1:continue
            original=old.loc[row['seed'],i,row['layer_id'],row['bin_id']]
            for key in ('delta_mean','ratio_mean','base_mean','edge_count','ratio_count'):
                name='ratio_edge_count' if key=='ratio_count' else key
                a,b=row[key],original[name]
                if a is None:ac.need(pd.isna(b),'CPU null semantics differ')
                else:differences.append(abs(a-b))
        for seed in SEEDS:
            for l in range(5):
                energy=sum(x['head_energy_share'] for x in heads if x['seed']==seed and x['layer_id']==l and x['bin_id']==-1)
                head_error=max(head_error,abs(energy-1))
    ac.need(max(differences)<1e-10 and head_error<1e-12,'CPU sample arithmetic mismatch')
    p=dict(status='LAYER_CPU_PREFLIGHT_PASS',sample_test_indices=indices,sample_material_ids=[rows[i]['material_id'] for i in indices],
        seed_crystal_layer_units=len(indices)*3*5,layer_mean_agreement_max_error=max(differences),head_energy_sum_max_error=head_error,
        layer_edges_equal=True,layer_ratio_floor_unchanged=True,head_channels=128,heads=4,torch_imported='torch' in sys.modules,
        sources={x.name:ac.sha(x) for x in OUT.glob('*.py')},bootstrap_seed=BOOT_SEED,bootstrap_replicates=BOOT)
    ac.need(not p['torch_imported'],'CPU preflight imported torch')
    dump('LAYER_CPU_PREFLIGHT.json',p)
    print('LAYER_CPU_PREFLIGHT_PASS',flush=True)


def extract_features(rows,originals,paired):
    writers={n:Writer(n) for n in ('PER_CRYSTAL_LAYER_FEATURES.parquet','PER_CRYSTAL_LAYER_DISTANCE.parquet',
                                    'PER_CRYSTAL_HEAD_FEATURES.parquet','PER_CRYSTAL_HEAD_DISTANCE.parquet')}
    seen=0;raw_counts=Counter()
    with pq.ParquetFile(ac.RUN/ac.GEOMETRY) as gf,pq.ParquetFile(ac.RUN/ac.RESIDUAL) as rf:
        for (i,g),(j,r) in zip(ac.groups(gf),ac.groups(rf),strict=True):
            ac.need(i==j==seen,'Source crystal sequence differs')
            gate,physical,geo=ac.geometry_check(i,g,rows[i],originals[i]['atoms'])
            checked=ac.residual_check(i,r,gate,physical)
            features,heads=crystal_records(i,g,r,rows[i],paired)
            for name,data in (('LAYER',features),('HEAD',heads)):
                writers[f'PER_CRYSTAL_{name}_FEATURES.parquet'].add([x for x in data if x['bin_id']==-1])
                writers[f'PER_CRYSTAL_{name}_DISTANCE.parquet'].add([x for x in data if x['bin_id']>=0])
            raw_counts.update(geometry=geo['n'],residual=checked['rows'],layer_units=15)
            seen+=1
            if seen%1000==0:print(f'Layer features {seen}/{N}',flush=True)
    for w in writers.values():w.close()
    ac.need(seen==N and raw_counts['residual']==24664470 and raw_counts['layer_units']==63585,'Full grid mismatch')
    dump('LAYER_FEATURE_SCAN.json',dict(crystals=seen,raw_counts=dict(raw_counts),
        derived_rows={n:w.rows for n,w in writers.items()},physical_mask_and_head_norm_checks='full source scan passed'))


def mean_ci(x,rng):
    if len(x)==0:return None,None
    draws=rng.integers(0,len(x),size=(BOOT,len(x)),dtype=np.int32)
    return rs.interval(x[draws].mean(axis=1))


def distribution(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return dict(mean=None,median=None,sd=None,p10=None,p25=None,p75=None,p90=None,p99=None,
                              trimmed_mean10=None,top_1pct_response_share=None)
    q=np.quantile(a,[.5,.1,.25,.75,.9,.99])
    top=max(1,int(np.ceil(.01*len(a))))
    return dict(mean=float(a.mean()),median=float(q[0]),sd=float(a.std(ddof=1)) if len(a)>1 else None,
        p10=float(q[1]),p25=float(q[2]),p75=float(q[3]),p90=float(q[4]),p99=float(q[5]),
        trimmed_mean10=float(stats.trim_mean(a,.1)),top_1pct_response_share=float(np.sort(a)[-top:].sum()/a.sum()) if a.sum()>0 else None)


def descriptor(l,bin_id,h=-1):
    return dict(layer_id=int(l),head_id=int(h),bin_id=int(bin_id),interval=prior.bin_record(bin_id)['interval'])


def summaries(frame,keys,responses):
    output=[];rng=np.random.default_rng(BOOT_SEED)
    for key,block in frame.groupby(keys,sort=True):
        d=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
        for r in responses:
            matrix=block.pivot(index='test_index',columns='seed',values=r).reindex(columns=SEEDS)
            for seed in (*SEEDS,'three_seed_mean'):
                complete=matrix.dropna().mean(axis=1) if seed=='three_seed_mean' else matrix[seed].dropna()
                raw=block if seed=='three_seed_mean' else block[block.seed==seed]
                raw=raw[raw.test_index.isin(complete.index)]
                v=complete.to_numpy();lo,hi=mean_ci(v,rng)
                total=int(raw.edge_count.sum());valid=int(raw.ratio_count.sum())
                weight=raw.ratio_count if r=='ratio_mean' else raw.edge_count
                output.append(dict(**d,seed=seed,response=r,crystals=len(v),crystal_coverage=len(v)/N,
                    physical_edges_per_seed=int(raw[raw.seed==SEEDS[0]].edge_count.sum()) if seed=='three_seed_mean' else total,
                    edge_seed_observations=total,valid_ratio_edge_seed_observations=valid,
                    ratio_missing_share=(total-valid)/total if total else None,**distribution(v),ci95_low=lo,ci95_high=hi,
                    edge_weighted_mean=float(np.sum(raw[r]*weight)/weight.sum()) if weight.sum()>0 else None))
    return pd.DataFrame(output)


def contrasts(frame):
    output=[];rng=np.random.default_rng(BOOT_SEED)
    for r in ('delta_mean','ratio_mean'):
        p=frame.pivot(index='test_index',columns=['seed','layer_id'],values=r)
        for a,b in PAIR_LAYERS:
            diff=np.column_stack([p[s,a]-p[s,b] for s in SEEDS]);draw=rng.integers(0,N,size=(BOOT,N),dtype=np.int32)
            for j,s in enumerate((*SEEDS,'three_seed_mean')):
                v=diff[:,j] if j<3 else diff.mean(axis=1)
                estimates=v[draw].mean(axis=1);lo,hi=rs.interval(estimates)
                output.append(dict(layer_a=a,layer_b=b,response=r,seed=s,crystals=N,**distribution(v),
                    ci95_low=lo,ci95_high=hi,positive_share=float((v>0).mean()),
                    unit='message units' if r=='delta_mean' else 'dimensionless',
                    planned_comparison=(a,b) in ((2,4),(2,0))))
    return pd.DataFrame(output)


def seed_consistency(frame):
    result=[]
    for (l,bi),block in frame.groupby(['layer_id','bin_id'],sort=True):
        for r in ('delta_mean','ratio_mean'):
            p=block.pivot(index='test_index',columns='seed',values=r).reindex(columns=SEEDS)
            for a,b in combinations(SEEDS,2):
                v=p[[a,b]].dropna();n=len(v)
                rho=float(stats.spearmanr(v[a],v[b]).statistic) if n>=20 and v[a].nunique()>1 and v[b].nunique()>1 else None
                result.append(dict(layer_id=l,bin_id=bi,response=r,seed_a=a,seed_b=b,crystals=n,spearman_rho=rho))
    return pd.DataFrame(result)


def extra_tables(allf,distance):
    maxima=[];rng=np.random.default_rng(BOOT_SEED)
    values=allf[allf.layer_id==0].pivot(index='test_index',columns='seed',values='maximum_layer').reindex(columns=SEEDS).to_numpy()
    ac.need(np.all(allf.maximum_layer_ties==1),'Maximum layer ties require explicit allocation')
    draw=rng.integers(0,N,size=(BOOT,N),dtype=np.int32)
    for l in range(5):
        flags=(values==l).astype(float)
        for j,s in enumerate((*SEEDS,'three_seed_mean')):
            x=flags[:,j] if j<3 else flags.mean(axis=1)
            lo,hi=rs.interval(x[draw].mean(axis=1))
            maxima.append(dict(layer_id=l,seed=s,crystals=N,maximum_layer_share=float(x.mean()),ci95_low=lo,ci95_high=hi))
    rs.write_rows(OUT/'LAYER_MAXIMUM_FREQUENCY.csv',maxima)
    paired=[]
    for l in range(5):
        for r in ('delta_mean','ratio_mean'):
            p=distance[distance.layer_id==l].pivot(index='test_index',columns=['seed','bin_id'],values=r)
            for a,b in ((0,3),(0,4)):
                common=p[[ (s,k) for s in SEEDS for k in (a,b)]].dropna();n=len(common)
                diff=np.column_stack([common[s,a]-common[s,b] for s in SEEDS])
                draw=rng.integers(0,n,size=(BOOT,n),dtype=np.int32)
                for j,s in enumerate((*SEEDS,'three_seed_mean')):
                    x=diff[:,j] if j<3 else diff.mean(axis=1);lo,hi=rs.interval(x[draw].mean(axis=1))
                    paired.append(dict(layer_id=l,response=r,seed=s,bin_a=a,bin_b=b,common_crystals=n,
                                       **distribution(x),ci95_low=lo,ci95_high=hi,positive_share=float((x>0).mean())))
    rs.write_rows(OUT/'LAYER_DISTANCE_PAIRED_COMPARISONS.csv',paired)


def association_jobs(allf,distance,heads):
    jobs=[]
    for (l,bi),block in pd.concat([allf,distance],ignore_index=True).groupby(['layer_id','bin_id'],sort=True):
        for r in ('delta_mean','ratio_mean'):
            jobs.append((dict(scope='layer',layer_id=l,head_id=-1,bin_id=bi,feature=r),block,r))
    for (l,h),block in heads.groupby(['layer_id','head_id'],sort=True):
        for r in ('delta_mean','ratio_mean'):
            jobs.append((dict(scope='head_auxiliary',layer_id=l,head_id=h,bin_id=-1,feature=r),block,r))
    for a,b in ((2,4),(2,0)):
        for r in ('delta_mean','ratio_mean'):
            block=allf[allf.layer_id==a].copy().set_index(['seed','test_index'])
            other=allf[allf.layer_id==b].set_index(['seed','test_index'])
            block[r]=block[r]-other[r]
            jobs.append((dict(scope='layer_contrast',layer_id=a,other_layer_id=b,head_id=-1,bin_id=-1,feature=r),block.reset_index(),r))
    return jobs


def associations(allf,distance,heads):
    outputs=[];design=[]
    for d,block,field in association_jobs(allf,distance,heads):
        pivot=block.pivot(index='test_index',columns='seed',values=[field,'improvement','atom_count','physical_edge_count']).dropna()
        n=len(pivot);bi=d['bin_id'];x=pivot[field].reindex(columns=SEEDS).to_numpy();y=pivot.improvement.reindex(columns=SEEDS).to_numpy()
        z=np.column_stack([pivot[k][SEEDS[0]] for k in ('atom_count','physical_edge_count')])
        # Every layer/head in a distance stratum uses one material-draw design and all seed records.
        seed=BOOT_SEED+bi+1
        draws=np.random.default_rng(seed).integers(0,n,size=(BOOT,n),dtype=np.int32) if n>=20 else None
        design.append(dict(**d,crystals=n,rng_seed=seed,bootstrap_replicates=BOOT if draws is not None else 0,
            material_key_sha256=hashlib.sha256(np.asarray(pivot.index,dtype='<i4').tobytes()).hexdigest(),
            draw_positions_sha256=hashlib.sha256(draws.astype('<i4',copy=False).tobytes()).hexdigest() if draws is not None else None))
        for method in ('spearman_rank','pearson'):
            if draws is None:point=np.full((2,4),np.nan);boot=np.empty((0,2,4))
            else:point,boot=prior.corr_bootstrap(x,y,z,draws,method=='spearman_rank')
            for k,adjustment in enumerate(('unadjusted','adjusted_for_atom_and_physical_edge_counts')):
                for j,s in enumerate((*SEEDS,'mean_of_three_seed_estimates')):
                    v=float(point[k,j]);samples=boot[:,k,j];lo,hi=rs.interval(samples)
                    outputs.append(dict(**d,analysis=method,adjustment=adjustment,seed=s,crystals=n,
                        value=v if np.isfinite(v) else None,ci95_low=lo,ci95_high=hi,
                        valid_ci_replicates=int(np.isfinite(samples).sum()),exploratory=True))
        print('Association',d,n,flush=True)
    rs.write_rows(OUT/'LAYER_ERROR_ASSOCIATION.csv',outputs)
    rs.write_rows(OUT/'LAYER_BOOTSTRAP_DESIGN.csv',design)


def run():
    pre=ac.read_json(OUT/'LAYER_CPU_PREFLIGHT.json')
    ac.need(pre['status']=='LAYER_CPU_PREFLIGHT_PASS' and not pre['torch_imported'],'CPU preflight required')
    for n,h in pre['sources'].items():ac.need(ac.sha(OUT/n)==h,'Analysis source changed after preflight')
    report,rows,originals,paired=verify_seals()
    ac.need(report['raw_marker_sha256']==ac.read_json(OUT/'LAYER_SOURCE_AUDIT.json')['raw_marker_sha256'],'Raw source changed after check')
    extract_features(rows,originals,paired)
    allf=pq.read_table(OUT/'PER_CRYSTAL_LAYER_FEATURES.parquet').to_pandas()
    distance=pq.read_table(OUT/'PER_CRYSTAL_LAYER_DISTANCE.parquet').to_pandas()
    heads=pq.read_table(OUT/'PER_CRYSTAL_HEAD_FEATURES.parquet').to_pandas()
    allf.to_csv(OUT/'PER_CRYSTAL_LAYER_FEATURES.csv',index=False,mode='x')
    summary=summaries(allf,['layer_id'],('delta_mean','ratio_mean','base_mean','layer_norm_share','layer_ratio_share','head_hhi','head_max_share','effective_heads'))
    summary.to_csv(OUT/'LAYER_RESPONSE_SUMMARY.csv',index=False,mode='x')
    dist=summaries(distance,['layer_id','bin_id'],('delta_mean','ratio_mean','base_mean'))
    dist.to_csv(OUT/'LAYER_DISTANCE_RESPONSE.csv',index=False,mode='x')
    pair=contrasts(allf);pair.to_csv(OUT/'LAYER_PAIRED_COMPARISONS.csv',index=False,mode='x')
    consistency=seed_consistency(pd.concat([allf,distance],ignore_index=True))
    consistency.to_csv(OUT/'LAYER_SEED_CONSISTENCY.csv',index=False,mode='x')
    head_summary=summaries(heads,['layer_id','head_id'],('delta_mean','ratio_mean','base_mean','head_energy_share','head_over_layer_base'))
    head_summary.to_csv(OUT/'LAYER_HEAD_SUMMARY.csv',index=False,mode='x')
    head_distance=pq.read_table(OUT/'PER_CRYSTAL_HEAD_DISTANCE.parquet',columns=['seed','test_index','layer_id','head_id','bin_id',
        'edge_count','ratio_count','delta_mean','ratio_mean']).to_pandas()
    hd=summaries(head_distance,['layer_id','head_id','bin_id'],('delta_mean','ratio_mean'))
    hd.to_csv(OUT/'LAYER_HEAD_DISTANCE_RESPONSE.csv',index=False,mode='x')
    extra_tables(allf,distance)
    associations(allf,distance,heads)
    from layer_figures import figures
    figures(OUT)
    ac.need('torch' not in sys.modules,'Unexpected model import')
    print('LAYER_CPU_ANALYSIS_COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args()
    preflight() if args.check else run()
