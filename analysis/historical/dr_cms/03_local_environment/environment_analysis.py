"""CPU crystal/atom/environment joins and cluster statistics from sealed sources."""
import environment_core as e
from environment_core import HERE,S1,S2,ac
import json
import hashlib
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats
sys.path.insert(0,str(S1))
import analyze_collection as prior
import radial_stats as rs

SEEDS=(123,42,2025)
N=4239
CN_LABELS=('0–<2','2–<4','4–<6','6–<8','8–<12','12+')
CONTROLS=['atom_count','density_g_cm3','mean_atomic_number','element_count','physical_edge_count','hydrogen_fraction']
FEATURES=['cn_mean','cn_expected_mean','cn_std','cn_entropy','nearest_mean','nearest_min','bond_mean','bond_cv',
          'local_bond_cv_mean','true_short_atom_fraction','selected_short_fraction']


def csv(name,rows):
    if isinstance(rows,pd.DataFrame):rows.to_csv(HERE/name,index=False,mode='x')
    else:rs.write_rows(HERE/name,rows)


def parquet(name,rows):
    path=HERE/name;ac.need(not path.exists(),'Refusing overwrite '+name)
    table=pa.Table.from_pylist(rows) if isinstance(rows,list) else pa.Table.from_pandas(rows,preserve_index=False)
    pq.write_table(table,path,compression='zstd',row_group_size=65536)


def cn_group(x):
    if x is None or not np.isfinite(x):return 'FAILED'
    return CN_LABELS[np.searchsorted(e.CN_EDGES,x,side='right')-1]


def shards():
    complete=ac.read_json(HERE/'STRUCTURE_EXTRACTION_COMPLETE.json')
    ac.need(complete['crystals']==N and complete['method_sha256']==e.digest(e.method()),'Incomplete structure extraction')
    result=[]
    for i in range(N):
        q=HERE/'structure_shards'/f'{i:04d}.json'
        ac.need(ac.sha(q)==complete['shard_sha256'][q.name],'Structure shard seal differs')
        value=ac.read_json(q);ac.need(value['identity']['test_index']==i,'Shard material order mismatch')
        result.append(value)
    return result


def prepare():
    data=shards();materials,records,paired,_=e.parse_inputs()
    crystals=[];atoms=[];neighbors=[];fail=[];warning=Counter()
    for i,v in enumerate(data):
        ac.need(v['identity']==dict(test_index=i,material_id=materials[i]['material_id'],structure_sha256=materials[i]['structure_sha256']), 'Structure shard identity mismatch')
        crystals.append(v['crystal']);atoms.extend(v['atoms']);neighbors.extend(v['neighbors']);warning.update(v['warnings'])
        fail.extend(dict(test_index=i,material_id=v['identity']['material_id'],**f) for f in v['failures'])
    frame=pd.DataFrame(crystals)
    csv('CRYSTAL_ENVIRONMENT_FEATURES.csv',frame)
    parquet('ATOM_ENVIRONMENT_FEATURES.parquet',atoms);parquet('COORDINATION_NEIGHBORS.parquet',neighbors)
    e.write('COORDINATION_COVERAGE.json',dict(crystals=N,atoms_expected=sum(len(o['atoms']['elements']) for o in records),
        atoms_recorded=len(atoms),atoms_valid=int(frame.valid_atoms.sum()),status_counts=frame.status.value_counts().to_dict(),
        method_coverage_fraction=float(frame.valid_atoms.sum()/frame.atom_count.sum()),warnings=dict(warning),failures=fail,
        failed_crystals=frame[frame.status.ne('OK')][['test_index','material_id','status','coverage']].to_dict('records')))
    # A wholly inapplicable method is blocked, with every failed shard preserved.
    ac.need(frame.valid_atoms.sum()>0,'CrystalNN did not resolve any atomic environment')
    lookup={i:pd.DataFrame(v['atoms']).set_index('atom_index') for i,v in enumerate(data)}
    short_rows=[];short_crystals=[];environment=[];atom_path=HERE/'ATOM_LAYER_RESPONSE.parquet';writer=None
    with pq.ParquetFile(ac.RUN/ac.GEOMETRY) as gf,pq.ParquetFile(ac.RUN/ac.RESIDUAL) as rf:
        for (i,g),(j,r) in zip(ac.groups(gf),ac.groups(rf),strict=True):
            ac.need(i==j,'Message/structure group mismatch')
            atom=lookup[i];v=data[i];allg=g.to_pandas();mask=allg.gate.to_numpy();pg=allg[mask].copy()
            physical=pg.physical_analysis.to_numpy();validg=pg[physical]
            n=len(atom);edgecount=len(pg);shape=(3,5,edgecount)
            delta,ratio=(ac.array(r,k).reshape(shape).astype(float)[:,:,physical] for k in ('delta_norm','ratio'))
            dst=validg.dst_atom.to_numpy();incoming=np.bincount(dst,minlength=n)
            cn=atom.cn_integer.reindex(range(n)).to_numpy();groups=np.array([cn_group(x) for x in cn])
            node_delta=np.empty((3,5,n));node_ratio=np.empty((3,5,n))
            atomrows=[]
            for s,seed in enumerate(SEEDS):
                for l in range(5):
                    for values,output in ((delta,node_delta),(ratio,node_ratio)):
                        total=np.bincount(dst,weights=values[s,l],minlength=n)
                        output[s,l]=np.divide(total,incoming,out=np.full(n,np.nan),where=incoming>0)
                    for a in range(n):
                        atomrows.append(dict(test_index=i,material_id=materials[i]['material_id'],atom_index=a,seed=seed,layer_id=l,
                            cn_group=str(groups[a]),cn_integer=int(cn[a]) if np.isfinite(cn[a]) else None,incoming_model_edges=int(incoming[a]),
                            delta_mean=float(node_delta[s,l,a]) if incoming[a] else None,ratio_mean=float(node_ratio[s,l,a]) if incoming[a] else None))
                    for label in sorted(set(groups)):
                        m=(groups==label)&(incoming>0)
                        environment.append(dict(test_index=i,material_id=materials[i]['material_id'],seed=seed,layer_id=l,cn_group=label,
                            contributing_atoms=int(m.sum()),crystal_atom_count=n,delta_mean=float(node_delta[s,l,m].mean()) if m.any() else None,
                            ratio_mean=float(node_ratio[s,l,m].mean()) if m.any() else None,improvement=float(paired[seed,i]['improvement'])))
            table=pa.Table.from_pylist(atomrows)
            if writer is None:writer=pq.ParquetWriter(atom_path,table.schema,compression='zstd')
            writer.write_table(table,row_group_size=65536)
            contact={(b['center_atom'],b['neighbor_atom'],b['shift_a'],b['shift_b'],b['shift_c']):b for b in v['neighbors']}
            short=validg.r_angstrom.to_numpy()<1.5;frozen_short=int(short.sum())
            selected_source=selected_destination=both=0
            for z in validg[short].itertuples():
                shift=(int(z.shift_a),int(z.shift_b),int(z.shift_c));src,dest=int(z.src_atom),int(z.dst_atom)
                source=contact.get((src,dest,*shift));destination=contact.get((dest,src,*[-x for x in shift]))
                a=bool(source and source['selected']);b=bool(destination and destination['selected'])
                selected_source+=a;selected_destination+=b;both+=a and b
                elements=sorted([str(atom.loc[src,'element']),str(atom.loc[dest,'element'])])
                raw=records[i]['atoms'];lattice=np.asarray(raw['lattice_mat']);coords=np.asarray(raw['coords'])
                frac=coords@np.linalg.inv(lattice) if raw.get('cartesian',False) else coords
                distance=float(np.linalg.norm((frac[dest]+shift-frac[src])@lattice))
                short_rows.append(dict(test_index=i,material_id=materials[i]['material_id'],edge_row=int(z.edge_row),src_atom=src,dst_atom=dest,
                    src_element=str(atom.loc[src,'element']),dst_element=str(atom.loc[dest,'element']),element_pair='–'.join(elements),
                    shift_a=shift[0],shift_b=shift[1],shift_c=shift[2],model_distance_angstrom=float(z.r_angstrom),raw_distance_angstrom=distance,
                    periodic=any(shift),periodic_self=src==dest and any(shift),selected_from_source=a,selected_from_destination=b,
                    source_cn=int(cn[src]) if np.isfinite(cn[src]) else None,destination_cn=int(cn[dest]) if np.isfinite(cn[dest]) else None,
                    source_probability=source['probability_weight'] if source else 0.,destination_probability=destination['probability_weight'] if destination else 0.))
            short_crystals.append(dict(test_index=i,material_id=materials[i]['material_id'],structure_sha256=materials[i]['structure_sha256'],
                model_short_present=frozen_short>0,model_short_directed_edges=frozen_short,model_physical_edges=len(validg),
                selected_source_edges=selected_source,selected_destination_edges=selected_destination,selected_both_edges=both,
                selected_destination_share=selected_destination/frozen_short if frozen_short else None,
                raw_true_short_contacts=v['crystal'].get('true_short_contact_directed_count'),
                minimum_raw_contact=v['crystal'].get('nearest_min')))
            if (i+1)%1000==0:print('Joined atom environments',i+1,flush=True)
    writer.close();parquet('SHORT_DISTANCE_EDGE_CLASSIFICATION.parquet',short_rows)
    csv('SHORT_DISTANCE_ENVIRONMENT.csv',short_crystals);csv('CRYSTAL_COORDINATION_RESPONSE.csv',environment)
    small=pd.DataFrame(short_rows)
    chemistry=[]
    for key,b in small.groupby('element_pair',sort=True):
        chemistry.append(dict(element_pair=key,directed_model_edges=len(b),crystals=b.test_index.nunique(),
            selected_destination_edges=int(b.selected_from_destination.sum()),selected_destination_share=float(b.selected_from_destination.mean()),
            periodic_edges=int(b.periodic.sum()),periodic_self_edges=int(b.periodic_self.sum()),
            raw_distance_mean=float(b.raw_distance_angstrom.mean()),raw_distance_min=float(b.raw_distance_angstrom.min())))
    csv('SHORT_DISTANCE_CHEMISTRY.csv',sorted(chemistry,key=lambda d:-d['directed_model_edges']))
    with_short={r['test_index'] for r in short_crystals if r['model_short_present']}
    elements=[]
    for symbol in sorted({a['element'] for a in atoms}):
        full={a['test_index'] for a in atoms if a['element']==symbol}
        nshort=len(full&with_short);nother=len(full-with_short)
        elements.append(dict(element=symbol,short_crystals=nshort,other_crystals=nother,short_prevalence=nshort/738,
                             other_prevalence=nother/(N-738)))
    csv('SHORT_DISTANCE_ELEMENTS.csv',elements)
    source=ac.read_json(S1/'RADIAL_COLLECTION_FINAL_AUDIT.json')
    ac.need(len(with_short)==738 and len(short_rows)==31356 and sum(r['model_physical_edges'] for r in short_crystals)==source['scanned']['physical'],
            'Physical/short-range graph coverage mismatch')
    e.write('ENVIRONMENT_JOIN_COMPLETE.json',dict(crystals=N,short_crystals=len(with_short),model_short_directed_edges=len(short_rows),
        atom_layer_rows=pq.ParquetFile(atom_path).metadata.num_rows,environment_units=len(environment),raw_identity_verified=True))


def joined():
    frame=pd.read_csv(HERE/'CRYSTAL_ENVIRONMENT_FEATURES.csv').sort_values('test_index').set_index('test_index')
    short=pd.read_csv(HERE/'SHORT_DISTANCE_ENVIRONMENT.csv').set_index('test_index')
    frame=frame.join(short.drop(columns=['material_id','structure_sha256']),validate='one_to_one')
    frame['physical_edge_count']=frame.model_physical_edges
    frame['cn_group']=frame.cn_mean.map(cn_group)
    layer=pd.read_parquet(S2/'PER_CRYSTAL_LAYER_FEATURES.parquet')
    p=pd.read_csv(ac.FROZEN/'MP_FE_PAIRED_PREDICTIONS.csv').set_index(['seed','test_index'])
    ac.need(len(p)==12717 and set(p.index.get_level_values(0))==set(SEEDS),'Paired seed set changed')
    for i,row in frame.iterrows():
        ac.need(all(p.loc[s,i]['material_id']==row.material_id and p.loc[s,i]['structure_sha256']==row.structure_sha256 for s in SEEDS),'Environment/prediction mismatch')
    whole=layer.groupby(['seed','test_index'])[['delta_mean','ratio_mean']].mean().unstack('seed')
    return frame,p,layer,whole


def centered(a):return a-a.mean(axis=1,keepdims=True)


def correlations(x,y,z,rank):
    if rank:x,y,z=(stats.rankdata(a,axis=1) for a in (x,y,z))
    x,y,z=map(centered,(x,y,z))
    def coefficient(a,b):
        d=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        return np.divide((a*b).sum(axis=1),d,out=np.full(d.shape,np.nan),where=d>1e-12)
    unadjusted=coefficient(x,y);basis=[]
    for k in range(z.shape[-1]):
        v=z[:,:,k:k+1].copy()
        for q in basis:v-=q*(q*v).sum(axis=1,keepdims=True)
        norm=np.linalg.norm(v,axis=1,keepdims=True)
        q=np.divide(v,norm,out=np.zeros_like(v),where=norm>1e-10);basis.append(q)
    for q in basis:
        x-=q*(q*x).sum(axis=1,keepdims=True);y-=q*(q*y).sum(axis=1,keepdims=True)
    return np.stack([unadjusted,coefficient(x,y)],axis=1)


def association(feature,target,frame,metadata):
    # Material features are repeated across the fixed seed axis before resampling.
    index=np.isfinite(target).all(axis=1)&np.isfinite(feature)&np.isfinite(frame[CONTROLS]).all(axis=1)
    x=np.repeat(np.asarray(feature)[index,None],3,axis=1);y=target[index];z=frame.loc[index,CONTROLS].to_numpy(dtype=float)
    n=len(x);seed=e.BOOT_SEED
    draw=np.random.default_rng(seed).integers(0,n,size=(e.BOOT,n),dtype=np.int32) if n>=20 else None
    output=[]
    for method in ('spearman','pearson'):
        point=correlations(x[None],y[None],z[None],method=='spearman')[0] if draw is not None else np.full((2,3),np.nan)
        boot=np.concatenate([correlations(x[d],y[d],z[d],method=='spearman') for d in np.array_split(draw,125)]) if draw is not None else np.empty((0,2,3))
        for k,adj in enumerate(('unadjusted','count_density_composition_adjusted')):
            for j,seedlabel in enumerate((*SEEDS,'three_seed_mean')):
                v=point[k,j] if j<3 else point[k].mean();samples=boot[:,k,j] if j<3 else boot[:,k].mean(axis=1)
                lo,hi=rs.interval(samples)
                output.append(dict(analysis='feature_correlation',**metadata,method=method,adjustment=adj,seed=seedlabel,crystals=n,
                    value=float(v) if np.isfinite(v) else None,ci95_low=lo,ci95_high=hi,valid_ci_replicates=int(np.isfinite(samples).sum()),
                    material_key_sha256=hashlib.sha256(np.asarray(frame.index[index],dtype='<i4').tobytes()).hexdigest()))
    return output


def means(x,rng):
    n=len(x)
    draws=rng.integers(0,n,size=(e.BOOT,n),dtype=np.int32) if n else None
    output=[]
    for j,s in enumerate((*SEEDS,'three_seed_mean')):
        a=x[:,j] if j<3 else x.mean(axis=1)
        lo,hi=rs.interval(a[draws].mean(axis=1)) if n>=20 else (None,None)
        output.append(dict(seed=s,crystals=n,value=float(a.mean()) if n else None,median=float(np.median(a)) if n else None,
            sd=float(a.std(ddof=1)) if n>1 else None,ci95_low=lo,ci95_high=hi,positive_share=float((a>0).mean()) if n else None))
    return output


def performance_groups(frame):
    groups=[('all','all',np.ones(N,dtype=bool))]
    for label in (*CN_LABELS,'FAILED'):groups.append(('crystal_mean_CN',label,frame.cn_group.eq(label).to_numpy()))
    for flag,label in ((True,'short_present'),(False,'short_absent')):groups.append(('model_short_contact',label,frame.model_short_present.eq(flag).to_numpy()))
    for lo,hi in ((0,2),(2,5),(5,10),(10,np.inf)):groups.append(('density',f'[{lo},{hi})',(frame.density_g_cm3.ge(lo)&frame.density_g_cm3.lt(hi)).to_numpy()))
    for symbol in ('H','B','C','N','O'):
        m=frame.elements.map(lambda x:symbol in json.loads(x)).to_numpy()
        groups.append(('composition',f'has_{symbol}',m))
    for count in (1,2,3):groups.append(('element_count',str(count) if count<3 else '3+',frame.element_count.eq(count).to_numpy() if count<3 else frame.element_count.ge(count).to_numpy()))
    for system in ('triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic','UNKNOWN'):
        groups.append(('crystal_system',system,frame.crystal_system.eq(system).to_numpy()))
    groups.append(('coordination_coverage','complete',frame.coverage.eq(1).to_numpy()))
    groups.append(('coordination_coverage','partial_or_failed',frame.coverage.lt(1).to_numpy()))
    return groups


def statistics():
    frame,p,layer,whole=joined();rng=np.random.default_rng(e.BOOT_SEED)
    improvement=p.improvement.unstack('seed').reindex(index=frame.index,columns=SEEDS).to_numpy()
    aem=p.ae_matformer.unstack('seed').reindex(index=frame.index,columns=SEEDS).to_numpy()
    aed=p.ae_dr.unstack('seed').reindex(index=frame.index,columns=SEEDS).to_numpy()
    error=[];residual=[];layers=[];consistency=[]
    for kind,label,m in performance_groups(frame):
        for r in means(improvement[m],rng):
            j=SEEDS.index(r['seed']) if r['seed'] in SEEDS else None
            r.update(analysis='paired_group_performance',group_kind=kind,group=label,
                matformer_mae=float(aem[m,j].mean()) if m.any() and j is not None else float(aem[m].mean()) if m.any() else None,
                dr_mae=float(aed[m,j].mean()) if m.any() and j is not None else float(aed[m].mean()) if m.any() else None,
                unit='eV/atom',coverage=float(m.mean()))
            error.append(r)
        signs=[float(improvement[m,j].mean()) if m.any() else None for j in range(3)]
        consistency.append(dict(analysis='group_performance_direction',group_kind=kind,group=label,crystals=int(m.sum()),
            seed123=signs[0],seed42=signs[1],seed2025=signs[2],all_seeds_improve=all(v is not None and v>0 for v in signs)))
        for response in ('delta_mean','ratio_mean'):
            x=whole[response].reindex(index=frame.index,columns=SEEDS).to_numpy()
            for r in means(x[m],rng):residual.append(dict(analysis='structure_group_response',group_kind=kind,group=label,response=response,**r))
    for f in FEATURES:
        error.extend(association(frame[f].to_numpy(dtype=float),improvement,frame,dict(feature=f,target='improvement')))
        for response in ('delta_mean','ratio_mean'):
            target=whole[response].reindex(index=frame.index,columns=SEEDS).to_numpy()
            residual.extend(association(frame[f].to_numpy(dtype=float),target,frame,dict(feature=f,target=response)))
        for a,b in ((2,0),(2,4)):
            for response in ('delta_mean','ratio_mean'):
                pivot=layer.pivot(index='test_index',columns=['seed','layer_id'],values=response)
                target=np.column_stack([pivot[s,a]-pivot[s,b] for s in SEEDS])
                layers.extend(association(frame[f].to_numpy(dtype=float),target,frame,dict(feature=f,target=f'L{a}-L{b}',response=response)))
        print('Environment feature associations',f,flush=True)
    # Atom environments are nested inside crystal; equal atom means first, then equal crystals.
    nested=pd.read_csv(HERE/'CRYSTAL_COORDINATION_RESPONSE.csv')
    for (label,l),block in nested.groupby(['cn_group','layer_id']):
        for response in ('delta_mean','ratio_mean'):
            pivot=block.pivot(index='test_index',columns='seed',values=response).reindex(columns=SEEDS).dropna()
            for r in means(pivot.to_numpy(),rng):layers.append(dict(analysis='nested_atom_environment_response',cn_group=label,layer_id=int(l),response=response,**r))
    for label,block in nested.groupby('cn_group'):
        for response in ('delta_mean','ratio_mean'):
            pivot=block.pivot(index='test_index',columns=['seed','layer_id'],values=response).dropna()
            for a,b in ((2,0),(2,4)):
                x=np.column_stack([pivot[s,a]-pivot[s,b] for s in SEEDS])
                for r in means(x,rng):layers.append(dict(analysis='nested_atom_environment_paired_layer_difference',cn_group=label,
                     target=f'L{a}-L{b}',response=response,**r))
            # Same-environment mean response over layers, rank agreement across seeds.
            matrix=block.groupby(['test_index','seed'])[response].mean().unstack('seed').reindex(columns=SEEDS).dropna()
            for r in means(matrix.to_numpy(),rng):residual.append(dict(analysis='nested_atom_environment_response_all_layers',cn_group=label,response=response,**r))
            for a,b in ((123,42),(123,2025),(42,2025)):
                consistency.append(dict(analysis='nested_environment_response_rank',cn_group=label,response=response,
                    seed_a=a,seed_b=b,crystals=len(matrix),spearman=float(stats.spearmanr(matrix[a],matrix[b]).statistic) if len(matrix)>=20 else None))
    csv('ENVIRONMENT_ERROR_ASSOCIATION.csv',error);csv('ENVIRONMENT_RESIDUAL_ASSOCIATION.csv',residual)
    csv('ENVIRONMENT_LAYER_ASSOCIATION.csv',layers);csv('ENVIRONMENT_SEED_CONSISTENCY.csv',consistency)
    comparison=[]
    for f in ['atom_count','density_g_cm3','cn_mean','cn_std','nearest_mean','bond_mean','bond_cv','element_count']:
        for label,mask in [('short',frame.model_short_present),('other',~frame.model_short_present)]:
            values=frame.loc[mask,f].dropna().to_numpy()
            comparison.append(dict(feature=f,group=label,crystals=len(values),mean=float(values.mean()),median=float(np.median(values)),
                                   q25=float(np.quantile(values,.25)),q75=float(np.quantile(values,.75))))
    csv('SHORT_DISTANCE_GROUP_COMPARISON.csv',comparison)
    e.write('ENVIRONMENT_STATISTICS_COMPLETE.json',dict(bootstrap_replicates=e.BOOT,bootstrap_seed=e.BOOT_SEED,
        controls=CONTROLS,feature_list=FEATURES,groups=[(a,b,int(c.sum())) for a,b,c in performance_groups(frame)],
        error_rows=len(error),residual_rows=len(residual),layer_rows=len(layers),consistency_rows=len(consistency),
        material_resampling='one material-index vector per draw, retain all three seed columns',p_values_computed=False))
    print('ENVIRONMENT_CPU_STATISTICS_COMPLETE',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--statistics',action='store_true')
    args=parser.parse_args();prepare() if args.prepare else statistics()
