"""Accepted MP audit definitions, rebound to JARVIS 3-seed population. No model imports."""
import numpy as np
import pyarrow as pa
from collections import Counter
SEEDS=(123,42,3407)
STRUCTURE_TOL=dict(atol=2e-6,rtol=3e-7)
LATTICE_IMAGES=np.array([(0,0,1),(0,1,0),(1,0,0),(0,1,1),(1,0,1),(1,1,0)])
def need(claim, detail):
    if not claim:
        raise ValueError(detail)

def groups(file, columns=None):
    """Read consecutive test-index groups across Parquet batch boundaries."""
    current = None
    parts = []
    for batch in file.iter_batches(batch_size=65536, columns=columns, use_threads=False):
        keys = batch['test_index'].to_numpy()
        cuts = np.r_[0,np.flatnonzero(np.diff(keys))+1,len(keys)]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            key = int(keys[lo])
            if parts and key!=current:
                yield current, pa.Table.from_batches(parts).combine_chunks()
                parts = []
            current = key
            parts.append(batch.slice(int(lo),int(hi-lo)))
    if parts:
        yield current, pa.Table.from_batches(parts).combine_chunks()

def array(table,name):
    return table[name].to_numpy()

def geometry_check(i, tab, meta, structure):
    n = tab.num_rows
    need(n>0 and n%2==0 and np.array_equal(array(tab,'edge_row'),np.arange(n)), f'Geometry key gap at {i}')
    need(not any(col.null_count for col in tab.columns), f'Geometry null at {i}')
    for name,value in [('material_id',meta['material_id']),('structure_sha256',meta['structure_sha256'])]:
        need(tab[name].unique().to_pylist()==[value], f'Geometry {name} not bound at {i}')
    src,dst,origin,recursion = (array(tab,k) for k in ('src_atom','dst_atom','origin','neighbor_recursions'))
    ds = np.column_stack([array(tab,'shift_'+k) for k in 'abc'])
    archived = np.array(structure['lattice_mat'],dtype=float)
    lattice = np.round(archived,5)
    coords = np.array(structure['coords'],dtype=float)
    atoms = len(coords)
    need(np.all(array(tab,'atom_count')==atoms) and np.all(array(tab,'archive_raw_pos')==int(meta['archive_raw_pos']))
         and np.min([src.min(),dst.min()])>=0 and np.max([src.max(),dst.max()])<atoms,
         f'Geometry atom index or raw position mismatch at {i}')
    need(np.array_equal(src[::2],dst[1::2]) and np.array_equal(dst[::2],src[1::2])
         and np.array_equal(ds[::2],-ds[1::2]) and np.array_equal(origin[::2],origin[1::2]),f'Nonreciprocal edge pairing at {i}')
    need(np.all(np.isin(origin,[1,2,3])) and np.all(recursion==recursion[0]) and 0<=recursion[0]<8,f'Bad origin or search recursion at {i}')
    auxiliary = (src[::2]==dst[::2]) & (recursion[0]==0) & np.any(np.all(ds[::2,None,:]==LATTICE_IMAGES[None,:,:],axis=2),axis=1)
    need(np.array_equal(auxiliary,(origin[::2]&2)>0) and int(auxiliary.sum())==(atoms*6 if recursion[0]==0 else 0),f'Auxiliary image identity mismatch at {i}')
    base_tuple = list(zip(src.tolist(),dst.tolist()))
    full_tuple = [(*uv,*image) for uv,image in zip(base_tuple,ds.tolist(),strict=True)]
    for keys,col in ((base_tuple,'directed_atom_pair_multiplicity'),(full_tuple,'tuple_multiplicity')):
        multiplicity = Counter(keys)
        need(np.array_equal(array(tab,col),[multiplicity[k] for k in keys]),f'Geometry multiplicity mismatch at {i}')
    radii,archive,model = (array(tab,k) for k in ('r_angstrom','r_archive_angstrom','r_model_fp32'))
    stored = np.stack([radii,archive,model])
    need(np.isfinite(stored).all() and (stored>=0).all(),f'Invalid radius at {i}')
    frac = coords @ np.linalg.inv(lattice) if structure.get('cartesian',False) else coords
    frac_archived = coords @ np.linalg.inv(archived) if structure.get('cartesian',False) else coords
    dist = np.linalg.norm((frac[dst]+ds-frac[src]) @ lattice,axis=1)
    dist_archive = np.linalg.norm((frac_archived[dst]+ds-frac_archived[src]) @ archived,axis=1)
    need(np.allclose(radii,dist,atol=1e-10,rtol=1e-12) and np.allclose(archive,dist_archive,atol=1e-10,rtol=1e-12)
         and np.allclose(model,dist,**STRUCTURE_TOL),f'Runtime/static position or radius differs at {i}')
    periodic = np.any(ds!=0,axis=1); same = src==dst; zero = same & ~periodic
    gate = origin==1; physical = gate & ~zero & (radii>0)
    for k,v in (('periodic',periodic),('same_atom',same),('zero_shift_self',zero),('gate',gate),('physical_analysis',physical)):
        need(np.array_equal(array(tab,k),v),f'Physical-mask mismatch {k} at {i}')
    need(physical.any(),f'Empty physical graph {i}')
    return gate,physical,dict(n=n,physical=int(physical.sum()),periodic=int((periodic&physical).sum()),
                             self_images=int((same&periodic&physical).sum()),zero=int(zero.sum()),
                             duplicate_tuple_rows=int(np.sum(array(tab,'tuple_multiplicity')>1)),
                             origins=np.bincount(origin,minlength=4)[1:4],max_radius_fp32_error=float(np.max(abs(model-dist))),
                             max_rounding_effect=float(np.max(abs(archive-radii))))

def residual_check(i,tab,gate,physical):
    gate_edges = np.flatnonzero(gate)
    n = len(gate_edges)
    shape = (len(SEEDS),5,n)
    need(tab.num_rows==np.prod(shape),f'Residual grid gap at {i}')
    def block(key):return array(tab,key).reshape(shape)
    for key,identity in [('seed',np.array(SEEDS)[:,None,None]),('layer_id',np.arange(5)[None,:,None]),
                         ('edge_row',gate_edges[None,None,:])]:
        need(np.all(block(key)==identity),f'Residual duplicated, misordered, or missing {key} at {i}')
    delta,base,ratio,threshold = (block(k) for k in ('delta_norm','base_norm','ratio','ratio_base_threshold'))
    flag = block('ratio_valid')
    need(flag.dtype==np.bool_ and np.isfinite(delta).all() and np.isfinite(base).all()
         and (delta>=0).all() and (base>=0).all(),f'Invalid message norms or ratio flags at {i}')
    expect = np.full((len(SEEDS),5,1),np.nan)
    for s in range(len(SEEDS)):
        for l in range(5):
            positive=base[s,l][base[s,l]>0]
            if len(positive):expect[s,l,0]=0.001*float(np.median(positive))
    need(np.allclose(threshold,expect,rtol=1e-6,atol=0,equal_nan=True)
         and np.array_equal(flag,base.astype(float)>expect) and np.array_equal(np.isfinite(ratio),flag)
         and tab['ratio'].null_count==int((~flag).sum()) and tab['ratio_base_threshold'].null_count==int(np.isnan(threshold).sum()), f'Incorrect low-denominator eligibility at {i}')
    need(np.allclose(ratio[flag],delta[flag].astype(float)/base[flag],rtol=1e-12,atol=0),f'Ratio arithmetic mismatch at {i}')
    norm_error = 0.0
    for prefix, whole in [('delta',delta),('base',base)]:
        heads=np.stack([block(f'{prefix}_l2_head{h}') for h in range(4)],axis=0).astype(float)
        total=np.sqrt((heads**2).sum(0))
        need(np.isfinite(heads).all() and (heads>=0).all() and np.allclose(whole,total,rtol=2e-6,atol=2e-7),f'Head/whole norm arithmetic mismatch at {i}')
        norm_error=max(norm_error,float(np.max(abs(whole-total)/np.maximum(total,1e-6))))
        if prefix=='delta':
            for h in range(4):
                mean,maximum=block(f'delta_mean_head{h}'),block(f'delta_maxabs_head{h}')
                need(np.isfinite(mean).all() and np.isfinite(maximum).all() and (maximum>=0).all()
                     and np.all(abs(mean)<=maximum+2e-7) and np.all(maximum<=heads[h]*(1+2e-6)+2e-7)
                     and np.all(heads[h]<=maximum*np.sqrt(128)*(1+2e-6)+2e-7), f'Invalid signed mean or head max at {i}')
    return dict(rows=tab.num_rows,invalid=int((~flag).sum()),
                invalid_physical=int((~flag[...,physical[gate]]).sum()),norm_error=norm_error,
                maximum_delta=float(delta.max()),max_ratio=float(ratio[flag].max()) if flag.any() else 0)
