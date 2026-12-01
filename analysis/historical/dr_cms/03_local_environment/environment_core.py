"""Frozen-structure coordination extraction, isolated CPU dependencies, resumable shards."""
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
DEPS=HERE/'python_dependencies'
sys.path.insert(0,str(DEPS))
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
S1=HERE.parent/'01_radial_distance/analysis_20261117T150209375289Z'
S2=HERE.parent/'02_layer_response'
sys.path.insert(0,str(S1))
import audit_radial_collection as ac
import numpy as np
import pandas as pd
from collections import Counter,defaultdict
import hashlib
import inspect
import importlib.metadata as md
import json
import time
import warnings
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Structure,Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

PARAMS=dict(weighted_cn=False,cation_anion=False,distance_cutoffs=(.5,1),x_diff_weight=3.0,
            porous_adjustment=True,search_cutoff=7,fingerprint_length=None)
CN_EDGES=[0,2,4,6,8,12,float('inf')]
BOOT=999
BOOT_SEED=20261118
WORKERS=6


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def write(name,value):ac.write_json(HERE/name,value)


def structure(row):
    a=row['atoms']
    return Structure(a['lattice_mat'],a['elements'],a['coords'],coords_are_cartesian=a.get('cartesian',False),
                     to_unit_cell=False,validate_proximity=False)


def frozen_inputs():
    for d in (S1,S2):
        for line in (d/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1)
            ac.need(ac.sha(d/n)==h,'Prior-stage file changed: '+str(d/n))
    a1=ac.read_json(S1/'MECHANISM_01_FINAL_ACCEPTANCE.json');a2=ac.read_json(S2/'MECHANISM_02_FINAL_ACCEPTANCE.json')
    ac.need(a1['status']=='MECHANISM_STAGE1_FINAL_PASS' and a2['status']=='MECHANISM_STAGE2_FINAL_PASS'
            and a2['seed_crystal_layer_units']==63585 and a2['raw_residual_rows']==24664470,'Prerequisite acceptance mismatch')
    done=ac.marker();audit,manifest,acceptance,checkpoints=ac.sources(done)
    records,originals,pairs,error=ac.records_and_pairs(manifest)
    return records,originals,pairs,dict(status='ENVIRONMENT_SOURCE_AUDIT_PASS',
        stage0_status=acceptance['status'],stage1_status=a1['status'],stage2_status=a2['status'],
        source_seals={str(d/'SHA256SUMS'):ac.sha(d/'SHA256SUMS') for d in (S1,S2)},
        stage0_manifest_sha256=acceptance['source_manifest_sha256'],collection_complete_sha256=ac.sha(ac.RUN/'COLLECTION_COMPLETE.json'),
        checkpoints=checkpoints,crystals=4239,paired_observations=12717,layer_units=63585,residual_rows=24664470,
        seeds=[123,42,2025],overlaps_retained=3,failed_matformer3407_preserved=True,dr3407_in_pairs=False,
        structure_prediction_binding='Material ID + test_index + raw_pos + structure_sha256 + y_true, all rows verified',
        original_test_structures_path=next(p for p in manifest['sources'] if p.endswith('/batch_20261105_182955_857701/data/FE_test.jsonl')),
        local_environment_source=inspect.getfile(CrystalNN),local_environment_source_sha256=ac.sha(inspect.getfile(CrystalNN)))


def method():
    source=Path(inspect.getfile(CrystalNN))
    return dict(method='pymatgen.analysis.local_env.CrystalNN',version=md.version('pymatgen'),parameters=PARAMS,
        atomic_sites='Original site ordering, raw lattice/coordinates, full periodicity, no standardization or oxidation assignment',
        integer_cn='CN with maximum cn_weights probability; get_nn_info(weighted_cn=False) returns these neighbors with weight 1',
        effective_cn='Sum of CN times its probability; sum of integrated neighbor inclusion probabilities',
        selected_weights='1 for neighbors in maximum-probability set, 0 otherwise',
        probability_neighbor_weights='Sum of probabilities of coordination sets containing the neighbor image',
        radius_policy='CrystalNN default covalent/atomic fallback because frozen structures carry no oxidation states',
        distances='Independent raw-lattice Euclidean lengths of fractional periodic displacements, Å',
        nearest='Periodic neighbor search at 7,14,28,56,112 Å until each site has a positive-distance neighbor',
        symmetry=dict(method='SpacegroupAnalyzer',symprec=.01,angle_tolerance=5,changes_to_source=False),
        failure='Record per-atom exception and partial-crystal coverage; never substitute kNN degree for CN',
        groups=dict(cn_mean_boundaries=[0,2,4,6,8,12,'infinity'],atom_cn_boundaries=[0,2,4,6,8,12,'infinity'],
                    density_g_cm3=[0,2,5,10,'infinity'],short_distance_angstrom=1.5,
                    composition=['has_H','has_B','has_C','has_N','has_O','element_count_1','element_count_2','element_count_3plus']),
        statistical_unit='Unique crystal, with atoms nested inside crystal and all three seed rows carried together',
        bootstrap=dict(replicates=BOOT,seed=BOOT_SEED,interval='95% percentile',multiple_comparisons='Exploratory pointwise intervals, no significance testing'),
        controls=['atom_count','density_g_cm3','mean_atomic_number','element_count','physical_edge_count','hydrogen_fraction'],
        source_sha256=ac.sha(source))


def nn_key(entry):
    image=np.asarray(entry['image'])
    ac.need(np.allclose(image,np.rint(image),atol=1e-9),'Noninteger neighbor image')
    return int(entry['site_index']),tuple(map(int,np.rint(image)))


def stats(values,prefix):
    a=np.asarray(values,dtype=float)
    if not len(a):return {prefix+k:None for k in ('mean','std','cv')}
    mean=float(a.mean());sd=float(a.std(ddof=0))
    return {prefix+'mean':mean,prefix+'std':sd,prefix+'cv':sd/mean if mean>0 else None}


def coordination(row,meta):
    s=structure(row);n=len(s);nn=CrystalNN(**PARAMS)
    # Minimum periodic contact lengths are independent of CrystalNN's selected neighbors.
    for radius in (7,14,28,56,112):
        centers,neighbors,images,distances=s.get_neighbor_list(radius,exclude_self=True)
        minimum=np.full(n,np.inf)
        valid=distances>1e-8
        np.minimum.at(minimum,centers[valid],distances[valid])
        if np.isfinite(minimum).all():break
    ac.need(np.isfinite(minimum).all(),'Periodic nearest-neighbor search did not cover every atom')
    atoms=[];bonds=[];counts=Counter();failures=[]
    for i in range(n):
        atom_bonds=[]
        base=dict(material_id=row['id'],test_index=int(meta['test_index']),structure_sha256=meta['structure_sha256'],
                  atom_index=i,element=s[i].specie.symbol,nearest_distance_angstrom=float(minimum[i]))
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                data=nn.get_nn_data(s,i)
            counts.update(str(w.message) for w in caught)
            probabilities={int(k):float(v) for k,v in data.cn_weights.items()}
            ac.need(abs(sum(probabilities.values())-1)<1e-8,'CN probabilities do not sum to 1')
            cn=max(probabilities,key=probabilities.get)
            chosen={nn_key(e) for e in data.cn_nninfo[cn]}
            expected=sum(k*v for k,v in probabilities.items())
            probability=defaultdict(float)
            for k,entries in data.cn_nninfo.items():
                for e in entries:probability[nn_key(e)]+=probabilities[k]
            distances=[];elements=[];image_info=[]
            for e in data.all_nninfo:
                j,image=nn_key(e);shift=np.array(image,dtype=int)
                vector=(s[j].frac_coords+shift-s[i].frac_coords) @ s.lattice.matrix
                distance=float(np.linalg.norm(vector))
                ac.need(distance>0 and np.isfinite(distance) and np.allclose(vector,e['site'].coords-s[i].coords,atol=1e-7),
                        'Periodic coordination geometry mismatch')
                selected=(j,image) in chosen
                if selected:
                    distances.append(distance);elements.append(s[j].specie.symbol);image_info.append([j,*image])
                atom_bonds.append(dict(**{k:base[k] for k in ('material_id','test_index','structure_sha256')},center_atom=i,neighbor_atom=j,
                    center_element=base['element'],neighbor_element=s[j].specie.symbol,shift_a=image[0],shift_b=image[1],shift_c=image[2],
                    distance_angstrom=distance,selected=selected,selected_weight=float(selected),
                    probability_weight=float(probability[j,image]),internal_distance_chemical_weight=float(e['weight'])))
            ac.need(len(distances)==cn and abs(sum(probability.values())-expected)<1e-8,'CN/weight count mismatch')
            atoms.append(dict(**base,status='OK' if cn>0 else 'OK_ZERO_CN',cn_integer=cn,cn_expected=expected,
                cn_probabilities=json.dumps(probabilities,sort_keys=True),neighbor_elements=json.dumps(elements),
                neighbor_images=json.dumps(image_info),**stats(distances,'bond_length_')))
            bonds.extend(atom_bonds)
        except Exception as e:
            failures.append(dict(atom_index=i,error=repr(e)))
            atoms.append(dict(**base,status='FAILED',cn_integer=None,cn_expected=None,cn_probabilities=None,
                neighbor_elements=None,neighbor_images=None,bond_length_mean=None,bond_length_std=None,bond_length_cv=None))
    symbols=[x.specie.symbol for x in s];population=Counter(symbols)
    good=[a for a in atoms if a['cn_integer'] is not None]
    cn=np.array([a['cn_integer'] for a in good],dtype=float)
    wc=np.array([a['cn_expected'] for a in good],dtype=float)
    probs=np.array(list(Counter(cn).values()),dtype=float)/len(cn) if len(cn) else np.array([])
    all_lengths=[b['distance_angstrom'] for b in bonds if b['selected']]
    atom_cv=[a['bond_length_cv'] for a in good if a['bond_length_cv'] is not None]
    symmetry_error=None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            symmetry=SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5)
            sg=int(symmetry.get_space_group_number());system=symmetry.get_crystal_system()
        counts.update(str(w.message) for w in caught)
    except Exception as e:sg=None;system='UNKNOWN';symmetry_error=repr(e)
    # Count all true periodic contacts within 1.5 Å independent of the model graph.
    centers,neighbors,images,lengths=s.get_neighbor_list(1.5,exclude_self=True)
    short_valid=(lengths>1e-8)&(lengths<1.5)
    short_contacts=int(short_valid.sum())
    selected_total=sum(b['selected'] for b in bonds)
    selected_short=sum(b['selected'] and b['distance_angstrom']<1.5 for b in bonds)
    crystal=dict(material_id=row['id'],test_index=int(meta['test_index']),structure_sha256=meta['structure_sha256'],
        status='OK' if len(good)==n else 'PARTIAL' if good else 'FAILED',atom_count=n,valid_atoms=len(good),coverage=len(good)/n,
        formula=s.composition.reduced_formula,elements=json.dumps(dict(sorted(population.items()))),element_count=len(population),
        volume_angstrom3=float(s.volume),density_g_cm3=float(s.density),mean_atomic_number=float(np.mean([x.specie.Z for x in s])),
        hydrogen_fraction=population.get('H',0)/n,cn_mean=float(cn.mean()) if len(cn) else None,
        cn_std=float(cn.std(ddof=0)) if len(cn) else None,cn_expected_mean=float(wc.mean()) if len(wc) else None,
        cn_entropy=float(-np.sum(probs*np.log(probs))) if len(probs) else None,cn_distribution=json.dumps(dict(Counter(map(int,cn))),sort_keys=True),
        nearest_mean=float(minimum.mean()),nearest_min=float(minimum.min()),
        **stats(all_lengths,'bond_'),local_bond_cv_mean=float(np.mean(atom_cv)) if atom_cv else None,
        true_short_contact_directed_count=short_contacts,true_short_atom_fraction=len(np.unique(centers[short_valid]))/n,
        selected_neighbor_directed_count=int(selected_total),selected_short_directed_count=int(selected_short),
        selected_short_fraction=selected_short/selected_total if selected_total else None,
        crystal_system=system,space_group_number=sg,symmetry_error=symmetry_error)
    return dict(identity=dict(test_index=crystal['test_index'],material_id=row['id'],structure_sha256=meta['structure_sha256']),
                method_sha256=digest(method()),crystal=crystal,atoms=atoms,neighbors=bonds,warnings=dict(counts),failures=failures)


def worker(payload):
    row,meta=payload;i=int(meta['test_index']);path=HERE/'structure_shards'/f'{i:04d}.json'
    if path.exists():
        value=ac.read_json(path)
        ac.need(value['identity']==dict(test_index=i,material_id=row['id'],structure_sha256=meta['structure_sha256'])
                and value['method_sha256']==digest(method()),'Resume shard identity mismatch')
        return i,value['crystal']['status']
    try:value=coordination(row,meta)
    except Exception as e:
        value=dict(identity=dict(test_index=i,material_id=row['id'],structure_sha256=meta['structure_sha256']),
                   method_sha256=digest(method()),crystal=dict(test_index=i,material_id=row['id'],structure_sha256=meta['structure_sha256'],
                       status='FAILED',atom_count=len(row['atoms']['elements']),valid_atoms=0,coverage=0),
                   atoms=[],neighbors=[],warnings={},failures=[dict(error=repr(e))])
    pending=path.with_suffix(f'.{os.getpid()}.{time.time_ns()}.pending')
    with pending.open('x',encoding='utf-8') as f:
        f.write(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    os.link(pending,path);pending.unlink()
    return i,value['crystal']['status']


def parse_inputs():
    source=ac.read_json(HERE/'ENVIRONMENT_SOURCE_AUDIT.json')
    manifest=ac.read_json(ac.FROZEN/'SOURCE_MANIFEST.json')
    return ac.records_and_pairs(manifest)


def check():
    records,originals,pairs,report=frozen_inputs()
    write('ENVIRONMENT_SOURCE_AUDIT.json',report)
    definition=method()
    write('COORDINATION_METHOD.json',definition)
    (HERE/'structure_shards').mkdir(exist_ok=True)
    sample=[0,12,216,251,893,1553]
    details=[]
    for i in sample:
        result=coordination(originals[i],records[i]);s=structure(originals[i]);nn=CrystalNN(**PARAMS)
        ac.need(result['crystal']['coverage']==1,'CPU sample coordination incomplete')
        for a in result['atoms']:
            j=a['atom_index']
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');expected=nn.get_nn_info(s,j)
            ac.need(len(expected)==a['cn_integer'],'Integer CN disagrees with official get_nn_info')
            expected_keys={nn_key(x) for x in expected}
            keys={(b['neighbor_atom'],(b['shift_a'],b['shift_b'],b['shift_c'])) for b in result['neighbors'] if b['center_atom']==j and b['selected']}
            ac.need(expected_keys==keys,'Selected periodic image differs from CrystalNN')
        # Translate all fractional coordinates by a full lattice vector and retain site ordering.
        translated=json.loads(json.dumps(originals[i]))
        a=translated['atoms']
        shift=np.array([1,-1,1])
        a['coords']=(np.asarray(a['coords'])+(shift @ np.asarray(a['lattice_mat']) if a.get('cartesian',False) else shift)).tolist()
        t=coordination(translated,records[i])
        ac.need([a['cn_integer'] for a in t['atoms']]==[a['cn_integer'] for a in result['atoms']]
                and np.allclose([a['nearest_distance_angstrom'] for a in t['atoms']],[a['nearest_distance_angstrom'] for a in result['atoms']],atol=1e-7),
                'Periodic translation changed CN or nearest length')
        details.append(dict(test_index=i,material_id=records[i]['material_id'],atoms=len(s),coverage=result['crystal']['coverage'],
                            cn_distribution=result['crystal']['cn_distribution'],warning_counts=result['warnings']))
    write('COORDINATION_CPU_PREFLIGHT.json',dict(status='COORDINATION_CPU_PREFLIGHT_PASS',samples=details,
        integer_cn_matches_official=True,neighbor_images_verified=True,translation_invariant=True,
        no_models_imported='torch' not in sys.modules,method_sha256=digest(definition),
        source_sha256={q.name:ac.sha(q) for q in HERE.glob('*.py')}))
    print('COORDINATION_CPU_PREFLIGHT_PASS',flush=True)


def run():
    from concurrent.futures import ProcessPoolExecutor,as_completed
    import multiprocessing as mp
    pre=ac.read_json(HERE/'COORDINATION_CPU_PREFLIGHT.json')
    ac.need(pre['status']=='COORDINATION_CPU_PREFLIGHT_PASS' and pre['method_sha256']==digest(method()),'CPU method preflight missing/stale')
    ac.need(pre['source_sha256']['environment_core.py']==ac.sha(HERE/'environment_core.py'),'Core changed after check')
    records,originals,_,_=parse_inputs()
    count=Counter()
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context('spawn')) as pool:
        jobs=[pool.submit(worker,(o,m)) for o,m in zip(originals,records,strict=True)]
        for j,f in enumerate(as_completed(jobs),1):
            i,status=f.result();count[status]+=1
            if j%100==0:print('Structures',j,'/4239',dict(count),flush=True)
    write('STRUCTURE_EXTRACTION_COMPLETE.json',dict(crystals=4239,status_counts=dict(count),method_sha256=digest(method()),
        shard_sha256={p.name:ac.sha(p) for p in sorted((HERE/'structure_shards').glob('*.json'))}))
    print('CPU_STRUCTURE_EXTRACTION_COMPLETE',dict(count),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true');g.add_argument('--extract',action='store_true')
    args=p.parse_args();check() if args.check else run()
