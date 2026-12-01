"""Read-only CPU audit for the sealed MP FE radial collection."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent.parent
FROZEN = HERE.parent / '00_frozen_evidence'
RUN = HERE / 'run_20261117T144806Z_1794926886176629347'
LAUNCH = HERE / 'launch_collect_only_20261117T144804835840Z'
sys.path.insert(0, str(HERE))
import radial_stats as rs

GEOMETRY = 'DIRECTED_EDGE_GEOMETRY.parquet'
RESIDUAL = 'EDGE_LAYER_RESIDUALS.parquet'
PASS = 'MECHANISM_STAGE1_COLLECTION_AUDIT_PASS'
INCOMPLETE = 'MECHANISM_STAGE1_COLLECTION_INCOMPLETE'
COUNT = 4239
SEEDS = rs.SEEDS
EXTRACT_SHA = '900485ef7a83f6e79825d9735e0a6725f2725e62f291ce729f91c32acb05f3b9'
LATTICE_IMAGES = np.array([(0,0,1),(0,1,0),(1,0,0),(0,1,1),(1,0,1),(1,1,0)])
STRUCTURE_TOL = dict(atol=2e-6, rtol=3e-7)


class IncompleteCollection(RuntimeError):
    pass


def need(claim, detail):
    if not claim:
        raise ValueError(detail)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 ** 22), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def marker():
    try:
        done = read_json(RUN/'COLLECTION_COMPLETE.json')
        expected = {GEOMETRY, RESIDUAL, 'RUNTIME.json', 'RADIAL_EXTRACTION_AUDIT.json', 'SOURCE_INDEX.json'}
        top_files = {p.name for p in RUN.iterdir() if p.is_file()}
        need(done['status'] == 'MECHANISM_STAGE1_COLLECTION_COMPLETE' and not done['analysis_executed']
             and not done['phase2_started'] and done['observed_materials'] == COUNT
             and tuple(done['observed_seeds']) == SEEDS and set(done['files']) == expected
             and top_files == expected | {'COLLECTION_COMPLETE.json', 'SHA256SUMS'}, 'Collection marker or directory is incomplete')
        sums = dict((name, h) for h, name in (x.split('  ',1) for x in (RUN/'SHA256SUMS').read_text().splitlines()))
        need(sums == done['files'] and sha(RUN/'SHA256SUMS') == done['sha256sums_sha256'], 'Completion marker does not seal the artifact list')
        need(all(sha(RUN/name) == h for name,h in sums.items()), 'Collected artifact digest mismatch')
    except (OSError, KeyError, ValueError) as exc:
        raise IncompleteCollection(str(exc)) from exc
    return done


def launch_evidence():
    launch = read_json(LAUNCH/'LAUNCH.json')
    initial = read_json(LAUNCH/'INITIAL_CHECK.json')
    runtime = read_json(RUN/'RUNTIME.json')
    pid = launch['pid']
    need(pid == 3412551 == initial['pid'] == runtime['gpu']['pid'], 'Launch/process IDs differ')
    need(launch['script_sha256'] == EXTRACT_SHA == initial['script_sha256'], 'Launched extractor hash differs')
    need(Path(initial['output_path']) == RUN and initial['status'] == 'MECHANISM_STAGE1_COLLECTION_LAUNCHED'
         and launch['collection_mode'] == '--collect-only' and launch['argv'][-2:] == [str(HERE/'radial_extract.py'),'--collect-only']
         and runtime['gpu']['actual_context_uuid'] == initial['gpu_uuid'] == launch['gpu_uuid'], 'Launch identity differs')
    proc = Path('/proc') / str(pid)
    try:
        raw = (proc/'stat').read_text().rsplit(')',1)[1].split()
        argv = (proc/'cmdline').read_bytes().split(b'\0')[:-1]
    except FileNotFoundError:
        identity = 'PID absent'
    else:
        import os
        btime = next(int(l.split()[1]) for l in Path('/proc/stat').read_text().splitlines() if l.startswith('btime '))
        proc_time = btime + int(raw[19]) / os.sysconf('SC_CLK_TCK')
        start = datetime.fromisoformat(launch['started_utc']).timestamp()
        if abs(proc_time-start) < 2:
            need(raw[0] == 'Z' and not argv, 'Original collection process still appears active')
            identity = 'Original PID exited (zombie)'
        else:
            identity = 'PID reused at a different start time'
    logs = {n:(LAUNCH/n).read_text(errors='strict') for n in ('stdout.log','stderr.log')}
    need(logs['stdout.log'].splitlines()[-1] == f'MECHANISM_STAGE1_COLLECTION_COMPLETE {RUN}', 'No final log line for this run')
    fatal = r'Traceback|exception|CUDA error|out of memory|No space left|I/O error|ArrowInvalid|OSError|RuntimeError|nonfinite|\bNaN\b|\bInf\b'
    need(not re.search(fatal, '\n'.join(logs.values()), re.I), 'Unresolved execution error found in stdout/stderr')
    return dict(pid=pid,pid_identity=identity,context_uuid=runtime['gpu']['actual_context_uuid'],
                final_stdout_line=logs['stdout.log'].splitlines()[-1],
                warnings=[l for s in logs.values() for l in s.splitlines() if 'warning' in l.lower()],
                hashes={n:sha(LAUNCH/n) for n in (*logs,'LAUNCH.json','INITIAL_CHECK.json')})


def sources(done):
    evidence = read_json(RUN/'RADIAL_EXTRACTION_AUDIT.json')
    index = read_json(RUN/'SOURCE_INDEX.json')
    manifest = read_json(FROZEN/'SOURCE_MANIFEST.json')
    acceptance = read_json(FROZEN/'FREEZE_ACCEPTANCE.json')
    need(index['stage0'] == str(FROZEN) and index['generated_files'] == {k:v for k,v in done['files'].items() if k!='SOURCE_INDEX.json'}, 'Source index is for another run')
    need(acceptance['status'] == 'MECHANISM_STAGE0_FREEZE_PASS' and acceptance['structure_binding'] == 'PASS'
         and acceptance['unique_materials'] == COUNT and tuple(acceptance['eligible_paired_seeds']) == SEEDS
         and acceptance['paired_rows'] == COUNT*len(SEEDS), 'Frozen MP FE identity mismatch')
    need(all(sha(FROZEN/n)==h for n,h in index['stage0_files'].items()), 'Stage-0 frozen digest mismatch')
    subprocess.run([sys.executable, str(FROZEN.parent/'freeze_stage0.py'), '--verify'], check=True)
    for n,h in index['extraction_scripts'].items():
        need(sha(HERE/n) == h, f'Source identity drift: {n}')
    need(index['extraction_scripts']['radial_extract.py'] == EXTRACT_SHA, 'Extractor source does not match launch')
    for label, asset in evidence['source_files'].items():
        need(sha(asset['path']) == asset['sha256'], 'Source evidence hash mismatch: '+label)
    for path,h in evidence['science_source_hashes'].items():
        need(sha(path) == h, 'Frozen scientific source changed: '+path)
    preflight = read_json(evidence['source_files']['preflight']['path'])
    need(preflight['status'] == 'MECHANISM_STAGE1_CPU_PREFLIGHT_PASS' and not preflight['cuda_initialized']
         and preflight['standalone_scripts_sha256'] == index['extraction_scripts'], 'CPU preflight does not match collection')
    models = {m['seed']:m for m in manifest['checkpoint_models'] if m['tag'] in {f'FE_DR_seed{s}' for s in SEEDS}}
    model_index = {m['tag']:m for m in read_csv(FROZEN/'CHECKPOINT_SHA256.csv')}
    checks = {}
    for p in preflight['seeds']:
        seed = p['seed']; m = models[seed]; c = index['checkpoints'][str(seed)]
        receipt = read_json(m['receipt_path'])
        ref = model_index[m['tag']]
        need(m['architecture'] == 'A2-Dense-Radial-Control' and m['parameters'] == 3026881
             and m['epoch'] == receipt['epoch'] == int(ref['epoch']) == 500
             and m['global_step'] == int(ref['global_step']) == 937500 and m['selection'] == ref['selection'] == 'FINAL_EPOCH500'
             and Path(m['checkpoint_path']).name == 'last.pt' and receipt['sha256'] == p['checkpoint_sha256'] == m['checkpoint_sha256']
             and all(c[k] == m[k] == ref[k] for k in ('checkpoint_path','checkpoint_sha256','config_sha256'))
             and sha(m['checkpoint_path']) == c['checkpoint_sha256'], f'Checkpoint identity mismatch for Seed {seed}')
        need(p['layers_observed'] == 5 and p['max_abs_hook_prediction_difference'] == 0
             and p['finite'] and p['hook_did_not_modify_weights'] and p['eval_all_modules']
             and p['before_after_weight_hash'] == evidence['weights_preserved'][str(seed)], f'Runtime state differs from CPU acceptance for Seed {seed}')
        checks[str(seed)] = dict(**c, epoch=500,global_step=937500,parameters=m['parameters'],
                                  receipt=m['receipt_path'],receipt_sha256=m['receipt_sha256'])
    need(set(checks) == set(index['checkpoints']) == {str(s) for s in SEEDS}, 'Checkpoint seed set differs')
    need(evidence['status'] == 'FORMAL_RADIAL_EXTRACTION_COMPLETE' and evidence['execution_mode'] == 'collection_only'
         and not evidence['analysis_executed'] and tuple(evidence['observed_seeds']) == SEEDS
         and evidence['observed_materials'] == COUNT, 'Extraction audit status differs')
    semantics = (HERE/'DR_TENSOR_SEMANTICS.md').read_text(encoding='utf-8')
    need(all(q in semantics for q in ('GeometryConv.message','index_add(0, selected, residual)','origin==1','Å','512')),
         'Residual semantics do not match sealed operator/support')
    return evidence, manifest, acceptance, checks


def records_and_pairs(manifest):
    rows = read_csv(FROZEN/'MP_FE_TEST_STRUCTURES.csv')
    pairs = read_csv(FROZEN/'MP_FE_PAIRED_PREDICTIONS.csv')
    signatures = [p for p in manifest['sources'] if p.endswith('/batch_20261105_182955_857701/data/FE_test.jsonl')]
    need(len(signatures)==1 and len(rows)==COUNT, 'Structure source ambiguous')
    with Path(signatures[0]).open(encoding='utf-8') as stream:
        originals = [json.loads(line) for line in stream]
    need(len(originals)==COUNT and len({x['material_id'] for x in rows})==COUNT, 'Frozen structure grid mismatch')
    # Use the same canonical digest convention as the stage-0 source seal.
    sys.path.insert(0, str(FROZEN.parent))
    from freeze_stage0 import digest
    for i,(m,o) in enumerate(zip(rows,originals,strict=True)):
        need((i,m['material_id'],int(m['archive_raw_pos']),float(m['y_true']),m['structure_sha256']) ==
             (int(m['test_index']),o['id'],o['raw_pos'],o['target'],digest(o['atoms'])), f'Frozen raw structure mismatch at {i}')
    paired = {}
    max_diff = 0.0
    for r in pairs:
        i,s = int(r['test_index']),int(r['seed'])
        need(s in SEEDS and 0<=i<COUNT and (s,i) not in paired, 'Unexpected or duplicated paired prediction')
        m = rows[i]
        need(all(r[k]==m[k] for k in ('material_id','archive_raw_pos','structure_sha256','y_true','exact_train_test_overlap')), 'Prediction/structure identity mismatch')
        y,ym,yd,aem,aed,imp = (float(r[k]) for k in ('y_true','y_matformer','y_dr','ae_matformer','ae_dr','improvement'))
        values = np.array([y,ym,yd,aem,aed,imp])
        need(np.isfinite(values).all(), 'Nonfinite paired performance data')
        err = max(abs(abs(y-ym)-aem),abs(abs(y-yd)-aed),abs((abs(y-ym)-abs(y-yd))-imp))
        max_diff = max(max_diff,err)
        paired[s,i] = r
    need(len(paired)==COUNT*len(SEEDS) and max_diff<=1e-12, 'Frozen improvement arithmetic differs')
    return rows, originals, paired, max_diff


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


def audit(out):
    done=marker()
    launch=launch_evidence()
    evidence,manifest,acceptance,checkpoints=sources(done)
    structures,original,paired,imp_error=records_and_pairs(manifest)
    coverage=[]
    totals=Counter()
    origins=np.zeros(3,dtype=np.int64)
    maxima=Counter()
    with pq.ParquetFile(RUN/GEOMETRY) as gf, pq.ParquetFile(RUN/RESIDUAL) as rf:
        for f,kind,name in ((gf,'geometry',GEOMETRY),(rf,'residual',RESIDUAL)):
            saved=evidence['persisted_tables'][name]
            need(f.schema_arrow.equals(rs.parquet_schema(kind)) and f.metadata.num_rows==saved['rows']
                 and f.num_row_groups==saved['row_groups'], f'Parquet footer/schema differs for {name}')
        schemas={n:[(f.name,str(f.type)) for f in p.schema_arrow] for n,p in ((GEOMETRY,gf),(RESIDUAL,rf))}
        for count,((i,g),(j,r)) in enumerate(zip(groups(gf),groups(rf),strict=True)):
            need(i==j==count and count<COUNT, f'Coverage index gap at {count}')
            gate,physical,geo=geometry_check(i,g,structures[i],original[i]['atoms'])
            recheck=residual_check(i,r,gate,physical)
            totals.update({k:geo[k] for k in ('n','physical','periodic','self_images','zero','duplicate_tuple_rows')})
            totals.update({k:recheck[k] for k in ('rows','invalid','invalid_physical')})
            origins+=geo['origins']
            for k in ('max_radius_fp32_error','max_rounding_effect'):maxima[k]=max(maxima[k],geo[k])
            for k in ('norm_error','maximum_delta','max_ratio'):maxima[k]=max(maxima[k],recheck[k])
            coverage.append(dict(test_index=i,material_id=structures[i]['material_id'],structure_sha256=structures[i]['structure_sha256'],
                                 geometry_rows=geo['n'],gated_edges=int(gate.sum()),physical_edges=geo['physical'],
                                 seed_count=len(SEEDS),layers_per_seed=5,residual_rows=recheck['rows']))
            if (i+1)%1000==0:print(f'Audited {i+1}/{COUNT} crystals',flush=True)
    need(len(coverage)==COUNT and totals['n']==evidence['observed_edges'] and totals['rows']==evidence['residual_rows']
         and origins.sum()==totals['n'] and int(origins[0])==evidence['model_gate_edges']
         and dict(zip(('1','2','3'),map(int,origins)))==evidence['origins']
         and all(evidence['residual_rows_by_seed'][str(s)]==int(origins[0])*5 for s in SEEDS), 'Audited coverage differs from runtime seal')
    rs.write_rows(out/'COLLECTION_COVERAGE_BY_CRYSTAL.csv',coverage)
    report=dict(status=PASS,collection_path=str(RUN),completion_sha256=sha(RUN/'COLLECTION_COMPLETE.json'),
                source_file_sha256=done['files'],stage0_manifest_sha256=acceptance['source_manifest_sha256'],
                launch=launch,checkpoints=checkpoints,source_hashes={'radial_extract.py':EXTRACT_SHA,'radial_stats.py':sha(HERE/'radial_stats.py'),
                    'DR_TENSOR_SEMANTICS.md':sha(HERE/'DR_TENSOR_SEMANTICS.md')},
                model='A2-Dense-Radial-Control',dataset='MP Formation Energy',seeds=list(SEEDS),crystals=COUNT,layers=list(range(5)),
                observed_seed_crystal_pairs=len(paired),observed_seed_crystal_layer_units=len(paired)*5,
                every_layer_key_matches_model_gate=True,ordered_geometry_keys_unique=True,
                parquet=evidence['persisted_tables'],schemas=schemas,residual_rows_by_seed=evidence['residual_rows_by_seed'],
                geometry_origins={k:int(v) for k,v in zip(('pure_knn','lattice_only','mixed'),origins)},
                scanned=totals,maximum_errors_and_values=maxima,improvement_max_recomputation_error=imp_error,
                overlaps_retained=acceptance['repeat_structure_groups'],legacy_dr123=acceptance['legacy_format_verified']==1,
                prediction_invariance=dict(cpu_real_materials=6,cpu_seed_count=3,cpu_max_prediction_delta=0.0,
                    gpu_first_crystal_all_seeds_guard_passed_by_completed_control_flow=True,
                    gpu_threshold_atol=2e-5,gpu_threshold_rtol=2e-5,gpu_per_seed_numeric_deltas_persisted=False,
                    all_material_prediction_deltas_persisted=False),new_model_inference_executed=False)
    write_json(out/'RADIAL_COLLECTION_FINAL_AUDIT.json',report)
    with (out/'RADIAL_COLLECTION_FINAL_AUDIT.md').open('x',encoding='utf-8') as stream:
        stream.write(f'''# MP FE radial collection audit\n\n**{PASS}**\n\n{COUNT:,} ordered crystals produced {len(paired):,} seed–crystal pairs and {len(paired)*5:,} complete seed–crystal–layer units. Every residual key matched the frozen graph gate. The full scan checked {totals['n']:,} directed geometry rows and {totals['rows']:,} residual rows. Primary geometry covers {totals['physical']:,} directed physical rows. Atom indices and integer periodic offsets reproduced stored distances from frozen structures. Source origin counts and all Parquet schemas, SHA256s and checkpoints matched the sealed run.\n\nThe original process status was {launch['pid_identity']}. The stdout completion line binds to this directory. The recorded CGCNN lookup-table fallback warnings and tensor-construction efficiency warning did not abort collection.\n\nThe CPU validation recorded zero observable prediction change. The frozen extraction code applies the instrumented versus plain prediction guard to the first crystal for each seed. Completion establishes that the guards passed. Exact GPU deltas and paired hook predictions across all 4,239 crystals were not persisted. No inference was repeated.\n\nPhysical selection uses pure kNN origin, positive graph distance and excludes zero-image self edges. Periodic images and repeated directed rows follow the model graph. Ratio nulls reconcile to the recorded relative denominator floor. Head and total norms agree to float32 tolerance. See [the row audit](RADIAL_COLLECTION_FINAL_AUDIT.json) and [the material coverage ledger](COLLECTION_COVERAGE_BY_CRYSTAL.csv).\n\nRun source `{RUN}`.\n''')
    return report


if __name__ == '__main__':
    out=Path(__file__).resolve().parent
    try:
        print(audit(out)['status'],flush=True)
    except Exception as e:
        status=INCOMPLETE if isinstance(e,IncompleteCollection) else 'MECHANISM_STAGE1_COLLECTION_AUDIT_FAIL'
        write_json(out/'RADIAL_COLLECTION_FINAL_AUDIT.json',dict(status=status,detail=str(e),collection_path=str(RUN)))
        (out/'RADIAL_COLLECTION_FINAL_AUDIT.md').write_text(f'# MP FE radial collection audit\n\n**{status}**\n\n{e}\n',encoding='utf-8')
        raise
