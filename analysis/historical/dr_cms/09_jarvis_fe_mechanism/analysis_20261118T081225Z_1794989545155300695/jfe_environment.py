"""Frozen <=384 geometry-stratified CrystalNN analysis; CPU only, existing dependencies."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1'))
sys.path.insert(0,str(ROOT/'03_local_environment/python_dependencies'))
import json,csv,ast,types,inspect,hashlib,warnings,time,zipfile,datetime,importlib.metadata as md
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Structure,Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(x,msg):
 if not x:raise ValueError(msg)
ac=types.SimpleNamespace(need=need,sha=sha)
PARAMS=dict(weighted_cn=False,cation_anion=False,distance_cutoffs=(.5,1),x_diff_weight=3.0,porous_adjustment=True,search_cutoff=7,fingerprint_length=None)
BOOT=999;BOOT_SEED=20261118
src=ROOT/'03_local_environment/environment_core.py';text=src.read_text();tree=ast.parse(text)
names=['digest','structure','method','nn_key','stats','coordination']
nodes=[next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name==name)for name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),globals())
def task(payload):
 row,meta=payload
 try:return coordination(row,meta)
 except Exception as exc:return dict(identity=dict(test_index=int(meta['test_index']),material_id=row['id'],structure_sha256=meta['structure_sha256']),
   crystal=dict(test_index=int(meta['test_index']),material_id=row['id'],structure_sha256=meta['structure_sha256'],status='FAILED',atom_count=len(row['atoms']['elements']),coverage=0,valid_atoms=0),
   atoms=[],neighbors=[],warnings={},failures=[dict(error=repr(exc))])
def main():
 out=Path(sys.argv[1]);need(json.loads((out/'JARVIS_FE_COLLECTION_FINAL_AUDIT.json').read_text())['status']=='JARVIS_FE_COLLECTION_FINAL_AUDIT_PASS','Collection gate')
 sample=list(csv.DictReader((out/'ENVIRONMENT_SAMPLE_FROZEN.csv').open()));freeze=json.loads((out/'ENVIRONMENT_SAMPLE_FREEZE.json').read_text())
 need(sha(out/'ENVIRONMENT_SAMPLE_FROZEN.csv')==freeze['sample_csv_sha256']and len(sample)<=384,'Sample freeze mismatch')
 need(md.version('pymatgen')=='2024.11.13','Wrong CrystalNN version')
 settings=method();reference=json.loads((ROOT/'03_local_environment/COORDINATION_METHOD.json').read_text());need(digest(settings)==digest(reference),'MP CrystalNN method/source/parameters differ')
 work=out/'environment';work.mkdir(exist_ok=False);(work/'structure_shards').mkdir()
 with(work/'METHOD_AND_ACCEPTANCE_RULES.json').open('x')as f:json.dump(dict(method=settings,helper_source=str(src),helper_source_sha256=sha(src),
  AST_definitions={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()for n in nodes},
  sample_count=len(sample),sample_sha256=sha(out/'ENVIRONMENT_SAMPLE_FROZEN.csv'),primary_success='Complete crystals only; technical acceptance needs>=90% complete crystals and >=20 usable sampled materials. All failures preserved; no claim full5572 population CrystalNN.',
  response_independent_sampling=True,CrystalNN_maximum384=True,workers=4),f,indent=2)
 bind=json.loads((ROOT/'09_jarvis_fe_mechanism/00_source_audit/INPUT_BINDINGS.json').read_text())
 with zipfile.ZipFile(bind['archive'])as z:raw=json.loads(z.read(bind['archive_member']))
 payload=[(dict(id=v['material_id'],atoms=raw[int(v['archive_raw_pos'])]['atoms']),v)for v in sample]
 start=time.monotonic();results={}
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
  futures={pool.submit(task,x):int(x[1]['test_index'])for x in payload}
  for future in as_completed(futures):
   i=futures[future];value=future.result();results[i]=value
   with(work/'structure_shards'/f'{i:04d}.json').open('x')as f:json.dump(value,f,ensure_ascii=False,allow_nan=False)
   if len(results)%32==0:print('CRYSTALNN',len(results),'/',len(sample),flush=True)
 crystals=[];atoms=[];neighbors=[];warns=Counter();failure=[]
 for v in sample:
  value=results[int(v['test_index'])];c=dict(value['crystal']);c.update(stratum=v['stratum'],N_h=int(v['N_h']),n_h=int(v['n_h']),inclusion_weight=float(v['inclusion_weight']),has_short=v['has_short']=='True')
  crystals.append(c);atoms.extend(value['atoms']);neighbors.extend(value['neighbors']);warns.update(value['warnings'])
  if value['failures']:failure.append(dict(test_index=int(v['test_index']),material_id=v['material_id'],failures=value['failures']))
 pd.DataFrame(crystals).to_csv(out/'JARVIS_FE_ENVIRONMENT_FEATURES.csv',index=False,mode='x')
 pq.write_table(pa.Table.from_pylist(atoms),work/'ATOM_ENVIRONMENT_FEATURES.parquet',compression='zstd')
 pq.write_table(pa.Table.from_pylist(neighbors),work/'COORDINATION_NEIGHBORS.parquet',compression='zstd')
 # Verify every matching model-edge/candidate-neighbor periodic key and raw-lattice distance.
 selected_indices=set(results)
 run=Path(json.loads((out/'ANALYSIS_BINDINGS.json').read_text())['run'])
 g=pq.read_table(run/'DIRECTED_EDGE_GEOMETRY.parquet').to_pandas();g=g[g.test_index.isin(selected_indices)&g.physical_analysis]
 mapping={};selected_mapping={}
 for v in neighbors:
  key=(v['test_index'],v['center_atom'],v['neighbor_atom'],v['shift_a'],v['shift_b'],v['shift_c'])
  mapping[key]=v['distance_angstrom'];selected_mapping[key]=v['selected']
 matched=selected=0;maxdiff=0.
 for v in g.itertuples(index=False):
  key=(v.test_index,v.dst_atom,v.src_atom,-v.shift_a,-v.shift_b,-v.shift_c)
  if key in mapping:
   diff=abs(v.r_archive_angstrom-mapping[key]);need(diff<1e-7,'Periodic atom/CN model-edge mapping differs');maxdiff=max(maxdiff,diff);matched+=1;selected+=selected_mapping[key]
 complete=sum(v['status']=='OK'for v in crystals);valid_atoms=sum(v['valid_atoms']for v in crystals);total_atoms=sum(v['atom_count']for v in crystals)
 status='JARVIS_FE_ENVIRONMENT_ANALYSIS_PASS'if complete>=.9*len(sample)and complete>=20 else'INCONCLUSIVE'
 report=dict(status=status,selected_crystals=len(sample),complete_crystals=complete,partial_or_failed=len(sample)-complete,valid_atoms=valid_atoms,total_atoms=total_atoms,
  version=md.version('pymatgen'),parameters=PARAMS,method_identical_to_MP=True,sample_sha256=sha(out/'ENVIRONMENT_SAMPLE_FROZEN.csv'),failures=failure,
  warning_counts=dict(warns),CPU_only=True,CUDA_initialized=False,elapsed_seconds=time.monotonic()-start,
  model_physical_edges_in_sample=len(g),CN_candidate_edge_matches=matched,CN_selected_edge_matches=int(selected),maximum_raw_lattice_distance_mismatch=maxdiff,
  mapping='Receiving atom center=(dst,src,-image); retains each model directed row and image. Unmatched edges not falsely called CN neighbors.',
  population_claim='Only prespecified sampled crystals; no full5572 CrystalNN claim. Weighted summaries use original N_h/n_h; failures not assumed random.')
 with(out/'ENVIRONMENT_EXTRACTION_ACCEPTANCE.json').open('x')as f:json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
 print(status,json.dumps({k:report[k]for k in ['selected_crystals','complete_crystals','total_atoms','valid_atoms','elapsed_seconds']}),flush=True)
if __name__=='__main__':main()
