"""CPU-only collection acceptance; freeze geometry-only sampling before residual reads."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');sys.dont_write_bytecode=True
import json,csv,hashlib,zipfile,datetime,time,ast,types,shutil
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
ROOT=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1'))
STAGE=ROOT/'09_jarvis_fe_mechanism'
RUN=STAGE/'01_radial_collection/run_20261118T075050Z_1794988250082650230'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for v in iter(lambda:f.read(8*1024*1024),b''):h.update(v)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def csvout(p,data):
 with Path(p).open('x',newline='')as f:w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def csvread(p):return list(csv.DictReader(Path(p).open()))
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def copied_helpers(out):
 source=ROOT/'01_radial_distance/analysis_20261117T150209375289Z/audit_radial_collection.py';text=source.read_text();tree=ast.parse(text)
 names=['need','groups','array','geometry_check','residual_check']
 nodes=[next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name==name)for name in names]
 header='''"""Accepted MP audit definitions, rebound to JARVIS 3-seed population. No model imports."""
import numpy as np
import pyarrow as pa
from collections import Counter
SEEDS=(123,42,3407)
STRUCTURE_TOL=dict(atol=2e-6,rtol=3e-7)
LATTICE_IMAGES=np.array([(0,0,1),(0,1,0),(1,0,0),(0,1,1),(1,0,1),(1,1,0)])
'''
 file=out/'audit_helpers.py';file.write_text(header+'\n\n'.join(ast.get_source_segment(text,n)for n in nodes)+'\n')
 module=types.ModuleType('audit_helpers');exec(compile(file.read_text(),str(file),'exec'),module.__dict__)
 dump(out/'AUDIT_HELPER_PROVENANCE.json',dict(source=str(source),source_sha256=sha(source),
   definitions={n.name:dict(start=n.lineno,end=n.end_lineno,AST_sha256=hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest())for n in nodes},
   only_binding_changes=['SEEDS=(123,42,3407)','No MP globals/entry imports']))
 return module
def main():
 out=Path(sys.argv[1]);assert out.is_dir()and not(out/'JARVIS_FE_COLLECTION_FINAL_AUDIT.json').exists()
 p=read(STAGE/'00_source_audit/INPUT_BINDINGS.json');marker=read(RUN/'COLLECTION_COMPLETE.json');run_audit=read(RUN/'COLLECTION_AUDIT.json');src=read(RUN/'SOURCE_INDEX.json')
 assert marker['status']=='JARVIS_FE_MECHANISM_COLLECTION_COMPLETE'and marker['seeds']==[123,42,3407]and marker['coverage_units']==83580
 assert marker['crystals']==5572 and marker['layers']==5 and not marker['analysis_executed']and not marker['next_stage_started']
 assert not(RUN/'STOP_REPORT.json').exists()
 assert sha(RUN/'SHA256SUMS')==marker['SHA256SUMS_sha256']
 for n,h in marker['files'].items():assert sha(RUN/n)==h,n
 for line in(RUN/'SHA256SUMS').read_text().splitlines():h,n=line.split(maxsplit=1);assert sha(RUN/n)==h,n
 assert src['bindings_sha256']==sha(STAGE/'00_source_audit/INPUT_BINDINGS.json')
 for q,h in src['source_hashes'].items():assert sha(q)==h,q
 for q,h in src['codes'].items():assert sha(q)==h,q
 for q,h in read(RUN/'GENERATED_CODE_HASHES.json').items():assert sha(RUN/q)==h
 rt=read(RUN/'RUNTIME_ENVIRONMENT.json');assert rt['gpu']['uuid']==p['GPU_UUID']and rt['gpu']['physical_index']==1
 owner=Path('/proc')/str(rt['actual_context_owner'])/'cmdline'
 assert not owner.exists()or b'--collect-only'not in owner.read_bytes(),'Original collection process still active'
 cpu=read(STAGE/'01_radial_collection/JARVIS_FE_RADIAL_CPU_PREFLIGHT.json')
 assert cpu['status']=='JARVIS_FE_MECHANISM_CPU_PREFLIGHT_PASS'and not cpu['cuda_initialized']
 assert all(x['model_weights_buffers_unchanged']and x['batch_hook_prediction_max_abs_difference']==0 for x in cpu['seeds_checked'])
 for seed in [123,42,3407]:
  bind=p['bindings'][str(seed)];assert sha(bind['checkpoint'])==bind['checkpoint_sha256']
  formal=read(bind['formal_MODEL_STATE_AUDIT']);assert run_audit['weights_preserved'][str(seed)]==formal['before']==formal['after']
 ident=csvread(p['test_identity']);assert len(ident)==5572
 with zipfile.ZipFile(p['archive'])as z:raw=json.loads(z.read(p['archive_member']))
 atoms=[raw[int(x['raw_pos'])]['atoms']for x in ident]
 meta=[dict(material_id=x['jid'],archive_raw_pos=int(x['raw_pos']),structure_sha256=x['structure_sha256'],test_index=i)for i,x in enumerate(ident)]
 ac=copied_helpers(out)
 # Pure schema construction extracted from already accepted collector; no torch import.
 core=STAGE/'01_radial_collection/jarvis_tensor_core.py';coretext=core.read_text()
 schema_node=next(n for n in ast.parse(coretext).body if isinstance(n,ast.FunctionDef)and n.name=='parquet_schema')
 env={};exec(compile(ast.Module(body=[schema_node],type_ignores=[]),'<schema>','exec'),env)
 for name,kind in [('DIRECTED_EDGE_GEOMETRY.parquet','geometry'),('EDGE_LAYER_RESIDUALS.parquet','residual')]:
  file=pq.ParquetFile(RUN/name);assert file.schema_arrow.equals(env['parquet_schema'](kind))and file.metadata.num_rows>0
 geometry=pq.read_table(RUN/'DIRECTED_EDGE_GEOMETRY.parquet');counts=Counter();minima=[];gcounts=[];geototals=Counter();maxgeo=defaultdict(float)
 for i,g in ac.groups(pq.ParquetFile(RUN/'DIRECTED_EDGE_GEOMETRY.parquet')):
  assert i==len(gcounts)
  gate,physical,check=ac.geometry_check(i,g,meta[i],atoms[i]);e=ac.array(g,'r_angstrom');gcounts.append((len(gate),int(gate.sum()),int(physical.sum())))
  geototals.update(rows=check['n'],physical=check['physical'],periodic_physical=check['periodic'],periodic_self=check['self_images'],zero_self=check['zero'],duplicate_rows=check['duplicate_tuple_rows'])
  counts.update({str(k+1):int(v)for k,v in enumerate(check['origins'])})
  maxgeo['model_distance_error']=max(maxgeo['model_distance_error'],check['max_radius_fp32_error']);maxgeo['lattice_rounding_effect']=max(maxgeo['lattice_rounding_effect'],check['max_rounding_effect'])
  minima.append(float(e[physical].min()))
 assert len(gcounts)==5572 and geometry.num_rows==geototals['rows']==run_audit['actual_directed_edges']
 # Freeze prescribed sample using only identity, atom counts and physical distance.
 n=np.array([len(a['elements'])for a in atoms]);assert np.allclose(np.quantile(n,[1/3,2/3]),[4,10])
 sample=[];strata=[];salt='DR_CMS_JARVIS_ENV_V1'
 for atomgroup in range(3):
  for short in [False,True]:
   candidates=[i for i in range(5572)if (0 if n[i]<=4 else 1 if n[i]<=10 else 2)==atomgroup and(minima[i]<1.5)==short]
   key=lambda i:(hashlib.sha256(f"{salt}|{meta[i]['archive_raw_pos']}|{meta[i]['material_id']}|{meta[i]['structure_sha256']}".encode()).hexdigest(),meta[i]['archive_raw_pos'])
   chosen=sorted(candidates,key=key)[:64];strata.append(dict(atom_group=atomgroup,has_short=short,population=len(candidates),sample=len(chosen)))
   for i in chosen:sample.append(dict(**meta[i],atom_count=int(n[i]),has_short=minima[i]<1.5,minimum_model_physical_distance=minima[i],
     atom_group=atomgroup,stratum=f'{atomgroup}_{int(short)}',N_h=len(candidates),n_h=len(chosen),inclusion_weight=len(candidates)/len(chosen),selection_hash=key(i)[0]))
 sample.sort(key=lambda x:x['test_index']);assert len(sample)<=384 and len({v['test_index']for v in sample})==len(sample)
 csvout(out/'ENVIRONMENT_SAMPLE_FROZEN.csv',sample)
 dump(out/'ENVIRONMENT_SAMPLE_FREEZE.json',dict(status='FROZEN_BEFORE_ANY_RESIDUAL_VALUES_OR_ERROR_IMPROVEMENT_READ',created_utc=now(),
   selection_rule_source=str(STAGE/'00_source_audit/JARVIS_FE_ENVIRONMENT_REUSE_PLAN.md'),selection_rule_sha256=sha(STAGE/'00_source_audit/JARVIS_FE_ENVIRONMENT_REUSE_PLAN.md'),
   deterministic_seed=salt,no_random_draws=True,bootstrap_seed=20261118,sample_count=len(sample),maximum=384,strata=strata,
   sample_csv_sha256=sha(out/'ENVIRONMENT_SAMPLE_FROZEN.csv'),responses_read_before_freeze=False,improvement_read_before_freeze=False))
 print('SAMPLE_FROZEN',len(sample),strata,flush=True)
 csvout(out/'CRYSTAL_GEOMETRY_COUNTS.csv',[dict(**meta[i],atom_count=int(n[i]),all_edges=gcounts[i][0],gate_edges=gcounts[i][1],physical_edges=gcounts[i][2],min_physical_distance=minima[i])for i in range(5572)])
 # Only after sample freeze, scan all residual values and all completed partitions.
 residuals=Counter();maxres=defaultdict(float);seen=0
 for (i,g),(j,r)in zip(ac.groups(pq.ParquetFile(RUN/'DIRECTED_EDGE_GEOMETRY.parquet')),ac.groups(pq.ParquetFile(RUN/'EDGE_LAYER_RESIDUALS.parquet')),strict=True):
  assert i==j==seen;gate=ac.array(g,'gate');physical=ac.array(g,'physical_analysis');check=ac.residual_check(i,r,gate,physical)
  residuals.update(rows=check['rows'],units=15,invalid=check['invalid'],invalid_physical=check['invalid_physical'])
  maxres['norm_error']=max(maxres['norm_error'],check['norm_error']);maxres['delta']=max(maxres['delta'],check['maximum_delta']);maxres['ratio']=max(maxres['ratio'],check['max_ratio'])
  seen+=1
  if seen%1000==0:print('AUDIT_CRYSTALS',seen,flush=True)
 assert seen==5572 and residuals['units']==83580 and residuals['rows']==run_audit['residual_rows']==15*sum(v[1]for v in gcounts)
 coverage=csvread(RUN/'COVERAGE_INDEX.csv');assert len(coverage)==83580
 expected={(s,i,l)for s in [123,42,3407]for i in range(5572)for l in range(5)}
 actual=set()
 for row in coverage:
  s,i,l=map(int,[row['seed'],row['test_index'],row['layer_id']]);assert(s,i,l)not in actual;actual.add((s,i,l))
  assert row['material_id']==meta[i]['material_id']and row['structure_sha256']==meta[i]['structure_sha256']and int(row['residual_rows'])==gcounts[i][1]and int(row['physical_edges'])==gcounts[i][2]
 assert actual==expected
 # Now bind saved model sanity values to stage08, without new forward or Test metrics.
 paired={(int(x['seed']),int(x['test_index'])):x for x in csvread(p['paired_predictions'])};sanity=csvread(RUN/'PREDICTION_SANITY.csv');assert len(sanity)==16716
 sanitykeys=set();maxpred=0.
 for row in sanity:
  key=int(row['seed']),int(row['test_index']);assert key not in sanitykeys;sanitykeys.add(key);ref=paired[key];val=float(row['physical_prediction'])
  assert row['material_id']==ref['material_id']and float(row['formal_DR_reference'])==float(ref['y_DR'])
  assert abs(val-float(ref['y_DR']))<=2e-5+2e-5*abs(float(ref['y_DR']))and np.isfinite(val)
  maxpred=max(maxpred,abs(val-float(ref['y_DR'])))
 assert len(sanitykeys)==16716
 for name,h in marker['files'].items():assert sha(RUN/name)==h
 report=dict(status='JARVIS_FE_COLLECTION_FINAL_AUDIT_PASS',created_utc=now(),source_run=str(RUN),collection_marker_sha256=sha(RUN/'COLLECTION_COMPLETE.json'),
   seeds=[123,42,3407],crystals=5572,coverage_units=83580,geometry_rows=geototals['rows'],residual_rows=residuals['rows'],
   geometry_totals=dict(geototals),origin_counts=dict(counts),geometry_maximum_errors=dict(maxgeo),residual_validation=dict(residuals),residual_maximums=dict(maxres),
   schema_keys_order_duplicates_missing_finite_distances_head_norms_ratios='FULL_RECORD_SCAN_PASS',coverage_index_exact_grid=True,
   source_and_checkpoint_hashes_current=True,CPU_hook_evidence_valid=True,weights_unchanged_and_formal_Test_bound=True,
   saved_collection_predictions_checked=16716,max_abs_vs_formal_GPU_prediction=maxpred,files_unchanged_after_scan=True,
   source_run_unfinished_partitions=False,pending_marker_explanation='Intentional original hard-linked pending completion receipt, same payload as published marker; not a failed partition',
   sample_frozen_before_response_read=True,environment_sample=len(sample),GPU_used=False,model_imported=False,forward_executed=False)
 dump(out/'JARVIS_FE_COLLECTION_FINAL_AUDIT.json',report)
 (out/'JARVIS_FE_COLLECTION_FINAL_AUDIT.md').write_text('# JARVIS FE collection independent acceptance\n\n**JARVIS_FE_COLLECTION_FINAL_AUDIT_PASS**\n\n'+json.dumps(report,indent=2)+'\n\nEvery raw record was inspected; no sampling of residual rows or new model inference. Actual image offsets and rounded/raw lattice distances were independently reconstructed for all5572 structures. Sample selection was frozen before opening residual values or paired improvements.\n')
 dump(out/'ANALYSIS_BINDINGS.json',dict(root=str(ROOT),stage=str(STAGE),run=str(RUN),out=str(out),input_bindings=str(STAGE/'00_source_audit/INPUT_BINDINGS.json'),
    original_marker_sha256=sha(RUN/'COLLECTION_COMPLETE.json'),sample_sha256=sha(out/'ENVIRONMENT_SAMPLE_FROZEN.csv'),created_utc=now()))
 print(report['status'],json.dumps(report),flush=True)
if __name__=='__main__':main()
