"""JARVIS FE three-seed Final500 actual gated residual collection; CPU check or collect-only.

No training, formal Test evaluation, statistics, plots or follow-on task chain.
MP tensor/edge helpers are separately copied and AST sealed, never imported as an MP entry.
"""
import os,sys
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
import argparse,ast,csv,json,hashlib,time,datetime,zipfile,math,fcntl,subprocess,shutil,inspect
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
STAGE=HERE.parent;AUDIT=STAGE/'00_source_audit'
SEEDS=(123,42,3407);COUNT=5572;LAYERS=5;HEADS=4
PASS='JARVIS_FE_MECHANISM_CPU_PREFLIGHT_PASS'
GPU=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
def need(x,msg):
 if not x:raise RuntimeError(msg)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False,ensure_ascii=False);f.write('\n')
def csvread(p):return list(csv.DictReader(Path(p).open()))
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def code_hashes():
 files=list(HERE.glob('*.py'))+[HERE/'CORE_REUSE_MAP.json',AUDIT/'INPUT_BINDINGS.json',AUDIT/'CPU_SAMPLE_SELECTION.json']
 return {str(p):sha(p)for p in sorted(files)}
def verify_inputs():
 p=read(AUDIT/'INPUT_BINDINGS.json')
 need(tuple(p['seeds'])==SEEDS and p['count']==COUNT and p['global_step']==348000 and p['epoch']==500,
      'Wrong JARVIS seed/count/Final500 identity')
 need(p['expected_coverage_units']==COUNT*len(SEEDS)*LAYERS,'Wrong coverage budget')
 need(p['GPU_UUID']==GPU and p['target']=='formation_energy_peratom'and p['unit']=='eV/atom','Wrong property/unit/GPU')
 for file,h in p['source_sha256'].items():need(sha(file)==h,'Frozen source changed: '+file)
 need(Path(p['shared_lock']).is_file(),'Existing shared lock missing; do not replace')
 # The selected helper definitions must remain AST-identical to accepted sources.
 core=ast.parse((HERE/'jarvis_tensor_core.py').read_text());rt=ast.parse((HERE/'jarvis_runtime.py').read_text());gr=ast.parse((HERE/'formal_graph_reference.py').read_text())
 copied={n.name:n for tree in [core,rt,gr]for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 for name,record in read(HERE/'CORE_REUSE_MAP.json').items():
  need(hashlib.sha256(ast.dump(copied[name],include_attributes=False).encode()).hexdigest()==record['AST_sha256'],
       'Copied MP tensor/runtime helper changed: '+name)
 return p
def records(p):
 with zipfile.ZipFile(p['archive'])as z:raw=json.loads(z.read(p['archive_member']))
 ident=csvread(p['test_identity']);need(len(ident)==COUNT,'Frozen Test count changed')
 rr=[]
 for i,row in enumerate(ident):
  v=raw[int(row['raw_pos'])]
  need(int(row['test_row_id'])==i and v['jid']==row['jid']and float(v['formation_energy_peratom'])==float(row['target'])
       and canonical(v['atoms'])==row['structure_sha256'],'Archive ID/structure/order mismatch')
  rr.append(dict(id=v['jid'],raw_pos=int(row['raw_pos']),target=float(row['target']),atoms=v['atoms']))
 pairs={}
 for row in csvread(p['paired_predictions']):
  seed=int(row['seed']);i=int(row['test_index'])
  need(seed in SEEDS and 0<=i<COUNT,'Foreign seed/index in Stage08 pairing')
  need(row['material_id']==rr[i]['id']and int(row['raw_pos'])==rr[i]['raw_pos']and row['structure_sha256']==ident[i]['structure_sha256']
       and float(row['y_true'])==rr[i]['target'],'Stage08 pairing differs')
  need((seed,i)not in pairs,'Duplicate seed/material pair')
  pairs[seed,i]=row
 need(len(pairs)==COUNT*len(SEEDS),'Incomplete Stage08 formal predictions')
 return rr,ident,pairs
def make_runtime(cpu,out,p):
 sys.path.insert(0,p['code_root'])
 from jarvis_runtime import runtime
 T=runtime(123,cpu,out/'runtime')
 need(T.get_default_dtype()==T.float32,'Unexpected tensor precision')
 return T
def load_model(T,p,seed,device):
 b=p['bindings'][str(seed)];need(sha(b['checkpoint'])==b['checkpoint_sha256'],'Checkpoint bytes changed')
 state=T.load(b['checkpoint'],map_location='cpu',weights_only=True)
 need(state['completed_epoch']==500 and state['global_step']==348000 and state['protocol']==b['protocol'],
      'Checkpoint epoch/global step/protocol differs')
 need(state['protocol']['seed']==seed and state['protocol']['normalization']=={k:p['normalization'][k]for k in ['mean','std','ddof']},
      'Wrong checkpoint seed or Train-only normalization')
 need(canonical(state['config'])==b['config_canonical_sha256'],'Checkpoint config differs')
 need(state['scheduler']['last_epoch']==348000 and [h['record']['epoch']for h in state['history']]==list(range(1,501)),
      'Final500 history/scheduler mismatch')
 from ppaic_s1_pilot.runtime import cpu_seed
 cpu_seed(seed)
 if seed==123:
  from ppaic_s1_full.original_protocol.model import Pilot
  model=Pilot('A2-Dense-Radial-Control',b['model_config'])
 else:
  from ppaic_s1_full.multiseed.model import Pilot
  model=Pilot('dr',b['model_config'],seed)
 from ppaic_s1_pilot.model import GeometryConv
 need(model.arm=='A2-Dense-Radial-Control'and sum(v.numel()for v in model.parameters())==3026881,'Wrong DR model/parameters')
 need(len(model.backbone.att_layers)==LAYERS and all(type(l)is GeometryConv and l.heads==HEADS and l.out_channels==128 and l.aggr=='add'for l in model.backbone.att_layers),
      'Wrong real message layer/head semantics')
 for cls in [type(model),type(model.backbone),GeometryConv]:
  src=str(Path(inspect.getfile(cls)).resolve());need(p['source_sha256'].get(src)==sha(src),'Runtime class not frozen: '+src)
 weights=state['model'];need(all(bool(T.isfinite(x).all())for x in weights.values()),'Nonfinite checkpoint')
 need({k:[list(v.shape),str(v.dtype)]for k,v in weights.items()}==state['protocol']['model_state_spec'],'State key/shape/dtype specification differs')
 incompatible=model.load_state_dict(weights,strict=True)
 need(not incompatible.missing_keys and not incompatible.unexpected_keys,'Strict load failed')
 need(all(T.equal(v,weights[k])for k,v in model.state_dict().items()),'Loaded state differs')
 from jarvis_runtime import model_digest
 identity=read(b['formal_MODEL_STATE_AUDIT'])
 need(model_digest(model)==identity['before']==identity['after']and identity['strict_load']and identity['unchanged'],
      'Checkpoint model state does not match existing formal Test')
 del state,weights
 model.requires_grad_(False);model.to(device).eval()
 need(not any(m.training for m in model.modules()),'Model not fully eval')
 return model
def original_graph_reference(T,builder,row):
 """Replay exact frozen DR test_stream graph conversion for this selected row only."""
 from ppaic_s1_pilot.provenance import trace_graph
 from jarvis.core.atoms import Atoms
 from formal_graph_reference import graph
 g,trace=trace_graph(Atoms.from_dict(row['atoms']))
 v=dict(x=builder.lookup[g.x.to(T.int64).reshape(-1).numpy()].tolist(),edge_index=g.edge_index.tolist(),
        edge_attr=g.edge_attr.tolist(),origin=g.pilot_origin.tolist(),raw_pos=row['raw_pos'])
 return graph(v,T)
def close(T,a,b,atol,rtol,msg):
 need(a.shape==b.shape and T.allclose(a,b,atol=atol,rtol=rtol),msg)
def physical_prediction(value,p):return float(value)*p['normalization']['std']+p['normalization']['mean']
def reference_check(pred,official,p,label):
 atol=p['tolerances']['CPU_vs_formal_GPU_physical_atol'];rtol=p['tolerances']['CPU_vs_formal_GPU_physical_rtol']
 difference=abs(pred-official);limit=atol+rtol*abs(official)
 need(math.isfinite(pred)and difference<=limit,'Prediction differs from Stage08 formal DR reference: '+label)
 return {'absolute_difference_eV_per_atom':difference,'allowed_absolute_difference_eV_per_atom':limit}
def ratio_edge_cases(T,core):
 class G:
  edges_total=3
  edges={'gate':np.array([True,True,True])}
 ids=T.arange(3);delta=T.ones(3,4,128);zero=T.zeros_like(delta)
 none=core.tensor_stats(T,[(ids,zero,delta)],[G()])[0][0]
 need(none['threshold']is None and not none['ratio_valid'].any()and np.isnan(none['ratio']).all(),'Zero denominator was filled or divided')
 base=zero.clone();base[0].fill_(1);base[1].fill_(1e-8)
 low=core.tensor_stats(T,[(ids,base,delta)],[G()])[0][0]
 need(low['ratio_valid'].tolist()==[True,False,False]and np.isnan(low['ratio'][1:]).all(),'Near-zero denominator mask differs')
 return {'all_zero_base':'ALL_MISSING_NO_EPSILON_FILL','low_base_mask':low['ratio_valid'].tolist(),
         'rule':'Same crystal/layer median positive base norm ×0.001, strictly above threshold only'}
def generated_code_audit(out,p):
 files=list((out/'runtime/generated').glob('*.py'))
 expected={h for f,h in p['source_sha256'].items()if '/generated/'in f and '_propagate_'in f}
 need(len(files)==2 and expected,'Missing generated message propagation evidence')
 for f in files:need(sha(f)in expected,'Generated propagation differs from frozen formal implementation: '+str(f))
 return {str(f.relative_to(out)):sha(f)for f in out.rglob('*.py')}
def cpu_check(p,rr,ident,pairs,out):
 T=make_runtime(True,out,p)
 import jarvis_tensor_core as core
 from jarvis_runtime import model_digest
 import pyarrow.parquet as pq
 sample=read(p['CPU_samples']);ix=sample['indices'];need(len(ix)<=8,'Bounded small sample required')
 builder=core.Builder(T);graphs={i:builder.build(rr[i])for i in ix};gl=list(graphs.values());batch=core.batched(gl,'cpu')
 info=[];tags=set()
 for i,g in graphs.items():
  ref=original_graph_reference(T,builder,rr[i])
  need(all(T.equal(getattr(ref,k),getattr(g.data,k))for k in ['x','edge_index','edge_attr','pilot_physical','pilot_geo','pilot_gate']),
       'Collector graph differs from original Final500 evaluator conversion')
  e=g.edges
  for name,mask in [('physical',e['physical_analysis']),('periodic_physical',e['periodic']&e['physical_analysis']),
     ('periodic_same_atom_physical',e['periodic']&e['same_atom']&e['physical_analysis']),('nonperiodic_physical',~e['periodic']&e['physical_analysis']),
     ('lattice_only',e['origin']==2),('mixed_origin',e['origin']==3),('multiple_images',e['directed_atom_pair_multiplicity']>1),('zero_shift_self',e['zero_shift_self'])]:
   if mask.any():tags.add(name)
  info.append(dict(test_index=i,material_id=rr[i]['id'],raw_pos=rr[i]['raw_pos'],structure_sha256=ident[i]['structure_sha256'],
    atom_count=g.atoms,directed_edges=g.edges_total,physical_analysis_edges=g.physical,gate_edges=int(e['gate'].sum()),
    origin_counts=dict(Counter(str(x)for x in e['origin'])),zero_shift_self_count=int(e['zero_shift_self'].sum()),
    same_tuple_duplicate_rows=int((e['tuple_multiplicity']>1).sum()),trace=g.trace,
    collector_graph_matches_original_Test_conversion=True))
 need({'physical','periodic_physical','periodic_same_atom_physical','nonperiodic_physical','lattice_only','mixed_origin','multiple_images'}<=tags,
      'Fixed CPU sample did not cover required real edge classes: '+str(tags))
 reportseeds=[];geo_rows=0;res_rows=0
 tol=p['tolerances'];writerstats={}
 for seed in SEEDS:
  start=time.monotonic();model=load_model(T,p,seed,'cpu');before=model_digest(model)
  plain=core.forward(T,model,batch);observed,operands,radius=core.instrument(T,model,batch,strict=True)
  close(T,plain,observed,tol['hook_atol'],tol['hook_rtol'],'Hook changes batched prediction')
  need(np.allclose(radius.numpy(),np.concatenate([g.edges['r_angstrom']for g in gl]),atol=core.GEOM_ATOL,rtol=core.GEOM_RTOL),'Actual RBF input differs from independent geometry')
  multi=core.tensor_stats(T,operands,gl)
  drift=[];base_max=delta_max=pred_max=radius_max=0.;cursor=0
  if seed==SEEDS[0]:
   with core.TableWriter(out/'CPU_EXAMPLE_GEOMETRY.parquet','geometry')as w:
    for i,g in graphs.items():w.append(core.geometry_payload(i,rr[i],ident[i],g,g.edges['r_model_fp32']));geo_rows+=g.edges_total
  with core.TableWriter(out/f'CPU_EXAMPLE_RESIDUALS_seed{seed}.parquet','residual')as w:
   for j,(i,g)in enumerate(graphs.items()):
    single=core.batched([g],'cpu');a=core.forward(T,model,single);b,ops,rs=core.instrument(T,model,single,strict=True)
    close(T,a,b,tol['hook_atol'],tol['hook_rtol'],'Hook changes single-crystal prediction')
    close(T,b,observed[j:j+1],tol['single_batch_atol'],tol['single_batch_rtol'],'Single/batch prediction differs')
    hist=float(pairs[seed,i]['y_DR']);pc=physical_prediction(b[0],p)
    comp=reference_check(pc,hist,p,str((seed,i)))
    comp.update(test_index=i,material_id=rr[i]['id'],CPU_physical_prediction=pc,formal_GPU_prediction=hist,
                max_hook_abs_difference=float((a-b).abs().max()))
    drift.append(comp);pred_max=max(pred_max,float((b-observed[j:j+1]).abs().max()))
    radius_max=max(radius_max,float((rs-radius[cursor:cursor+g.edges_total]).abs().max()))
    singles=core.tensor_stats(T,ops,[g])
    for layer,((ids,base,delta),(idsb,baseb,deltab))in enumerate(zip(ops,operands)):
     mask=(idsb>=cursor)&(idsb<cursor+g.edges_total)
     need(T.equal(ids,idsb[mask]-cursor),'Batch edge row identity differs')
     close(T,base,baseb[mask],tol['single_batch_atol'],tol['single_batch_rtol'],'Single/batch backbone operands differ')
     close(T,delta,deltab[mask],tol['single_batch_atol'],tol['single_batch_rtol'],'Single/batch residual operands differ')
     need(np.array_equal(singles[layer][0]['edge_row'],multi[layer][j]['edge_row'])and np.array_equal(singles[layer][0]['ratio_valid'],multi[layer][j]['ratio_valid']),
          'Edge identity or ratio eligibility changes in batch')
     base_max=max(base_max,float((base-baseb[mask]).abs().max()));delta_max=max(delta_max,float((delta-deltab[mask]).abs().max()))
     w.append(core.residual_payload(i,seed,multi[layer][j]))
    cursor+=g.edges_total
   need(w.count==sum(int(g.edges['gate'].sum())for g in gl)*LAYERS,'Writer row count mismatch')
   res_rows+=w.count
  need(before==model_digest(model)and not any(m.training for m in model.modules())and all(l.context is None and l.inputs is None and not l._message_forward_hooks and not l._message_forward_pre_hooks for l in model.backbone.att_layers),
       'Model weights/buffers/eval/hook state changed')
  reportseeds.append({'seed':seed,'checkpoint':p['bindings'][str(seed)]['checkpoint'],'checkpoint_sha256':p['bindings'][str(seed)]['checkpoint_sha256'],
     'parameters':3026881,'layers_observed':len(operands),'heads':HEADS,'strict_load':True,'all_finite':True,
     'model_digest_before_and_after':before,'model_weights_buffers_unchanged':True,'hooks_removed':True,
     'batch_hook_prediction_max_abs_difference':float((plain-observed).abs().max()),
     'single_batch_prediction_max_abs_difference':pred_max,'single_batch_base_component_max_abs_difference':base_max,
     'single_batch_residual_component_max_abs_difference':delta_max,'single_batch_RBF_input_max_abs_difference':radius_max,
     'formal_GPU_reference_comparisons':drift,'wall_seconds':time.monotonic()-start})
  del model,operands,ops,multi,singles
  print('CPU_SEED_VERIFIED',seed,flush=True)
 need(pq.read_metadata(out/'CPU_EXAMPLE_GEOMETRY.parquet').num_rows==geo_rows,'Geometry Parquet readback mismatch')
 for seed in SEEDS:
  f=out/f'CPU_EXAMPLE_RESIDUALS_seed{seed}.parquet';pf=pq.ParquetFile(f)
  need(pf.metadata.num_rows==res_rows//3 and pf.schema_arrow.equals(core.parquet_schema('residual')),'Residual Parquet readback/schema mismatch')
 writerstats={'geometry_rows':geo_rows,'residual_rows_all3seeds':res_rows,
              'measured_geometry_bytes_per_row':(out/'CPU_EXAMPLE_GEOMETRY.parquet').stat().st_size/geo_rows,
              'measured_residual_bytes_per_row':sum((out/f'CPU_EXAMPLE_RESIDUALS_seed{s}.parquet').stat().st_size for s in SEEDS)/res_rows,
              'zstd':True,'chunk_rows':65536}
 sizes=csvread(p['existing_graph_sizes']);need(len(sizes)==COUNT and all(int(x['test_index'])==i and x['jid']==rr[i]['id']and int(x['raw_pos'])==rr[i]['raw_pos']for i,x in enumerate(sizes)),'Existing size-projection identity differs')
 E=sum(int(x['num_edges'])for x in sizes);G=sum(int(x['physical_directed_edges_from_audited_reciprocal_pairs'])for x in sizes)
 estimate=E*writerstats['measured_geometry_bytes_per_row']+G*LAYERS*len(SEEDS)*writerstats['measured_residual_bytes_per_row']
 budget=math.ceil(estimate*2+512*1024**2)
 estimate_info={'existing_shared_structure_projection_edges':E,'existing_gate_edge_projection':G,
    'projected_residual_rows_not_a_fixed_acceptance_count':G*LAYERS*len(SEEDS),'sample_compressed_bytes_projection':math.ceil(estimate),
    'required_free_bytes_with2x_reserve_plus512MiB':budget,'free_bytes_at_CPU_check':shutil.disk_usage(HERE).free,
    'note':'Prior same-identity FE/BG geometry sizes are a planning proxy. Formal row totals must be counted from newly traced actual FE graphs, never forced to this estimate.',
    'GPU_peak_memory':'NOT_MEASURED; no GPU Smoke or query permitted'}
 need(estimate_info['free_bytes_at_CPU_check']>=budget,'Insufficient disk for measured collection estimate and reserve')
 ratio=ratio_edge_cases(T,core);generated=generated_code_audit(out,p)
 need(not T.cuda.is_initialized(),'CUDA initialized during CPU preflight')
 verify_inputs()
 report={'status':PASS,'created_utc':now(),'dataset':'JARVIS FE','seeds':list(SEEDS),'formal_population':COUNT,
    'sample_selection':sample,'real_samples':info,'covered_edge_types':sorted(tags),'zero_shift_self':'Not observed in these real samples; explicitly classified/excluded by unchanged rule, not fabricated',
    'seeds_checked':reportseeds,'CPU_only':True,'cuda_initialized':False,'small_sample_only':True,'formal_Test_metrics_recomputed':False,
    'prespecified_tolerances':tol,'tolerance_note':'Stage09 CPU-vs-saved-GPU physical-prediction diagnostic tolerance; does not alter any historical Test/reproduction tolerance. Batch context differences explicitly reported.',
    'ratio_edge_case_acceptance':ratio,'generated_runtime_source_hashes':generated,'Parquet_real_sample_readback':writerstats,'projected_output':estimate_info,
    'codes':code_hashes(),'source_bindings_sha256':sha(AUDIT/'INPUT_BINDINGS.json'),
    'collect_only_static_contract':'Only run_collection; no finish_analysis, stats/plot import, optimizer, backward, Test metric or next-stage launch'}
 write(out/'JARVIS_FE_RADIAL_CPU_PREFLIGHT.json',report)
 need(not(HERE/'JARVIS_FE_RADIAL_CPU_PREFLIGHT.json').exists(),'CPU acceptance already exists; do not overwrite it')
 write(HERE/'JARVIS_FE_RADIAL_CPU_PREFLIGHT.json',report)
 print(PASS,str(out),flush=True)
 return report

def gpu_preflight(p):
 """Only reached by explicit future --collect-only, never by --check."""
 need(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU,'GPU UUID visibility must be explicitly bound')
 result=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True,timeout=10)
 need([x.strip()for x in result.strip().split(',')]==['1',GPU],'Physical GPU1 UUID mismatch')
 busy=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
 need(not busy,'GPU1 occupied; stop without retry: '+busy)
 for path in Path('/proc').glob('[0-9]*/cmdline'):
  try:argv=path.read_bytes().split(b'\0')
  except(OSError,PermissionError):continue
  if int(path.parent.name)==os.getpid()or not argv:continue
  if Path(os.fsdecode(argv[0])).name.startswith('python')and os.fsencode(str(Path(__file__).resolve()))in argv and b'--collect-only'in argv:
   raise RuntimeError('Duplicate collection process: '+path.parent.name)
 return {'physical_index':1,'uuid':GPU,'occupied':False,'checked_at':now(),'other_GPUs_queried':False}

def run_collection(T,p,rr,ident,pairs,out,pre,gpu):
 import jarvis_tensor_core as core
 from jarvis_runtime import model_digest
 import pyarrow.parquet as pq
 need(T.cuda.is_available()and T.cuda.device_count()==1,'Exactly one CUDA device must be visible')
 token=T.ones(1,device='cuda:0');T.cuda.synchronize();del token
 owner=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10)
 need(str(os.getpid())in owner.split(),'Actual CUDA context not on designated GPU1')
 refenv=read(p['bindings']['123']['formal_runtime'])
 need(T.backends.cuda.matmul.allow_tf32==refenv['tf32_matmul']and T.backends.cudnn.deterministic==refenv['cudnn_deterministic']
   and T.are_deterministic_algorithms_enabled()==refenv['deterministic']and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==refenv['cublas_workspace'],
   'Runtime math flags differ from frozen formal protocol; do not silently change')
 models={s:load_model(T,p,s,'cuda:0')for s in SEEDS};digests={s:model_digest(m)for s,m in models.items()}
 write(out/'RUNTIME_ENVIRONMENT.json',dict(gpu=gpu,actual_context_owner=os.getpid(),torch=T.__version__,CUDA=T.version.cuda,
   mapped_device='cuda:0',TF32_matmul=T.backends.cuda.matmul.allow_tf32,cudnn_deterministic=T.backends.cudnn.deterministic,
   deterministic=T.are_deterministic_algorithms_enabled(),device=str(T.cuda.get_device_properties(0)),code_hashes=code_hashes()))
 builder=core.Builder(T);total_edges=total_gate=0;counts=Counter();covered=0
 with core.TableWriter(out/'DIRECTED_EDGE_GEOMETRY.parquet','geometry')as geometry,core.TableWriter(out/'EDGE_LAYER_RESIDUALS.parquet','residual')as residual, \
      (out/'COVERAGE_INDEX.csv').open('x',newline='')as cf,(out/'PREDICTION_SANITY.csv').open('x',newline='')as pf:
  cw=csv.DictWriter(cf,fieldnames=['seed','test_index','material_id','structure_sha256','layer_id','gate_edges','physical_edges','residual_rows']);cw.writeheader()
  pw=csv.DictWriter(pf,fieldnames=['seed','test_index','material_id','normalized_prediction','physical_prediction','formal_DR_reference','abs_difference']);pw.writeheader()
  for i,row in enumerate(rr):
   g=builder.build(row);batch=core.batched([g],'cuda:0');model_radius=None
   for seed,model in models.items():
    prediction,ops,radius=core.instrument(T,model,batch,strict=i==0)
    if i==0:
     plain=core.forward(T,model,batch);close(T,plain,prediction,2e-5,2e-5,'Live GPU hook prediction check failed')
    physical=physical_prediction(prediction[0],p);old=float(pairs[seed,i]['y_DR']);ref=reference_check(physical,old,p,str((seed,i)))
    pw.writerow(dict(seed=seed,test_index=i,material_id=row['id'],normalized_prediction=float(prediction[0]),physical_prediction=physical,
                     formal_DR_reference=old,abs_difference=ref['absolute_difference_eV_per_atom']))
    r=radius.cpu().numpy()
    need(np.allclose(r,g.edges['r_angstrom'],atol=core.GEOM_ATOL,rtol=core.GEOM_RTOL),'Actual RBF input differs from traced FE distance')
    if model_radius is None:model_radius=r
    else:need(np.array_equal(model_radius,r),'Radius changes across models')
    reduced=core.tensor_stats(T,ops,[g]);need(len(reduced)==LAYERS,'Layer capture incomplete')
    for layer in reduced:
     d=layer[0];n=len(d['edge_row']);need(n==int(g.edges['gate'].sum()),'Incomplete gated-edge capture')
     residual.append(core.residual_payload(i,seed,d));counts[seed]+=n;covered+=1
     cw.writerow(dict(seed=seed,test_index=i,material_id=row['id'],structure_sha256=ident[i]['structure_sha256'],layer_id=d['layer_id'],
                      gate_edges=int(g.edges['gate'].sum()),physical_edges=g.physical,residual_rows=n))
    del ops,prediction,radius,reduced
   geometry.append(core.geometry_payload(i,row,ident[i],g,model_radius));total_edges+=g.edges_total;total_gate+=int(g.edges['gate'].sum())
   if i%100==0:
    need(shutil.disk_usage(out).free>=256*1024**2,'Disk free depleted; no retry')
    print('COLLECTING',i+1,COUNT,'coverage',covered,flush=True)
  need(geometry.count==total_edges and residual.count==sum(counts.values()),'Buffered writer counts differ')
 need(covered==p['expected_coverage_units']and all(counts[s]==LAYERS*total_gate for s in SEEDS),'Incomplete crystal/seed/layer coverage')
 for name,kind,n in [('DIRECTED_EDGE_GEOMETRY.parquet','geometry',total_edges),('EDGE_LAYER_RESIDUALS.parquet','residual',sum(counts.values()))]:
  pf=pq.ParquetFile(out/name);need(pf.metadata.num_rows==n and pf.schema_arrow.equals(core.parquet_schema(kind)),'Persisted table schema or count differs')
 need(all(model_digest(models[s])==digests[s]for s in SEEDS),'Model state changed')
 generated=generated_code_audit(out,p);write(out/'GENERATED_CODE_HASHES.json',generated)
 verify_inputs()
 write(out/'COLLECTION_AUDIT.json',dict(dataset='JARVIS FE',seeds=list(SEEDS),crystals=COUNT,layers=LAYERS,coverage_units=covered,
   actual_directed_edges=total_edges,actual_gated_edges_per_seed_layer=total_gate,residual_rows=sum(counts.values()),
   row_counts_derived_from_actual_graphs=True,counts_by_seed=counts,weights_preserved=digests,
   statistics_executed=False,formal_Test_metrics_recomputed=False,next_stage_started=False))
 write(out/'SOURCE_INDEX.json',dict(bindings_sha256=sha(AUDIT/'INPUT_BINDINGS.json'),source_hashes=p['source_sha256'],
    codes=code_hashes(),checkpoint_hashes={str(s):p['bindings'][str(s)]['checkpoint_sha256']for s in SEEDS},
    paired_predictions_path=p['paired_predictions'],paired_predictions_sha256=sha(p['paired_predictions'])))
 payload={f.name:sha(f)for f in sorted(out.iterdir())if f.is_file()}
 with(out/'SHA256SUMS').open('x')as f:f.write(''.join(h+'  '+n+'\n'for n,h in sorted(payload.items())))
 marker=dict(status='JARVIS_FE_MECHANISM_COLLECTION_COMPLETE',created_utc=now(),files=payload,SHA256SUMS_sha256=sha(out/'SHA256SUMS'),
             seeds=list(SEEDS),crystals=COUNT,layers=LAYERS,coverage_units=covered,analysis_executed=False,next_stage_started=False)
 pending=out/'.COLLECTION_COMPLETE.pending';write(pending,marker)
 os.link(pending,out/'COLLECTION_COMPLETE.json')  # Atomic no-replace publication; preserve pending receipt too.
 need(all(sha(out/n)==h for n,h in payload.items()),'Post-publication hashes differ')
 print('JARVIS_FE_MECHANISM_COLLECTION_COMPLETE',str(out),flush=True)

def main():
 ap=argparse.ArgumentParser(allow_abbrev=False);mode=ap.add_mutually_exclusive_group(required=True)
 mode.add_argument('--check',action='store_true');mode.add_argument('--collect-only',action='store_true');args=ap.parse_args()
 os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID')
 if args.check:os.environ['CUDA_VISIBLE_DEVICES']='-1'
 p=verify_inputs();rr,ident,pairs=records(p)
 if args.check:
  out=HERE/('cpu_check_'+str(time.time_ns()));out.mkdir(exist_ok=False)
  try:cpu_check(p,rr,ident,pairs,out)
  except BaseException as exc:
   import traceback
   write(out/'STOP_REPORT.json',dict(status='CPU_PREFLIGHT_FAILED',error=repr(exc),traceback=traceback.format_exc(),GPU_used=False));raise
  return
 pre=read(HERE/'JARVIS_FE_RADIAL_CPU_PREFLIGHT.json')
 need(pre['status']==PASS and not pre['cuda_initialized']and pre['codes']==code_hashes(),'CPU acceptance missing or stale')
 need(shutil.disk_usage(HERE).free>=pre['projected_output']['required_free_bytes_with2x_reserve_plus512MiB'],'Disk below measured output budget')
 need(not(HERE/'FORMAL_COLLECTION_CLAIM.json').exists(),'Collection already attempted; no automatic repeat or override')
 with(HERE/'COLLECTION_RUN.lock').open('a+')as local,open(p['shared_lock'],'r')as shared:
  fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
  gpu=gpu_preflight(p)
  out=HERE/('run_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(time.time_ns()));out.mkdir(exist_ok=False)
  write(HERE/'FORMAL_COLLECTION_CLAIM.json',dict(pid=os.getpid(),started_utc=now(),output=str(out),mode='collect-only',code_hashes=code_hashes()))
  try:run_collection(make_runtime(False,out,p),p,rr,ident,pairs,out,pre,gpu)
  except BaseException as exc:
   import traceback
   write(out/'STOP_REPORT.json',dict(status='STOPPED_NO_AUTO_RETRY',error=repr(exc),traceback=traceback.format_exc(),output=str(out)));raise
if __name__=='__main__':main()
