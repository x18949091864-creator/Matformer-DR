"""All5450official rows: CPU graph/source audit and immutable partitioned cache. No inference."""
import argparse,json,csv,gzip,os,math,time,hashlib,collections
from pathlib import Path
import numpy as np
from .common import *
def native(x):
 if hasattr(x,'tolist'):return native(x.tolist())
 if isinstance(x,dict):return {k:native(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [native(v) for v in x]
 return x
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--raw-dir',required=True);a=p.parse_args();out=within(a.output);require(not out.exists(),'Do not overwrite prepared evidence');out.mkdir()
 os.environ['CUDA_VISIBLE_DEVICES']=''
 import torch as T
 T.set_num_threads(1);T.cuda.is_available=lambda:False
 from jarvis.core.atoms import Atoms
 from .graph_trace import trace,official,ARGS
 rows={};bindings={}
 for part in COUNTS:
  f=Path(a.raw_dir).resolve()/('bulk_megnet_'+part+'.pkl')
  require(sha(f)==EXPECTED[part],'Official downloaded/source file hash mismatch')
  rows[part]=safe_rows(f);require(len(rows[part])==COUNTS[part],'Wrong official split size')
  bindings[part]=dict(path=str(f),SHA256=sha(f),count=len(rows[part]))
 y=np.array([float(r['bulk modulus']) for r in rows['train']],dtype=np.float64)
 norm=dict(mean=float(y.mean()),std=float(y.std(ddof=0)),ddof=0,count=len(y),space='log10(GPa)')
 require(np.isfinite(y).all() and norm['std']>0,'Invalid train normalization')
 lookup=official().PygStructureDataset._get_attribute_lookup('cgcnn')
 metadata=[];files={};ids={};structures={};summary={};total=0;start=time.monotonic()
 for part in ['train','val','test']:
  ids[part]=[];structures[part]=[];counts=collections.Counter();nodes=0;maxerr=0.;maxnodes=0;maxedges=0
  labels=T.tensor([float(x['bulk modulus']) for x in rows[part]],dtype=T.float32)
  normalized=(labels-norm['mean'])/norm['std'] # exact original graph Dataset expression
  path=out/(part+'_graphs.jsonl.gz')
  with gzip.open(path,'xt',encoding='utf-8') as stream:
   for i,row in enumerate(rows[part]):
    mid=row['id'];raw_label=float(row['bulk modulus']);require(math.isfinite(raw_label),'Invalid target; no skipping')
    atoms_dict=native(row['atoms']);structure=stable(atoms_dict);atoms=Atoms.from_dict(atoms_dict)
    lattice=np.array(atoms_dict['lattice_mat'],dtype=float);coords=np.array(atoms_dict['coords'],dtype=float)
    require(lattice.shape==(3,3) and coords.shape==(len(atoms.elements),3) and np.isfinite(lattice).all() and np.isfinite(coords).all() and abs(np.linalg.det(lattice))>1e-10,'Invalid official structure')
    g,trace_info=trace(atoms) # internally calls unchanged official builder and row-exact provenance replay
    require(T.isfinite(g.edge_attr).all() and (g.edge_attr.norm(dim=1)>0).all(),'Invalid/zero displacement; stop, never drop')
    ei=g.edge_index.numpy();image=g.pilot_image.numpy();frac=np.array(atoms.frac_coords);effective=np.around(lattice,5)
    require(np.array_equal(effective,atoms.lattice._lat),'Changed Jarvis lattice semantics')
    independent=(frac[ei[1]]+image-frac[ei[0]])@effective
    actual=g.edge_attr.numpy().astype(float)
    # Bound only independent floating evaluation order; graph-vs-builder/replay equality remains bitwise.
    magnitude=(abs(frac[ei[1]])+abs(image)+abs(frac[ei[0]]))@abs(effective)
    bound=4*np.finfo(np.float32).eps*np.maximum(abs(independent),1)+16*np.finfo(np.float64).eps*magnitude
    require(np.all(abs(independent-actual)<=bound),'Independent periodic displacement outside FP bound')
    maxerr=max(maxerr,float(abs(independent-actual).max()))
    z=g.x.reshape(-1).long().numpy();features=T.tensor(lookup[z],dtype=T.float32)
    require(T.isfinite(features).all() and features.shape==(len(atoms.elements),92),'Invalid atomic features')
    physical=(g.pilot_origin==1);require(T.equal(physical,g.pilot_physical),'Wrong frozen physical gate')
    require(g.edge_index.min()>=0 and g.edge_index.max()<len(atoms.elements),'Invalid graph endpoint')
    # One shared cache is consumed by both arms. No alternative graph path exists.
    record=dict(split=part,split_index=i,material_id=mid,structure_SHA256=structure,raw_label=raw_label,label=float(normalized[i]),x=features.tolist(),edge_index=g.edge_index.tolist(),edge_attr=g.edge_attr.tolist(),origin=g.pilot_origin.tolist(),images=g.pilot_image.tolist())
    stream.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
    core_hash=stable({k:record[k] for k in ['x','edge_index','edge_attr']})
    metadata.append(dict(split=part,index=i,material_id=mid,structure_SHA256=structure,target_log10_GPa=raw_label,graph_core_SHA256=core_hash,physical_rows=int(physical.sum()),lattice_only_rows=int((g.pilot_origin==2).sum()),mixed_rows=int((g.pilot_origin==3).sum()),atoms=len(atoms.elements),edges=g.num_edges))
    ids[part].append(mid);structures[part].append(structure);nodes+=len(atoms.elements);maxnodes=max(maxnodes,len(atoms.elements));maxedges=max(maxedges,g.num_edges)
    for label in [1,2,3]:counts[str(label)]+=int((g.pilot_origin==label).sum())
    counts['recursive_graphs']+=not trace_info['effective_lattice']
    total+=1
    if total%100==0:print(json.dumps(dict(status='FULL_GRAPH_AUDIT_PROGRESS',completed=total,total=5450,split=part,index=i,elapsed_seconds=time.monotonic()-start)),flush=True)
  require(len(set(ids[part]))==COUNTS[part],'Repeated material ID within split')
  files[part]=dict(path=str(path),SHA256=sha(path),rows=COUNTS[part])
  summary[part]=dict(count=COUNTS[part],nodes=nodes,maximum_atoms=maxnodes,maximum_edges=maxedges,origin_counts=dict(counts),maximum_independent_vector_component_difference_A=maxerr,ordered_ID_SHA256=stable(ids[part]),ordered_structure_SHA256=stable(structures[part]))
 for a,b in [('train','val'),('train','test'),('val','test')]:
  require(not(set(ids[a])&set(ids[b])),'Official split ID overlap');require(not(set(structures[a])&set(structures[b])),'Official exact structure overlap')
 require(total==5450 and not T.cuda.is_initialized(),'Incomplete audit / CUDA initialization')
 with (out/'FULL_DATA_IDENTITY.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(metadata[0]));w.writeheader();w.writerows(metadata)
 report=dict(status='FULL5450_DATA_GRAPH_AUDIT_PASS',official_project='https://figshare.com/projects/Bulk_and_shear_datasets/165430',download_provenance='Researcher personally downloaded from author-designated Figshare and explicitly attested source; this CPU audit verifies contents/hashes, not independent authenticated server receipts',Figshare_file_IDs='NOT_PROVIDED',bindings=bindings,counts=COUNTS,normalization=norm,files=files,summary=summary,identity_path=str(out/'FULL_DATA_IDENTITY.csv'),identity_SHA256=sha(out/'FULL_DATA_IDENTITY.csv'),shared_Standard_DR_graph_cache=True,all5450row_exact_official_builder_provenance=True,physical_gate='origin==1;no removal of any backbone row',labels_145_other_archive_differences_retained=True,no_split_generation=True,no_data_filtering=True,no_real_model_forward=True,GPU_queried=False,CUDA_initialized=False,elapsed_seconds=time.monotonic()-start)
 write(out/'CACHE_MANIFEST.json',report)
 print(json.dumps(dict(status=report['status'],rows=total,normalization=norm,files=files,summary=summary,elapsed_seconds=report['elapsed_seconds'])),flush=True)
if __name__=='__main__':main()
