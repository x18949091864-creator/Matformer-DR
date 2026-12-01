"""Read-only wrapper around exact official builder; adds row-exact frozen DR provenance only."""
from pathlib import Path
from collections import defaultdict
import importlib.util,hashlib
import numpy as np
import torch
SNAPSHOT=Path(__file__).resolve().parents[1]/'official_source_snapshot/matformer/graphs.py'
EXPECTED='eefc968740ba86490c7711086dff802949e1fff069d0c5b716b0b004885e9142'
ARGS=dict(neighbor_strategy='k-nearest',cutoff=8.0,max_neighbors=12,use_canonize=True,use_lattice=True,use_angle=False,atom_features='atomic_number',compute_line_graph=False)
IMAGES=((0,0,1),(0,1,0),(1,0,0),(0,1,1),(1,0,1),(1,1,0))
OFFICIAL=None
def official():
 global OFFICIAL
 if OFFICIAL is None:
  assert hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()==EXPECTED
  spec=importlib.util.spec_from_file_location('bulk_official_graphs_readonly',SNAPSHOT)
  m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);OFFICIAL=m
 return OFFICIAL
class NeighborTrace:
 def __init__(self,atoms):self.atoms=atoms;self.calls=[]
 def __getattr__(self,n):return getattr(self.atoms,n)
 def get_all_neighbors(self,r):
  if len(self.calls)>=8:raise RuntimeError('CPU diagnostic recursion cap; no replacement')
  result=self.atoms.get_all_neighbors(r=r);self.calls.append((float(r),result));return result
def trace(atoms):
 m=official();proxy=NeighborTrace(atoms)
 graph=m.PygGraph.atom_dgl_multigraph(proxy,**ARGS)
 assert proxy.calls
 # Original recursion omits use_lattice and defaults it to False. Do not repair the benchmark.
 effective_lattice=len(proxy.calls)==1
 replay=defaultdict(set);labels=defaultdict(int)
 for site,neighbors in enumerate(proxy.calls[-1][1]):
  ordered=sorted(neighbors,key=lambda n:n[2]);assert len(ordered)>=12
  radius=ordered[11][2]
  for n in ordered:
   if n[2]<=radius:
    src,dst,zero,image=m.canonize_edge(site,n[1],(0,0,0),tuple(n[3]))
    assert all(np.isfinite(v) and int(v)==v for v in image)
    image=tuple(int(v) for v in image)
    replay[(src,dst)].add(image);labels[(src,dst,image)]|=1
  if effective_lattice:
   for image in IMAGES:replay[(site,site)].add(image);labels[(site,site,image)]|=2
 u,v,r=m.build_undirected_edgedata(atoms,replay)
 if not torch.equal(graph.edge_index,torch.stack((u,v))) or not torch.equal(graph.edge_attr,r):raise RuntimeError('Provenance replay differs; no attribution allowed')
 origins=[];images=[]
 for (src,dst),shifts in replay.items():
  for image in shifts:
   kind=labels[(src,dst,image)];assert kind in [1,2,3]
   origins.extend([kind,kind]);images.extend([list(image),list(-np.array(image))])
 assert len(origins)==graph.num_edges
 graph.pilot_origin=torch.tensor(origins,dtype=torch.long)
 graph.pilot_image=torch.tensor(np.array(images),dtype=torch.long)
 # Preserve the actual frozen eligibility rule. Mixed provenance remains in the backbone but is not DR eligible.
 graph.pilot_physical=graph.pilot_origin==1
 graph.pilot_geo=torch.zeros((graph.num_edges,1),dtype=graph.edge_attr.dtype)
 graph.pilot_gate=torch.zeros(graph.num_edges,dtype=graph.edge_attr.dtype)
 return graph,dict(row_exact_replay=True,neighbor_search_radii=[p[0] for p in proxy.calls],effective_lattice=effective_lattice,physical=int((graph.pilot_origin==1).sum()),lattice_only=int((graph.pilot_origin==2).sum()),mixed=int((graph.pilot_origin==3).sum()),edges=graph.num_edges)
