"""Necessary isolated CPU correctness checks; never executes training entry."""
import gzip,hashlib,json,pathlib,sys
from run import HERE,ROOT,read,graph,verify,setup_cpu
T=setup_cpu()
from torch_geometric.data import Batch,Data
from model import RadialShuffleDR,OriginalDR
from ppaic_s1_pilot.runtime import cpu_seed
T.set_num_threads(1)
config=read(HERE/'seed_123.json');cache=pathlib.Path(config['cache']);cfg=read(cache/'prepared.json')['config']['model']
samples=[]
with gzip.open(cache/'graphs.jsonl.gz','rt') as f:
 for i,line in enumerate(f):
  v=json.loads(line);samples.append(graph(v,T))
  if len(samples)==4:break
# Independent synthetic example covers physical self/image edges, artificial
# self-edges and both direction rows without interpreting src!=dst as origin.
toy=Data(x=T.randn(4,92),edge_index=T.tensor([[0,1,0,0,2,3,2,2],[1,0,0,0,3,2,2,2]]),edge_attr=T.tensor([[1.,0,0],[-1.,0,0],[2.,0,0],[-2.,0,0],[3.,0,0],[-3.,0,0],[4.,0,0],[-4.,0,0]]),pilot_physical=T.tensor([True]*4+[False]*4),pilot_geo=T.zeros(8,1),pilot_gate=T.zeros(8),shuffle_id=T.tensor([999999]))
g=Batch.from_data_list(samples[:2]+[toy]);snapshot={n:getattr(g,n).clone() for n in ('x','edge_index','edge_attr','pilot_physical')}
results=[]
for seed in (42,123,3407):
 cpu_seed(seed);original=OriginalDR('dr',cfg,seed)
 cpu_seed(seed);m=RadialShuffleDR(cfg,seed)
 assert list(original.state_dict())==list(m.state_dict())
 assert all(T.equal(v,m.state_dict()[n]) for n,v in original.state_dict().items())
 assert sum(p.numel() for p in original.parameters())==sum(p.numel() for p in m.parameters())==3026881
 m.eval();original.eval();m.shuffle_enabled=False
 assert T.equal(m(g),original(g))
 m.shuffle_enabled=True;global_before=T.get_rng_state().clone();m.train();p,_=m.make_plan(g);assert T.equal(global_before,T.get_rng_state())
 selected=g.pilot_physical.nonzero().flatten();s=selected[p]
 eb=g.batch[g.edge_index[0]]
 assert T.equal(eb[selected],eb[s])
 # Check reciprocal preservation directly, independently of production planner.
 inv={int(v):int(s[i]) for i,v in enumerate(selected)}
 for row,source in inv.items():assert inv[row^1]==(source^1)
 assert sorted(s.tolist())==selected.tolist()
 features=T.randn(len(selected),385);m._permutation=p
 changed=m._shuffle_input(None,(features,))[0];m._permutation=None
 assert T.equal(changed[:,:256],features[:,:256]) and T.equal(changed[:,384:],features[:,384:])
 assert T.equal(changed[:,256:384],features[p,256:384])
 assert sorted(map(tuple,changed[:,256:384].tolist()))==sorted(map(tuple,features[:,256:384].tolist()))
 m.eval();p1,_=m.make_plan(g);p2,_=m.make_plan(g);assert T.equal(p1,p2)
 # Same graph's eval pairing is independent of its position in a batch.
 singleton=Batch.from_data_list([samples[0]]);ps,_=m.make_plan(singleton)
 count=int(samples[0].pilot_physical.sum());assert T.equal(p1[:count],ps)
 m.train();opt=T.optim.AdamW(m.parameters(),lr=.001);grads=[]
 for _ in range(2):
  opt.zero_grad();out=m(g);loss=(out-T.tensor([.1,.2,.3])).square().mean();assert T.isfinite(out).all() and T.isfinite(loss)
  loss.backward();assert all(v.grad is None or T.isfinite(v.grad).all() for v in m.parameters())
  grads.append(sum(float(layer.geometry_residual[0].weight.grad[:,256:384].abs().sum()) for layer in m.backbone.att_layers));opt.step()
 assert grads[0]==0 and grads[1]>0
 assert all(T.equal(getattr(g,n),v) for n,v in snapshot.items())
 bad=g.clone();bad.edge_attr[1,0]+=.01
 try:m.make_plan(bad)
 except RuntimeError:pass
 else:raise AssertionError('Corrupt reciprocal graph accepted')
 results.append(dict(seed=seed,parameters=3026881,initial_state_equal=True,disabled_output_equal=True,forward_backward_finite=True,radial_gradient_sum=grads,graph_integrity=True,eval_reproducible=True,global_rng_unchanged_by_shuffle=True))
print(json.dumps(dict(status='PASS',cpu_only=True,results=results,real_graphs=len(samples),source_manifest_sha256=verify()),indent=2))
