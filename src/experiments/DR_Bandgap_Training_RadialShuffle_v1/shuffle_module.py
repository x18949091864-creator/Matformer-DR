"""Graph-local reciprocal-pair radial mismatch; original backbone is untouched."""
import hashlib
import torch
from ppaic_s1_full.multiseed.model import Pilot as OriginalDR

class RadialShuffleDR(OriginalDR):
    def __init__(self, config, seed, enabled=True):
        super().__init__('dr', config, seed)
        self.shuffle_enabled=enabled
        self.shuffle_seed=int(seed)
        self.shuffle_rng=torch.Generator(device='cpu')
        self.shuffle_rng.manual_seed(int.from_bytes(hashlib.sha256(f'RS-training-v1:{seed}'.encode()).digest()[:8],'big')%(2**63-1))
        self._permutation=None
        self.last_plan=None
        for layer in self.backbone.att_layers:
            layer.geometry_residual[0].register_forward_pre_hook(self._shuffle_input)

    def _shuffle_input(self, module, args):
        if self._permutation is None:return args
        f=args[0]
        if f.shape[1]!=385 or len(f)!=len(self._permutation):raise RuntimeError('Residual input contract changed')
        # Only an independent branch input is replaced. This indexed copy is
        # differentiable back to the original embedded radial vectors.
        p=self._permutation.to(f.device)
        return (torch.cat((f[:,:256],f[p,256:384],f[:,384:]),dim=-1),)

    def make_plan(self,g):
        ei=g.edge_index.detach().cpu(); ea=g.edge_attr.detach().cpu()
        eligible=g.pilot_physical.detach().cpu().bool()
        node_batch=getattr(g,'batch',None)
        node_batch=torch.zeros(g.num_nodes,dtype=torch.long) if node_batch is None else node_batch.detach().cpu()
        eb=node_batch[ei[0]]
        if not torch.equal(eb,node_batch[ei[1]]):raise RuntimeError('Cross-graph edge')
        selected=eligible.nonzero().flatten(); inverse={int(v):i for i,v in enumerate(selected)}
        plan=torch.arange(len(selected)); stats=[]
        ids=getattr(g,'shuffle_id',None)
        if ids is None:raise RuntimeError('Stable raw-position shuffle_id required')
        ids=ids.detach().cpu().reshape(-1)
        for graph_id in range(int(node_batch.max())+1):
            all_edges=(eb==graph_id).nonzero().flatten()
            if len(all_edges)%2:raise RuntimeError('Original reciprocal row count is odd')
            a=all_edges[::2];b=all_edges[1::2]
            if not (torch.equal(ei[0,a],ei[1,b]) and torch.equal(ei[1,a],ei[0,b]) and torch.equal(ea[a],-ea[b]) and torch.equal(eligible[a],eligible[b])):
                raise RuntimeError('Original builder reciprocal pairs not proven; refusing heuristic pairing')
            a=a[eligible[a]];b=b[eligible[b]]
            gen=self.shuffle_rng
            if not self.training:
                gen=torch.Generator(device='cpu')
                token=f'RS-eval-v1:{self.shuffle_seed}:{int(ids[graph_id])}'
                gen.manual_seed(int.from_bytes(hashlib.sha256(token.encode()).digest()[:8],'big')%(2**63-1))
            order=torch.randperm(len(a),generator=gen)
            for i,j in enumerate(order.tolist()):
                plan[inverse[int(a[i])]]=inverse[int(a[j])]
                plan[inverse[int(b[i])]]=inverse[int(b[j])]
            stats.append(dict(raw_pos=int(ids[graph_id]),pairs=len(a),fixed_pairs=int((order==torch.arange(len(a))).sum())))
        if sorted(plan.tolist())!=list(range(len(plan))):raise RuntimeError('Not a permutation')
        return plan,stats

    def forward(self,g):
        if not self.shuffle_enabled:return super().forward(g)
        if self._permutation is not None:raise RuntimeError('Reentrant forward unsupported')
        plan,stats=self.make_plan(g)
        self._permutation=plan
        self.last_plan=dict(permutation=plan.tolist(),graphs=stats)
        try:return super().forward(g)
        finally:self._permutation=None

SHUFFLE_CONFIG=dict(version="FE_RS_v1_exact",slots=[256,384],object="full128_RBF_vector",eligible="pilot_physical reciprocal pairs",frequency="per_forward",eval="RS-eval-v1:seed:raw_pos",shared_layers=True,fixed_points_allowed=True)
class DRShuffle(RadialShuffleDR):
 def __init__(self,config,seed,dr_radial_shuffle=False):
  super().__init__(config,seed,enabled=dr_radial_shuffle)
  self.dr_radial_shuffle=bool(dr_radial_shuffle)
