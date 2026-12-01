"""DR-All changes only the eligibility supplied to the frozen Dense Pilot."""
import copy
import torch
from torch import nn
from ppaic_s1_full.original_protocol.model import Pilot

def all_edge_gate(graph):
    """Retain physical edges and enable valid lattice and mixed-origin rows."""
    origin, images = graph.pilot_origin, graph.pilot_image
    endpoints, displacement = graph.edge_index, graph.edge_attr
    n = graph.num_edges
    if origin.shape != (n,) or images.shape != (n, 3) or displacement.shape != (n, 3) or endpoints.shape != (2, n):
        raise ValueError('Inconsistent edge provenance or displacement shape')
    if origin.dtype not in (torch.int32,torch.int64) or images.dtype not in (torch.int32,torch.int64):
        raise ValueError('Integer origin and periodic images required')
    if not bool(((origin >= 1) & (origin <= 3)).all()) or not bool(torch.isfinite(displacement).all()):
        raise ValueError('Illegal origin or nonfinite edge input')
    physical = origin == 1
    if graph.pilot_physical.dtype != torch.bool or not torch.equal(graph.pilot_physical,physical):
        raise ValueError('Historical physical gate must equal origin==1')
    same_atom = endpoints[0] == endpoints[1]
    translated = images.ne(0).any(dim=-1)
    displaced = displacement.ne(0).any(dim=-1)
    artificial = same_atom & ~translated & ~displaced
    compatible = same_atom & translated & displaced
    if bool(((~physical) & ~(compatible | artificial)).any()):
        raise ValueError('Malformed auxiliary periodic edge')
    if bool((physical & ~displaced).any()):
        raise ValueError('Malformed zero-displacement neighbor edge')
    return physical | ((~physical) & compatible)

class DRAll(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.frozen = Pilot('A2-Dense-Radial-Control',config)

    def forward(self,batch):
        return self.forward_graph(batch[0])

    def forward_graph(self,graph):
        gate = all_edge_gate(graph)
        # PyG shallow copy clones the storage object, not its tensors.
        gated_graph = copy.copy(graph)
        gated_graph.pilot_physical = gate
        return self.frozen(gated_graph)
