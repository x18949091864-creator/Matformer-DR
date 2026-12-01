"""Independent A0/A2/control wrappers around the unchanged five-layer baseline."""
import torch
from torch import nn
from torch import Tensor
from torch_geometric.typing import OptTensor
from typing import Optional
from .runtime import legacy_modules, require

OriginalMatformer, OriginalConfig, OriginalConv = legacy_modules()
ARMS = ('A0', 'A2', 'A2-Control', 'A2-Radial-Control')


class GeometryConv(OriginalConv):
    """F is unchanged; one zero-initialized scalar-geometry residual follows F."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        c = self.out_channels
        self.geometry_residual = nn.Sequential(nn.Linear(3 * c + 1, 32), nn.SiLU(),
                                               nn.Linear(32, self.heads * c))
        nn.init.zeros_(self.geometry_residual[-1].weight)
        nn.init.zeros_(self.geometry_residual[-1].bias)
        self.context = None
        self.inputs = None

    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=None):
        self.inputs = (x, edge_index, edge_attr)
        try:
            return super().forward(x, edge_index, edge_attr, return_attention_weights)
        finally:
            self.inputs = None

    def message(self, query_i: Tensor, key_i: Tensor, key_j: Tensor, value_j: Tensor,
                value_i: Tensor, edge_attr: OptTensor, index: Tensor, ptr: OptTensor,
                size_i: Optional[int]) -> Tensor:
        result = super().message(query_i, key_i, key_j, value_j, value_i,
                                 edge_attr, index, ptr, size_i)
        if self.context is None:
            return result
        geo, gate = self.context
        x, endpoints, z = self.inputs
        selected = (gate > 0).nonzero(as_tuple=False).flatten()
        if selected.numel() == 0:
            return result
        src, dst = endpoints[:, selected]
        features = torch.cat((x[dst], x[src], z[selected], geo[selected]), dim=-1)
        residual = self.geometry_residual(features).view(-1, self.heads, self.out_channels)
        residual = residual * gate[selected, None, None]
        # Multiplicity stays explicit: every original row is still present.
        return result.index_add(0, selected, residual)


class Pilot(nn.Module):
    def __init__(self, arm, model_config):
        super().__init__()
        require(arm in ARMS, 'Unknown arm')
        config = OriginalConfig(**model_config)
        require(config.conv_layers == 5 and config.node_features == 128
                and config.node_layer_head == 4 and not config.use_angle
                and not config.angle_lattice, 'Frozen non-angle baseline required')
        self.arm = arm
        self.geometry_enabled = arm != 'A0'
        self.backbone = OriginalMatformer(config)
        if arm != 'A0':
            state = torch.get_rng_state()
            torch.random.default_generator.manual_seed(20261021)
            try:
                layers = []
                for old in self.backbone.att_layers:
                    layer = GeometryConv(in_channels=128, out_channels=128, heads=4, edge_dim=128)
                    missing, unexpected = layer.load_state_dict(old.state_dict(), strict=False)
                    require(not unexpected and all(k.startswith('geometry_residual.') for k in missing),
                            'Backbone state copy differs')
                    layers.append(layer)
                self.backbone.att_layers = nn.ModuleList(layers)
            finally:
                torch.set_rng_state(state)

    def forward(self, graph):
        require(graph.x.shape[1] == 92 and graph.edge_attr.shape[1] == 3, 'Unexpected graph features')
        if self.arm == 'A0' or not self.geometry_enabled:
            return self.backbone((graph, None, None))
        require(graph.pilot_geo.shape == (graph.num_edges, 1)
                and graph.pilot_gate.shape == (graph.num_edges,), 'Geometry dimensions differ')
        geo = graph.pilot_geo
        gate = graph.pilot_gate
        if self.arm == 'A2-Control':
            gate = graph.pilot_physical.to(geo.dtype)
        elif self.arm == 'A2-Radial-Control':
            geo = torch.zeros_like(geo)
        try:
            for layer in self.backbone.att_layers:
                require(layer.context is None, 'Reentrant geometry convolution unsupported')
                layer.context = (geo, gate)
            return self.backbone((graph, None, None))
        finally:
            for layer in self.backbone.att_layers:
                layer.context = None


def parameter_report(model):
    total = sum(p.numel() for p in model.parameters())
    residual = sum(p.numel() for n, p in model.named_parameters() if 'geometry_residual.' in n)
    return dict(total=total, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                residual=residual, backbone=total - residual,
                note='Trainable is allocation, not proof every parameter participates; original unused modules retained')
