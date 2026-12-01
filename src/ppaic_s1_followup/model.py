"""Dense eligible radial residual: exact missing matched control."""
import torch
from ppaic_s1_pilot.model import Pilot as FrozenPilot, parameter_report
from ppaic_s1_pilot.runtime import require
ARM='A2-Dense-Radial-Control'
class Pilot(FrozenPilot):
    def __init__(self,arm,model_config):
        require(arm in (ARM,'A0','A2-Control'),'Unsupported follow-up arm')
        super().__init__('A2-Control' if arm==ARM else arm,model_config)
        self.arm=arm
    def forward(self,graph):
        if self.arm!=ARM or not self.geometry_enabled:return super().forward(graph)
        require(graph.x.shape[1]==92 and graph.edge_attr.shape[1]==3,'Unexpected graph features')
        require(graph.pilot_geo.shape==(graph.num_edges,1) and graph.pilot_physical.shape==(graph.num_edges,), 'Geometry/eligibility shape differs')
        # Only d_e -> 0 differs from frozen A2-Control. No cached gate values read.
        geo=torch.zeros((graph.num_edges,1),dtype=graph.edge_attr.dtype,device=graph.edge_attr.device)
        gate=graph.pilot_physical.to(geo.dtype)
        try:
            for layer in self.backbone.att_layers:
                require(layer.context is None,'Reentrant convolution unsupported')
                layer.context=(geo,gate)
            return self.backbone((graph,None,None))
        finally:
            for layer in self.backbone.att_layers:layer.context=None
