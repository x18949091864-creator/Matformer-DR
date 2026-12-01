"""Independent no-direct-radial endpoint-product control; frozen sources untouched.

Load only AFTER the frozen CPU bootstrap for acceptance. No training launcher.
Direct r_e input is replaced by h_i * h_j; backbone remains radial as before.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ppaic_s1_full.multiseed.model import Pilot as FrozenPilot

CONTROL_ID='DR-EndpointProduct-NoDirectRadial-v1'

class EndpointProductLinear(nn.Module):
    """Retain the original parameters/names without consuming any RNG draws."""
    def __init__(self,old):
        super().__init__()
        if old.in_features!=385 or old.out_features!=32:
            raise RuntimeError('Frozen [128,128,128,1] -> 32 contract required')
        self.in_features=old.in_features;self.out_features=old.out_features
        self.weight=old.weight;self.bias=old.bias

    def forward(self,features):
        if features.shape[-1]!=385:raise RuntimeError('Wrong residual input width')
        target=features[...,:128];source=features[...,128:256]
        # No z_e read, no distance, angle, origin, labels, random noise or learned
        # extra mapping. All 128 replacement columns are endpoint interactions.
        replacement=target*source
        inputs=torch.cat((features[...,:256],replacement,features[...,384:]),dim=-1)
        return F.linear(inputs,self.weight,self.bias)

class Pilot(FrozenPilot):
    def __init__(self,model_config,training_seed):
        super().__init__('dr',model_config,training_seed)
        rng=torch.get_rng_state().clone()
        for layer in self.backbone.att_layers:
            layer.geometry_residual[0]=EndpointProductLinear(layer.geometry_residual[0])
        if not torch.equal(rng,torch.get_rng_state()):
            raise RuntimeError('Control replacement consumed RNG')
        self.experiment_arm=CONTROL_ID
        self.capacity_control_id=CONTROL_ID

def assert_protocol_identity(actual,expected):
    """Design-level rejection helper; NOT a complete checkpoint/resume loader."""
    if actual!=expected or actual.get('arm')!=CONTROL_ID:
        raise RuntimeError('Foreign control/seed/data/protocol identity')
