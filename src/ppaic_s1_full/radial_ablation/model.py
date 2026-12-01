"""One-factor ablation of the DIRECT radial input to Dense residuals only."""
import torch
from torch import nn
from torch.nn import functional as F
from ppaic_s1_full.original_protocol.model import Pilot as FrozenDense
from ppaic_s1_pilot.model import parameter_report

ABLATION_ID = 'Dense-NoDirectRadial'
DENSE_ARM = 'A2-Dense-Radial-Control'


class NoDirectRadialLinear(nn.Linear):
    """Same named parameters/shapes; mask only z_e in [h_i,h_j,z_e,0]."""
    def forward(self, features):
        if self.in_features != 385 or features.shape[-1] != 385:
            raise RuntimeError('Frozen [128,128,128,1] residual layout required')
        masked = torch.cat((features[..., :256],
                            torch.zeros_like(features[..., 256:384]),
                            features[..., 384:]), dim=-1)
        return F.linear(masked, self.weight, self.bias)


class Pilot(FrozenDense):
    """Model adapter only, not a training entry or resume-compatible Dense arm.

    self.arm retains the parent's INTERNAL dispatch token. A future independent
    run protocol must record ablation_id; frozen run_dense.py must not be used.
    """
    def __init__(self, model_config):
        super().__init__(DENSE_ARM, model_config)
        self.ablation_id = ABLATION_ID
        # Replacements must not alter subsequent shuffle/initialization RNG.
        rng = torch.get_rng_state()
        try:
            for layer in self.backbone.att_layers:
                old = layer.geometry_residual[0]
                if old.in_features != 385 or old.out_features != 32:
                    raise RuntimeError('Frozen residual architecture changed')
                new = NoDirectRadialLinear(385, 32, bias=old.bias is not None)
                new.load_state_dict(old.state_dict(), strict=True)
                new.train(old.training)
                layer.geometry_residual[0] = new
        finally:
            torch.set_rng_state(rng)
