"""Training-seed controlled DR/Mask; seed123 exactly reproduces frozen initialization."""
import torch
from ppaic_s1_full.original_protocol.model import Pilot as FrozenDense
from ppaic_s1_pilot.model import GeometryConv,parameter_report
from ppaic_s1_full.radial_ablation.model import NoDirectRadialLinear

ARMS=('dr','mask')

def residual_seed(training_seed):
    # Compatibility anchor, not another tunable hyperparameter. At123 this is
    # the frozen branch stream; at42/3407 the entire initialization varies.
    return 20261021 + int(training_seed) - 123

class Pilot(FrozenDense):
    def __init__(self,arm,model_config,training_seed):
        if arm not in ARMS or training_seed not in (42,123,3407,2025):
            raise RuntimeError('Unsupported predeclared model/training seed')
        super().__init__('A2-Dense-Radial-Control',model_config)
        self.experiment_arm=arm;self.training_seed=training_seed
        rng=torch.get_rng_state()
        try:
            torch.random.default_generator.manual_seed(residual_seed(training_seed))
            # Replaying the original GeometryConv construction preserves its
            # RNG draw order. Only its residual is transferred; backbone
            # initialization from the main training seed is untouched.
            for layer in self.backbone.att_layers:
                branch=GeometryConv(in_channels=128,out_channels=128,heads=4,edge_dim=128)
                layer.geometry_residual=branch.geometry_residual
            if arm=='mask':
                for layer in self.backbone.att_layers:
                    old=layer.geometry_residual[0]
                    replacement=NoDirectRadialLinear(385,32)
                    replacement.load_state_dict(old.state_dict(),strict=True)
                    replacement.train(old.training)
                    layer.geometry_residual[0]=replacement
        finally:
            torch.set_rng_state(rng)
