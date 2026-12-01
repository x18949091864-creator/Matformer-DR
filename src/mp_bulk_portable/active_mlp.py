"""Independent Active-MLP: only the five live lin_msg_update modules are replaced."""
import torch
from torch import nn
from ppaic_s1_pilot.runtime import legacy_modules
Standard, StandardConfig, _ = legacy_modules()
WIDTHS = (230, 230, 230, 230, 229)
STANDARD_COUNT = 2880641
DR_COUNT = 3026881
ACTIVE_COUNT = 3026942

class ActiveMLP(Standard):
    def __init__(self, config):
        if isinstance(config, dict):
            config = StandardConfig(**config)
        if not (config.conv_layers == 5 and config.node_features == 128
                and config.node_layer_head == 4 and config.edge_layers == 0
                and not config.use_angle and not config.angle_lattice):
            raise RuntimeError("Wrong frozen Standard configuration")
        super().__init__(config)
        baseline = sum(p.numel() for p in self.parameters())
        if baseline != STANDARD_COUNT:
            raise RuntimeError(f"Standard count mismatch: {baseline} != {STANDARD_COUNT}")
        for layer, width in zip(self.att_layers, WIDTHS):
            old = layer.lin_msg_update
            if type(old) is not nn.Linear or (old.in_features, old.out_features) != (384, 384):
                raise RuntimeError("Unexpected live message update; refusing approximation")
            layer.lin_msg_update = nn.Sequential(
                nn.Linear(384, width), nn.SiLU(), nn.Linear(width, 384))
        count = sum(p.numel() for p in self.parameters())
        if count != ACTIVE_COUNT:
            raise RuntimeError(f"Active count mismatch: {count} != {ACTIVE_COUNT}")
        if any("geometry_residual" in n for n, _ in self.named_parameters()):
            raise RuntimeError("DR branch must not exist in Active-MLP")

def parameter_report(model):
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "message_mlp": [sum(p.numel() for p in layer.lin_msg_update.parameters())
                        for layer in model.att_layers],
        "widths": list(WIDTHS),
        "allocated_count_includes_original_unused_baseline_modules": True,
        "new_MLP_activity_requires_forward_backward_acceptance": True}
