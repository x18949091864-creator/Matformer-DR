import json
from pathlib import Path

def make(recipe, config, seed):
    """Construct the original model class for one authenticated source recipe."""
    if recipe.startswith("bulk_"):
        from mp_bulk_portable.data import model
        return model(recipe.removeprefix("bulk_"))
    if recipe == "standard":
        from matformer.models.pyg_att import Matformer, MatformerConfig
        return Matformer(MatformerConfig(**config))
    if recipe == "mp_standard":
        from experiments.MP_FE_FiveTask_Batch32_v1.models import Original
        return Original(config)
    if recipe == "jarvis_active":
        from experiments.DR_Stage18_Active_MLP_Capacity_v1.active_mlp import ActiveMLP
        return ActiveMLP(config)
    if recipe == "jarvis_ep":
        from experiments.sftgnn_reorganized.dr.formation_energy.ablations.ep_control.capsule.capacity_model import Pilot
        return Pilot(config, seed)
    if recipe == "jarvis_shuffle":
        from experiments.DR_RadialShuffle_FE_JARVIS_v1.model import RadialShuffleDR
        return RadialShuffleDR(config, seed, enabled=True)
    if recipe == "opt_mask":
        from experiments.DR_Bandgap_Mask_v1.mask_module import DRMask
        return DRMask(config, seed, dr_radial_mask=True)
    if recipe == "opt_train_shuffle":
        from experiments.DR_Bandgap_Training_RadialShuffle_v1.shuffle_module import RadialShuffleDR
        return RadialShuffleDR(config, seed, enabled=True)
    if recipe == "jarvis_dr_original":
        from ppaic_s1_full.original_protocol.model import Pilot
        return Pilot('A2-Dense-Radial-Control', config)
    if recipe == "jarvis_mask_original":
        from ppaic_s1_full.radial_ablation.model import Pilot
        return Pilot(config)
    if recipe in ("multiseed_dr","multiseed_mask","mp_dr2025"):
        if recipe == "mp_dr2025":
            from experiments.MP_FE_FiveTask_Batch32_v1.seed2025_supplement_v1.seed2025_dr_model import Pilot
        else:
            from ppaic_s1_full.multiseed.model import Pilot
        return Pilot("mask" if recipe == "multiseed_mask" else "dr", config, seed)
    raise ValueError("No authenticated model recipe: " + recipe)

def forward(model, recipe, graph):
    if recipe == "standard" or recipe == "jarvis_active" or recipe.startswith("bulk_"):
        return model((graph, None, None))
    return model(graph)

def frozen_config():
    path = Path(__file__).resolve().parents[1] / "mp_bulk_portable" / "MODEL_CONFIG.json"
    return json.loads(path.read_text())
