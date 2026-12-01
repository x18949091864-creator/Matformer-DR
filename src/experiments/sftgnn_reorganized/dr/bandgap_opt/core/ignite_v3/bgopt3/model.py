"""Frozen DR and unchanged original Matformer A0; no Home Python code imports."""
from .runtime import require,ARMS,SEEDS
from ppaic_s1_full.multiseed.model import Pilot as FrozenDR,residual_seed
from ppaic_s1_pilot.model import Pilot as FrozenA0,parameter_report,OriginalMatformer
class Pilot:
    def __new__(cls,arm,model_config,training_seed):
        require(arm in ARMS and training_seed in SEEDS,'Only paired DR/A0 seeds')
        if arm=='dr':return FrozenDR('dr',model_config,training_seed)
        m=FrozenA0('A0',model_config)
        require(type(m.backbone) is OriginalMatformer,'A0 backbone must be the original Matformer class')
        require(not any('geometry_residual' in n for n,_ in m.named_parameters()),'A0 unexpectedly enhanced')
        return m
