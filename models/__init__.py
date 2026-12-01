"""Stable model names for the publication repository."""
import _publication_bootstrap
from ppaic_s1_pilot.runtime import legacy_modules
from ppaic_s1_full.original_protocol.model import Pilot
from matformer_public.models import make, frozen_config
from ppaic_s1_pilot.model import GeometryConv

StandardMatformer, MatformerConfig, _ = legacy_modules()

def DenseRadialControl(config=None):
    """Construct the frozen dense DR model with its zero extra scalar."""
    if config is None:
        config = frozen_config()
    elif isinstance(config, MatformerConfig):
        config = config.dict()
    return Pilot("A2-Dense-Radial-Control", config)

create_model = make
__all__ = ["StandardMatformer", "MatformerConfig", "GeometryConv", "DenseRadialControl", "create_model"]
