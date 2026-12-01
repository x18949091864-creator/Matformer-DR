"""Signature adapter for the exact SHA-bound previously CPU-accepted design."""
import importlib.util
from .runtime import DESIGN,CODE,ARM,verify_sources,require
verify_sources()
_spec=importlib.util.spec_from_file_location('_ep_capacity_design',CODE/'capacity_model.py')
_design=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_design)
from ppaic_s1_pilot.model import parameter_report
from ppaic_s1_full.multiseed.model import residual_seed

class Pilot(_design.Pilot):
    def __init__(self,arm,model_config,training_seed):
        require(arm==ARM,'Only EP-Control model allowed')
        super().__init__(model_config,training_seed)
