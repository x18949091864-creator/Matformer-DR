"""Signature only: reuse immutable EP model, without FE trainer/dependencies."""
import importlib.util
from .runtime import CODE,ARM,require,verify_sources,read_json
from ppaic_s1_pilot.model import parameter_report
from ppaic_s1_full.multiseed.model import residual_seed
record=verify_sources()['full_sources']['reused_model']
require(len(record)==1,'Exactly one frozen EP model required')
MODEL_PATH=next(iter(record))
_spec=importlib.util.spec_from_file_location('_epbg3_capacity_design',MODEL_PATH)
_design=importlib.util.module_from_spec(_spec)
import sys
sys.modules[_spec.name]=_design
_spec.loader.exec_module(_design)
class Pilot(_design.Pilot):
    def __init__(self,arm,model_config,training_seed):
        require(arm==ARM,'Only EP Bandgap model')
        super().__init__(model_config,training_seed)
