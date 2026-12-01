"""Two unchanged models behind the same graph-only training interface."""
import torch
from matformer.models.pyg_att import Matformer,MatformerConfig
from ppaic_s1_full.multiseed.model import Pilot as DR
class Original(torch.nn.Module):
 def __init__(self,cfg):
  super().__init__();self.backbone=Matformer(MatformerConfig(**cfg))
 def forward(self,g):return self.backbone((g,None,None))
def make(kind,cfg,seed):
 if kind=='Matformer':return Original(cfg)
 if kind=='DR':return DR('dr',cfg,seed)
 raise RuntimeError('Unknown model')
