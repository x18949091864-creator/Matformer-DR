"""Backward-compatible DR subclass: only the exclusive residual radial slot is zeroed."""
import torch
from ppaic_s1_full.multiseed.model import Pilot as OriginalDR
def mask_features(features,channels,enabled):
 if not enabled:return features
 if features.ndim!=2 or features.shape[1]!=3*channels+1:raise RuntimeError('Residual input contract changed')
 return torch.cat((features[:,:2*channels],torch.zeros_like(features[:,2*channels:3*channels]),features[:,3*channels:]),dim=-1)
class DRMask(OriginalDR):
 def __init__(self,model_config,training_seed,dr_radial_mask=False):
  super().__init__('dr',model_config,training_seed)
  self.dr_radial_mask=bool(dr_radial_mask)
  self._mask_handles=[]
  for layer in self.backbone.att_layers:
   channels=layer.out_channels
   def hook(module,args,c=channels):
    if not self.dr_radial_mask:return None
    return (mask_features(args[0],c,True),)
   self._mask_handles.append(layer.geometry_residual[0].register_forward_pre_hook(hook))
