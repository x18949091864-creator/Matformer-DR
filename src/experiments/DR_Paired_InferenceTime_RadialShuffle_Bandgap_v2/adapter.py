"""Alias the hash-frozen v1 adapter. No algorithm or model implementation changes."""
from common import HERE,read,load_module
import pathlib
p=read(HERE/'PROTOCOL.json')
frozen=load_module('paired_v2_frozen_bandgap_adapter',pathlib.Path(p['p2_dir'])/'adapter.py')
Adapter=frozen.Adapter
OriginalDR=frozen.OriginalDR
FEAdapter=frozen.FEAdapter
