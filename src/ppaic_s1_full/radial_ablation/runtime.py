"""Independent training provenance. Original cache/CPU builder evidence is unchanged."""
from pathlib import Path
from ppaic_s1_pilot.runtime import *
from ppaic_s1_full.original_protocol.runtime import verify_sources as original_verify
HERE=Path(__file__).resolve().parent
ARM='Dense-NoDirectRadial'
SCHEMA='ppaic_original_direct_radial_mask_rolling_v1'

def verify_sources():
    parent=original_verify();m=read_json(HERE/'SOURCE_MANIFEST.json')
    require(digest(ROOT/'ppaic_s1_full/original_protocol/SOURCE_MANIFEST.json')==m['parent_manifest_sha256'],'Original Dense manifest changed')
    require({p.name for p in HERE.glob('*.py')}==set(m['sources']),'Unmanifested ablation source')
    for n,sha in m['sources'].items():require(digest(HERE/n)==sha,'Ablation source changed: '+n)
    for n,sha in m.get('assets',{}).items():require(digest(HERE/n)==sha,'Launch asset changed: '+n)
    return dict(parent,original_protocol_sources=parent['full_sources'],full_sources=m)

def validate_full_cpu_report(path):
    p=Path(path).resolve();require(HOME in p.parents,'Home CPU report required')
    r=read_json(p)
    require(r['status']=='PASS_RADIAL_TRAINING_CPU' and r['cpu_only'],'Missing independent training acceptance')
    require(r['source_record']==verify_sources() and r['software_versions']==software_versions(),'Stale ablation CPU report')
    for key in ('cache_protocol','initialization_match','resume_equivalence','protocol_rejection','epoch_atomicity','retention','mask_gradient','entry_guards'):
        require(r['checks'].get(key) is True,'Missing CPU acceptance: '+key)
    return r
