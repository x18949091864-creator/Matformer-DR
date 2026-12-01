"""Formal-only provenance; pilot/control sources remain immutable."""
from pathlib import Path
from ppaic_s1_followup.runtime import *
from ppaic_s1_followup.runtime import verify_sources as parent_verify
HERE=Path(__file__).resolve().parent
BUILDER_FILES=('data.py','prepare.py')

def verify_builder():
    parent=parent_verify()
    return dict(parent=parent,builder_sources={str(HERE/n):digest(HERE/n) for n in BUILDER_FILES})

def verify_sources():
    record=parent_verify();m=read_json(HERE/'SOURCE_MANIFEST.json')
    require(digest(ROOT/'ppaic_s1_followup/SOURCE_MANIFEST.json')==m['parent_manifest_sha256'],'Control provenance changed')
    require({p.name for p in HERE.glob('*.py')}==set(m['sources']),'Unmanifested full source')
    for n,s in m['sources'].items():require(digest(HERE/n)==s,'Full source changed: '+n)
    return dict(record,full_sources=m)

def validate_full_cpu_report(path):
    p=Path(path).resolve();require(HOME in p.parents,'Saved Home CPU report required')
    v=read_json(p)
    require(v.get('status')=='PASS_FULL_ENTRY_CPU' and v.get('cpu_only') is True,'Full CPU acceptance missing')
    require(v['source_record']==verify_sources() and v['software_versions']==software_versions(),'Stale full CPU acceptance')
    require(all(v['checks'].get(k) is True for k in ('full_loader_counts_and_provenance','resume_equivalence','protocol_rejection','epoch_atomicity','retention')),
            'Incomplete full CPU checks')
    return v
