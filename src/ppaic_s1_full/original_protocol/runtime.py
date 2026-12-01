from pathlib import Path
from ppaic_s1_pilot.runtime import *
from ppaic_s1_full.runtime import verify_sources as frozen_verify
HERE=Path(__file__).resolve().parent

def verify_sources():
    frozen=frozen_verify();m=read_json(HERE/'SOURCE_MANIFEST.json')
    require(digest(ROOT/'ppaic_s1_full/SOURCE_MANIFEST.json')==m['frozen_manifest_sha256'],'Frozen full manifest changed')
    require({p.name for p in HERE.glob('*.py')}==set(m['sources']),'Unmanifested original-protocol source')
    for n,s in m['sources'].items():require(digest(HERE/n)==s,'Original-protocol source changed: '+n)
    return dict(frozen,frozen_full_sources=frozen['full_sources'],full_sources=m)

def verify_builder():
    frozen=frozen_verify()
    return dict(frozen=frozen,builder_sources={str(HERE/n):digest(HERE/n) for n in ('data.py','prepare.py')})

def validate_full_cpu_report(path):
    v=read_json(path)
    require(HOME in Path(path).resolve().parents,'Home CPU evidence required')
    require(v['status']=='PASS_ORIGINAL_PROTOCOL_MIN_CPU' and v['cpu_only'] is True,'Original protocol CPU check missing')
    require(v['source_record']==verify_sources() and v['software_versions']==software_versions(),'Stale original protocol CPU evidence')
    return v
