from pathlib import Path
from ppaic_s1_pilot.runtime import *
from ppaic_s1_pilot.runtime import verify_sources as original_verify
HERE=Path(__file__).resolve().parent

def verify_sources():
    original=original_verify(); extension=read_json(HERE/'SOURCE_MANIFEST.json')
    require(digest(ROOT/'ppaic_s1_pilot/SOURCE_MANIFEST.json')==extension['parent_manifest_sha256'],'Parent manifest changed')
    require({p.name for p in HERE.glob('*.py')}==set(extension['sources']),'Unmanifested extension source')
    for name,sha in extension['sources'].items():
        require(digest(HERE/name)==sha,'Extension source changed: '+name)
    return dict(original,extension=extension)

def validate_extension_report(path):
    p=Path(path).resolve();require(HOME in p.parents and p.is_file(),'Saved Home extension report required')
    v=read_json(p)
    require(v['status']=='PASS' and v['cpu_only'] is True,'Extension CPU checks not passed')
    require(v['source_record']==verify_sources(),'Stale extension report')
    require(v['software_versions']==software_versions(),'Extension software changed')
    return v
