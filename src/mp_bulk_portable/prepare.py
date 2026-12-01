"""Bind local external raw data and graph cache to this code archive."""
import argparse, gzip, hashlib, sys
from pathlib import Path
from .common import HERE, ROOT, ARMS, SEEDS, read, write, require, sha, configuration

def verify_cache(raw_dir, cache_manifest):
    repository=HERE.parents[1]
    frozen=read(repository/'manifests/MP_BULK_DATA_IDENTITY.json')
    raw=Path(raw_dir).resolve()
    manifest=Path(cache_manifest).resolve()
    for item in frozen['bindings'].values():
        require(sha(raw/item['name'])==item['SHA256'],'Raw data identity mismatch')
    cache=read(manifest)
    require(cache['normalization']==frozen['normalization'] and cache['counts']==frozen['counts'],'Dataset dimensions or normalization mismatch')
    require(sha(cache['identity_path'])==frozen['identity_SHA256'],'Ordered graph row identity differs')
    for part in ('train','val','test'):
        for key,digest in frozen['ordered'][part].items():
            require(cache['summary'][part][key]==digest,'Ordered data split differs')
        entry=cache['files'][part]
        require(sha(entry['path'])==entry['SHA256'],'Graph cache changed')
        payload=hashlib.sha256()
        with gzip.open(entry['path'],'rb') as stream:
            for block in iter(lambda:stream.read(1048576),b''):
                payload.update(block)
        require(payload.hexdigest()==frozen['ordered_graph_payload_SHA256'][part],
                'Ordered frozen graph payload differs: '+part)
    return cache

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw-dir',required=True)
    p.add_argument('--cache-manifest',required=True)
    args=p.parse_args()
    repository=HERE.parents[1]
    raw=Path(args.raw_dir).resolve()
    manifest=Path(args.cache_manifest).resolve()
    frozen=read(repository/'manifests/MP_BULK_DATA_IDENTITY.json')
    cache=verify_cache(raw, manifest)
    protocol=repository/'configs/OFFICIAL_NUMERICAL_PROTOCOL.json'
    require(not (ROOT/'LAUNCH_PLAN.json').exists(),'Existing output plan refused')
    ROOT.mkdir(parents=True,exist_ok=True)
    source_files=read(repository/'manifests/SOURCE_HASHES.json')
    sources={str(repository/name):digest for name,digest in source_files.items()}
    for filename,digest in sources.items():
        require(sha(filename)==digest,'Portable source differs')
    sources.update({str(raw/v['name']):v['SHA256'] for v in frozen['bindings'].values()})
    acceptance=ROOT/'PRELAUNCH.json'
    plan=dict(python=sys.executable,protocol=str(protocol),protocol_SHA256=sha(protocol),
              cache_manifest=str(manifest),cache_manifest_SHA256=sha(manifest),
              code_manifest_SHA256=sha(HERE/'CODE_MANIFEST.json'),sources=sources, historical_configs={},task_configs={})
    for arm in ARMS:
        for seed in SEEDS:
            key=f'{arm}_seed{seed}'
            plan['historical_configs'][key]=str(repository/'configs'/(key+'.json'))
    config_root=ROOT/'configs';config_root.mkdir()
    pending={}
    for arm in ARMS:
        for seed in SEEDS:
            key=f'{arm}_seed{seed}';cfg=configuration(plan,arm,seed,cache)
            filename=config_root/(key+'.json');write(filename,cfg)
            pending[key]=dict(path=str(filename),SHA256=sha(filename))
    plan['task_configs']=pending
    write(acceptance, dict(status='READY_FOR_MANUAL_LAUNCH', scope='Data and source hash binding. Archived portable full GPU path still requires local validation.'))
    plan.update(acceptance=str(acceptance),acceptance_SHA256=sha(acceptance))
    write(ROOT/'LAUNCH_PLAN.json',plan)
    print(ROOT/'LAUNCH_PLAN.json')
if __name__=='__main__':main()
