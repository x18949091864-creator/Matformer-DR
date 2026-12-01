"""Apply the historical pair routine to two authenticated export groups."""
import argparse, os
from pathlib import Path
from mp_bulk_portable.common import read, require, SEEDS, sha
from mp_bulk_portable.contracts import validate_export
from mp_bulk_portable.statistics import analyze

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-manifest',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    source=read(a.input_manifest)
    rows=[]
    from mp_bulk_portable.common import stable,write
    require(len(source['Test_identity'])==393
            and stable(source['Test_identity'])==source['Test_identity_SHA256'],'Wrong frozen Test identity')
    for role in ('left','right'):
        groups=source[role]
        require({x['binding']['seed'] for x in groups}==set(SEEDS) and len(groups)==3,'Incomplete seed group')
        for group in groups:
            directory=Path(group['path'])
            require(sha(directory/'TEST_COMPLETE.json')==group['TEST_COMPLETE_SHA256'],'Unbound export receipt')
            pred,_=validate_export(directory,group['binding'],source['Test_identity'],source['normalization'])
            rows.append([dict(r,arm='Standard' if role=='left' else 'DR') for r in pred])
    out=Path(a.output)
    analyze(rows,out)
    write(out/'ARM_ROLES.json',dict(delta='left minus right',left=source['left'][0]['binding']['arm'],right=source['right'][0]['binding']['arm'],input_manifest_SHA256=sha(a.input_manifest)))
if __name__=='__main__':main()
