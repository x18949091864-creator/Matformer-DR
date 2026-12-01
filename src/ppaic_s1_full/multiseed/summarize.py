"""Require exactly all three seeds and both arms; raw_pos alignment, no seed selection."""
import argparse,json,math
from .runtime import *
from .evaluate import metrics,validate_predictions

def aligned_difference(dr,mask):
    require(len(dr)==len(mask) and len({r['raw_pos'] for r in dr})==len(dr),'Invalid paired grain')
    other={r['raw_pos']:r for r in mask};require(len(other)==len(mask),'Duplicate Mask raw_pos')
    require(set(other)=={r['raw_pos'] for r in dr},'Unmatched test records')
    delta=[]
    for d in dr:
        m=other[d['raw_pos']];require(d['jid']==m['jid'] and d['target']==m['target'],'Paired targets/JIDs differ')
        delta.append(abs(m['prediction']-m['target'])-abs(d['prediction']-d['target']))
    return dict(n=len(delta),mean_Mask_minus_DR_meV=sum(delta)/len(delta)*1000,
                DR_better=sum(x>0 for x in delta),Mask_better=sum(x<0 for x in delta),equal=sum(x==0 for x in delta))

def aggregate(entries):
    require(set(entries)=={(s,a) for s in (123,42,3407) for a in ('dr','mask')},'Must include all six predeclared seed/arm results')
    import numpy as np
    perseed={};summary={}
    for seed in (123,42,3407):
        d,m=entries[(seed,'dr')],entries[(seed,'mask')]
        perseed[str(seed)]=dict(dr_validation_mae=d['validation_mae'],mask_validation_mae=m['validation_mae'],
            dr_test=metrics(d['rows']),mask_test=metrics(m['rows']),paired=aligned_difference(d['rows'],m['rows']))
    for arm in ('dr','mask'):
        vals=[entries[(s,arm)]['validation_mae'] for s in (123,42,3407)]
        tests=[metrics(entries[(s,arm)]['rows'])['mae'] for s in (123,42,3407)]
        summary[arm]=dict(seeds=[123,42,3407],n_seeds=3,validation_MAE_mean=float(np.mean(vals)),validation_MAE_std_ddof1=float(np.std(vals,ddof=1)),
                         test_MAE_mean=float(np.mean(tests)),test_MAE_std_ddof1=float(np.std(tests,ddof=1)))
    diffs=[perseed[str(s)]['paired']['mean_Mask_minus_DR_meV'] for s in (123,42,3407)]
    return dict(per_seed=perseed,summary=summary,paired_seed_differences_meV=diffs,
        paired_difference_mean_meV=float(np.mean(diffs)),paired_difference_std_ddof1_meV=float(np.std(diffs,ddof=1)),
        limitations='Three training seeds; descriptive mean/sample SD. No pooled pseudo-replication or claim that a sample bootstrap proves seed robustness.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--reports',nargs=4,required=True);p.add_argument('--output-dir',required=True);a=p.parse_args()
    source=verify_sources();meta,split=verify_cache();f=frozen_protocol();entries={};receipts=[]
    for name in a.reports:
        path=Path(name).resolve();require(HOME in path.parents,'Home evaluation report required');r=read_json(path)
        require(r['status']=='PASS_MULTISEED_EVALUATION' and r['source_record']==source,'Unverified evaluation source')
        key=(r['training_seed'],r['arm']);require(key not in entries and group_id(r['arm'],r['training_seed']) in GROUPS,'Duplicate/foreign group')
        require(r['cache_sha256']==meta['graph_cache_sha256'] and r['split_sha256']==meta['split_sha256'],'Mixed test protocol')
        require(digest(r['test_predictions'])==r['test_predictions_sha256'],'Prediction hash changed')
        rows=[json.loads(l) for l in Path(r['test_predictions']).read_text().splitlines()];require(len(rows)==5572,'Partial test result')
        entries[key]=dict(rows=rows,validation_mae=r['best_selection_validation']['mae_eV_per_atom']);receipts.append(dict(report=str(path),sha256=digest(path)))
    # Register existing seed123 artifacts read-only; never infer from rounded
    # scalar values and never overwrite their legacy files or reports.
    for arm,v in f['seed123_registry'].items():
        run=Path(v['run']);ev=Path(v['evaluation']);best=read_json(run/'best.json');cfg=read_json(run/'config.json')
        require(cfg['protocol']['seed']==123 and cfg['protocol']['cache_sha256']==meta['graph_cache_sha256']
                and cfg['protocol']['split_sha256']==meta['split_sha256'] and cfg['protocol']['normalization']==split['normalization'],'Legacy123 protocol differs')
        er=read_json(ev/'test_report.json');require(er['checkpoint_sha256']==digest(best['checkpoint']),'Legacy123 checkpoint differs')
        require(er['model']==v['expected_model'] and er['best_epoch']==best['epoch'],'Legacy123 arm/selection differs')
        rows=[json.loads(l) for l in (ev/'test_predictions.jsonl').read_text().splitlines()];require(len(rows)==5572,'Legacy123 test incomplete')
        entries[(123,arm)]=dict(rows=rows,validation_mae=best['validation']['mae_eV_per_atom'])
        receipts.append(dict(legacy_seed123=arm,predictions=str(ev/'test_predictions.jsonl'),sha256=digest(ev/'test_predictions.jsonl')))
    from ppaic_s1_full.original_protocol.data import ARCHIVE,ARCHIVE_SHA,selection
    import zipfile
    require(digest(ARCHIVE)==ARCHIVE_SHA,'Raw archive changed')
    with zipfile.ZipFile(ARCHIVE) as z:
        names=[n for n in z.namelist() if n.endswith('.json')]
        with z.open(names[0]) as stream:raw=json.load(stream)
    pos,_=selection(raw,read_json(BASE/'ids_train_val_test.json'))
    expected=[dict(raw_pos=i,jid=raw[i]['jid'],target=float(raw[i]['formation_energy_peratom'])) for i in pos['test']]
    for v in entries.values():validate_predictions(v['rows'],expected)
    result=aggregate(entries);out=new_output(a.output_dir)
    write_json(out/'MULTISEED_RESULTS.json',dict(status='COMPLETE_SIX_FIXED_GROUP_SUMMARY',source_record=source,evidence=receipts,**result))
    lines=['# Three-seed paired results','', '| Seed | DR Val MAE | Mask Val MAE | DR Test MAE | Mask Test MAE | Mask−DR (meV/atom) |','|---|---:|---:|---:|---:|---:|']
    for s,v in result['per_seed'].items():lines.append('| '+s+' | '+ ' | '.join(str(x) for x in [v['dr_validation_mae'],v['mask_validation_mae'],v['dr_test']['mae'],v['mask_test']['mae'],v['paired']['mean_Mask_minus_DR_meV']])+' |')
    lines+=['','All Test scores use5572 raw-position-aligned records. Positive Mask−DR favors DR.',json.dumps(result['summary'],indent=2),result['limitations']]
    with (out/'MULTISEED_RESULTS.md').open('x') as stream:stream.write('\n'.join(lines)+'\n')
    print(out)

if __name__=='__main__':main()
