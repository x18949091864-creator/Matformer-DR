"""Portable evaluator worker using official cached Test rows and the historical metrics."""
import csv, os, sys
from pathlib import Path
from .common import *
from .guard import install

def infer(net,cache,device):
    import torch as T
    from . import data
    before={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    rows=data.records(cache,'test');loader=data.loader(rows,'test')
    predictions=[]
    with T.inference_mode():
        for i,batch in enumerate(loader):
            require(int(batch[0].bulk_row[0])==i,'Unexpected order')
            x,y=data.prepare(batch,device=device);result=net(x)
            require(result.numel()==y.numel()==1 and bool(T.isfinite(result).all()),'Invalid output')
            predictions.append(float(result.reshape(-1)[0].cpu()))
    require(len(predictions)==393,'Incomplete Test')
    require(all(T.equal(v.detach().cpu(),before[k]) for k,v in net.state_dict().items()),'Model mutated')
    identity=[dict(test_index=i,material_id=r['material_id'],structure_SHA256=r['structure_SHA256'],raw_label_log10_GPa=r['raw_label'],normalized_target=r['label']) for i,r in enumerate(rows)]
    return identity,predictions

def main(arm,seed,uuid):
    require(os.environ.get('PORTABLE_TEST_APPROVAL')=='TEST_PORTABLE_FINAL500' and os.environ.get('PORTABLE_TEST_PARENT')==str(os.getppid()),'Use explicit manual Test launcher')
    import torch as T
    from . import data,state
    from .contracts import export, validate_export
    plan=load_plan();cache=verify_plan(plan);cfg=configuration(plan,arm,seed,cache)
    runs=list((ROOT/'runs').glob(f'{arm}_seed{seed}_*'))
    require(len(runs)==1,'Ambiguous or missing run')
    run=within(runs[0])
    out=run/'test_results'
    require(not out.exists(),'Existing Test refused')
    install(run)
    mark=read(run/'TRAINING_COMPLETE.json')
    path=run/'checkpoints/epoch_500/state.pt'
    h=stable(cfg)
    require(mark['status']=='TRAINING_COMPLETE' and mark['epoch']==500 and mark['global_step']==36000 and mark['checkpoint']==str(path) and mark['SHA256']==sha(path) and mark['config_SHA256']==h,'Invalid Final500 completion')
    require(len(state.receipt_chain(run))==500,'Missing epoch receipts')
    saved=state.validate_resume(run,path,h,arm,seed)
    net=data.model(arm);net.load_state_dict(saved['model'],strict=True);del saved
    require(os.environ['CUDA_VISIBLE_DEVICES']==uuid and T.cuda.is_available() and T.cuda.device_count()==1,'Wrong GPU')
    net.to('cuda:0').eval()
    identity,predictions=infer(net,cache,'cuda:0')
    binding=dict(arm=arm,seed=seed,checkpoint=str(path),checkpoint_SHA256=sha(path))
    export(out,identity,predictions,binding,cache['normalization'],dict(GPU_UUID=uuid,code_manifest_SHA256=plan['code_manifest_SHA256'],config_SHA256=h,selection_protocol='FINAL_EPOCH500'))
    validate_export(out,binding,identity,cache['normalization'])
    print(out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
