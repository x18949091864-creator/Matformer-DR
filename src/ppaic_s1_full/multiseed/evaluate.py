"""Best-validation evaluation, fixed original test positions; GPU1 only on explicit launch."""
import argparse,json,math,gzip,zipfile,hashlib,subprocess
from .runtime import *

def metrics(rows):
    require(bool(rows),'Empty prediction set')
    n=len(rows);errors=[float(x['prediction'])-float(x['target']) for x in rows]
    require(all(math.isfinite(x) for x in errors),'Nonfinite prediction/target')
    return dict(count=n,mae=sum(abs(x) for x in errors)/n,rmse=math.sqrt(sum(x*x for x in errors)/n))

def validate_predictions(rows,expected):
    require(len(rows)==len(expected),'Missing/extra prediction rows')
    require(len({v['raw_pos'] for v in rows})==len(rows),'Duplicate raw_pos output')
    for v,e in zip(rows,expected):
        require(v['raw_pos']==e['raw_pos'] and v['jid']==e['jid'] and v['target']==e['target'],'Prediction raw-position/JID/target order mismatch')
        require(math.isfinite(v['prediction']) and math.isfinite(v['target']),'Nonfinite output')

def graph_record(v,T):
    from torch_geometric.data import Data
    ea=T.as_tensor(v['edge_attr'],dtype=T.float32);e=len(ea)
    return Data(x=T.as_tensor(v['x'],dtype=T.float32),edge_index=T.as_tensor(v['edge_index'],dtype=T.long),edge_attr=ea,
                pilot_geo=T.zeros(e,1),pilot_gate=T.zeros(e),pilot_physical=T.as_tensor(v['origin'],dtype=T.long)==1)

def infer_stream(model,iterator,normalization,device,output_path):
    """Shared CPU fixture and real evaluator: 64 + final partial batch, raw targets."""
    import torch as T
    from torch_geometric.data import Batch
    model.eval();result=[];pending=[];normalized_absolute=0.
    with Path(output_path).open('x') as out:
        def consume(items):
            nonlocal normalized_absolute
            g=Batch.from_data_list([v[0] for v in items]).to(device)
            with T.no_grad():
                p=model(g).reshape(-1);require(T.isfinite(p).all().item(),'Nonfinite evaluation prediction')
                raw=p.double()*normalization['std']+normalization['mean']
                y=T.tensor([v[2] for v in items],dtype=T.float32,device=device)
                normalized_absolute+=(p-y).abs().sum().item()*normalization['std']
            for item,pr in zip(items,raw.cpu().tolist()):
                rec=dict(item[1],prediction=pr);out.write(json.dumps(rec,allow_nan=False)+'\n');result.append(rec)
        for item in iterator:
            pending.append(item)
            if len(pending)==64:consume(pending);pending=[]
        if pending:consume(pending)
    m=metrics(result);m['normalized_float32_mae']=normalized_absolute/len(result)
    return result,m

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--user-authorized-evaluation',action='store_true');p.add_argument('--user-authorized-gpu',action='store_true')
    a=p.parse_args();require(a.user_authorized_evaluation and a.user_authorized_gpu,'Explicit evaluation/GPU authorization required')
    validate_gpu_selection();source=verify_sources();meta,split=verify_cache()
    run=Path(a.run_dir).resolve();require(HOME in run.parents and not run.is_symlink(),'Home training run required')
    cfg=read_json(run/'config.json');pr=cfg['protocol'];g=group_id(pr['arm'],pr['training_seed'])
    require(pr['group_id']==g and pr['scope']=='MULTISEED_ORIGINAL_500' and pr['epochs']==500 and pr['split_seed']==123,'Wrong evaluation protocol')
    require(read_json(run/'completed.json')['global_step']==348000 and read_json(run/'source_record.json')==source,'Run incomplete or source changed')
    require(pr['cache_sha256']==meta['graph_cache_sha256'] and pr['split_sha256']==meta['split_sha256'] and pr['normalization']==split['normalization'],'Wrong evaluation data')
    require(shutil.disk_usage(HOME).free>=RESERVE+EVAL_BUDGET,'Insufficient evaluation reserve')
    mapping=subprocess.run(['nvidia-smi','-i',GPU1,'--query-gpu=index,uuid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    require(mapping.split(',')[0].strip()=='1' and GPU1 in mapping,'GPU1 mapping changed')
    busy=subprocess.run(['nvidia-smi','-i',GPU1,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    require(not busy,'GPU1 occupied; evaluation must run serially')
    out=new_output(a.output_dir);install_io_guard(out)
    T=bootstrap(cpu_only=False)
    require(T.cuda.is_available() and T.cuda.device_count()==1,'Exactly one visible physical GPU1 required')
    from . import rolling as rs
    latest=read_json(run/'latest.json');state=rs.safe_load(latest['checkpoint'])
    rs.verify_chain(latest['checkpoint'],state,allow_completed=True)
    require(state['completed_epoch']==500 and state['best']==read_json(run/'best.json'),'Final best projection differs')
    best=state['best'];cp=Path(best['checkpoint']);sha=digest(cp);weights=rs.safe_load(cp)
    require(weights['protocol']==pr and weights['epoch']==best['epoch'],'Best model protocol differs')
    del state
    from .model import Pilot
    cpu_seed(pr['training_seed']);model=Pilot(pr['arm'],pr['original_baseline_config']['model'],pr['training_seed'])
    model.load_state_dict(weights['model'],strict=True);model.to('cuda:0');del weights
    def validation():
        with gzip.open(CACHE/'graphs.jsonl.gz','rt') as f:
            count=0
            for line in f:
                v=json.loads(line)
                if v['partition']!='validation':continue
                if count<5568:yield graph_record(v,T),dict(raw_pos=v['raw_pos'],jid=v['jid'],target=v['raw_label']),v['label']
                count+=1
            require(count==5572,'Validation cache count changed')
    vr,vm=infer_stream(model,validation(),pr['normalization'],'cuda:0',out/'validation_predictions.jsonl')
    require(len(vr)==5568 and abs(vm['normalized_float32_mae']-best['validation']['mae_eV_per_atom'])<1e-6
            and abs(vm['rmse']-best['validation']['rmse_eV_per_atom'])<1e-6,'Validation reproduction failed; do not access test labels')
    # Only AFTER frozen best validation reproduction may test structures/labels
    # be read. This does not train/select/tune on the test set.
    from ppaic_s1_full.original_protocol.data import ARCHIVE,ARCHIVE_SHA,selection
    require(digest(ARCHIVE)==ARCHIVE_SHA,'Original raw archive changed')
    with zipfile.ZipFile(ARCHIVE) as z:
        names=[n for n in z.namelist() if n.endswith('.json')];require(len(names)==1,'Unexpected archive')
        with z.open(names[0]) as f:raw=json.load(f)
    positions,_=selection(raw,read_json(BASE/'ids_train_val_test.json'));positions=positions['test']
    expected=[dict(raw_pos=i,jid=raw[i]['jid'],target=float(raw[i]['formation_energy_peratom'])) for i in positions]
    from ppaic_s1_pilot.provenance import trace_graph
    from matformer.graphs import PygStructureDataset
    from jarvis.core.atoms import Atoms
    lookup=PygStructureDataset._get_attribute_lookup('cgcnn')
    def testing():
        for item in expected:
            i=item['raw_pos'];r=raw[i];graph,trace=trace_graph(Atoms.from_dict(r['atoms']))
            require(trace['row_exact_replay'],'Original graph replay failed')
            zz=graph.x.to(T.int64).reshape(-1);v=dict(x=lookup[zz.numpy()].tolist(),edge_index=graph.edge_index.tolist(),edge_attr=graph.edge_attr.tolist(),origin=graph.pilot_origin.tolist())
            detail=dict(item,structure_sha256=hashlib.sha256(json.dumps(r['atoms'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                graph_inputs_sha256=hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest(),trace=trace)
            yn=float((T.tensor(item['target'],dtype=T.float32)-pr['normalization']['mean'])/pr['normalization']['std'])
            yield graph_record(v,T),detail,yn
    rows,m=infer_stream(model,testing(),pr['normalization'],'cuda:0',out/'test_predictions.jsonl')
    validate_predictions(rows,expected);require(len(rows)==5572,'Not full test')
    report=dict(status='PASS_MULTISEED_EVALUATION',group_id=g,arm=pr['arm'],training_seed=pr['training_seed'],split_seed=123,
        run_dir=str(run),best_epoch=best['epoch'],best_selection_validation=best['validation'],validation_reproduction=vm,
        test=m,checkpoint=str(cp),checkpoint_sha256=sha,test_predictions=str(out/'test_predictions.jsonl'),
        test_predictions_sha256=digest(out/'test_predictions.jsonl'),cache_sha256=pr['cache_sha256'],split_sha256=pr['split_sha256'],
        normalization=pr['normalization'],source_record=source,metric_definition='raw float64 prediction versus original target, equal per-record weight; eV/atom',
        no_test_selection=True,no_training=True)
    write_json(out/'evaluation_report.json',report);print('PASS '+str(out/'evaluation_report.json'))

if __name__=='__main__':main()
