"""Separate, strict Final500 evaluation. No best selection; shared lock is held by entry."""
import csv,json,math,time,zipfile,hashlib
from pathlib import Path
from .common import *
def make_graph(raw,row,T):
    # Same trace_graph+CGCNN conversion as the audited Stage14 Final500 evaluator.
    from ppaic_s1_pilot.provenance import trace_graph
    from matformer.graphs import PygStructureDataset
    from jarvis.core.atoms import Atoms
    g,trace=trace_graph(Atoms.from_dict(raw['atoms']));require(trace['row_exact_replay'],'Physical graph replay mismatch')
    lookup=PygStructureDataset._get_attribute_lookup('cgcnn')
    g.x=T.as_tensor(lookup[g.x.to(T.int64).reshape(-1).numpy()],dtype=T.float32)
    require(T.isfinite(g.x).all().item() and T.isfinite(g.edge_attr).all().item(),'Nonfinite graph')
    return g
def verify_test_records():
    b=binding()
    with zipfile.ZipFile(b['archive']) as z:
        names=[n for n in z.namelist() if n.endswith('.json')];require(len(names)==1,'Archive layout changed');raw=json.loads(z.read(names[0]))
    with Path(b['test_identity']).open() as f:ident=list(csv.DictReader(f))
    require(len(ident)==5572,'Test count changed')
    for i,x in enumerate(ident):
        r=raw[int(x['raw_pos'])]
        h=hashlib.sha256(json.dumps(r['atoms'],sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
        require(int(x['test_row_id'])==i and r['jid']==x['jid'] and float(r['formation_energy_peratom'])==float(x['target']) and h==x['structure_sha256'],'Test identity/label/structure mismatch')
    return raw,ident
def model_hash(m):
    h=hashlib.sha256()
    for n,t in m.state_dict().items():h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def run_test(args):
    from . import rolling as rs
    run=Path(args.run_dir).resolve();require(HOME/'runs' in run.parents and not run.is_symlink(),'Wrong run location')
    out=run/'test_results';require(not out.exists(),'Test attempt exists; no overwrite/retry')
    cp=rs.inside_run(run/'epoch_500/state.pt',expected_group=group_id('active_mlp',args.seed))
    complete=read_json(run/'completed.json');require(complete['epochs']==500 and complete['global_step']==348000,'Training not complete')
    require(read_json(run/'source_record.json')==verify_sources(),'Training/source mismatch')
    require(digest(cp)==read_json(cp.parent/'commit.json')['ephemeral']['state.pt'],'Final500 receipt mismatch')
    out.mkdir();install_output_guard(out);T=setup(out,cpu=False)
    state=rs.safe_load(cp);rs.verify_chain(cp,state,allow_completed=True)
    require(state['completed_epoch']==500 and state['global_step']==348000 and state['protocol']['seed']==args.seed and state['protocol']['scope']=='STAGE18_ACTIVE_MLP_FINAL500','Not formal final')
    from .active_mlp import ActiveMLP
    m=ActiveMLP(binding()['original_config']['model']);m.load_state_dict(state['model'],strict=True);del state
    m.to('cuda:0').eval();before=model_hash(m);raw,ident=verify_test_records();norm=binding()['normalization']
    from torch_geometric.data import Batch
    results=[];start=time.perf_counter()
    with T.inference_mode():
        for k in range(0,5572,64):
            sel=ident[k:k+64];g=Batch.from_data_list([make_graph(raw[int(x['raw_pos'])],x,T) for x in sel]).to('cuda:0')
            yp=m((g,None,None));require(yp.numel()==len(sel) and T.isfinite(yp).all().item(),'Invalid Test output')
            preds=(yp.reshape(-1).double()*norm['std']+norm['mean']).cpu().tolist()
            for x,y in zip(sel,preds):results.append(dict(x,prediction=y,absolute_error=abs(y-float(x['target'])),seed=args.seed,model='Standard_Matformer_Active_MLP',selection='FINAL_EPOCH500'))
    require(before==model_hash(m) and len(results)==5572,'Model changed or incomplete Test')
    es=[x['prediction']-float(x['target']) for x in results]
    metric=dict(MAE=math.fsum(map(abs,es))/5572,RMSE=math.sqrt(math.fsum(e*e for e in es)/5572),count=5572,unit='eV/atom',metric_space='common_raw64',seed=args.seed,epoch=500,global_step=348000,checkpoint_SHA256=digest(cp),seconds=time.perf_counter()-start)
    with (out/'predictions.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    write_json(out/'metrics.json',metric);write_json(out/'TEST_MANIFEST.json',dict(checkpoint=str(cp),SHA256=digest(cp),identity=binding()['test_identity'],identity_SHA256=digest(binding()['test_identity']),sources=verify_sources(),normalization=norm,epoch=500,global_step=348000,selection='FINAL_EPOCH500',GPU_UUID=GPU1,model_before_after_unchanged=True,model_hash=before))
    write_json(out/'RUNTIME_ENVIRONMENT.json',dict(GPU_UUID=GPU1,torch=T.__version__,CUDA=T.version.cuda,TF32=T.backends.cuda.matmul.allow_tf32,deterministic=T.are_deterministic_algorithms_enabled(),software=software_versions()))
    files={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    (out/'SHA256SUMS').write_text('\n'.join(h+'  '+n for n,h in files.items())+'\n')
    write_json(out/'TEST_COMPLETE.json',dict(status='TEST_COMPLETE',metrics=metric,files=files))
