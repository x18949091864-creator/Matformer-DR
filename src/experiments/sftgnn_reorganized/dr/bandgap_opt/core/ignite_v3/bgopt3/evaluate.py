"""Manual formal Test is final Epoch300 only, with original normalized-space metrics."""
import argparse,json,zipfile,math
from pathlib import Path
from .runtime import *

def select_final(run,cpu_fixture=False):
    from . import rolling as rs
    run=Path(run).resolve();epochs=read_json(run/'completed.json')['epochs'] if cpu_fixture else 300
    require(not cpu_fixture or epochs in (4,21),'CPU selector plan')
    require(HOME in run.parents or run.parent==HOME,'Foreign run')
    done=read_json(run/'completed.json')
    require(done['status']==('COMPLETE_CPU_ACCEPTANCE' if cpu_fixture else 'COMPLETE_FULL_300') and done['epochs']==epochs,'Run not complete')
    cp=run/('epoch_%03d/state.pt'%epochs)
    require(done['formal_Test_checkpoint']==str(cp) and done['formal_Test_weights']=='final_epoch_model','Not final epoch selection')
    latest=read_json(run/'latest.json');require(latest['epoch']==epochs and latest['checkpoint']==str(cp) and latest['sha256']==digest(cp),'Final state/latest mismatch')
    cp=rs.inside_run(cp);state=rs.safe_load(cp);rs.verify_chain(cp,state,allow_completed=True)
    require(state['completed_epoch']==epochs and state['protocol']['formal_Test_checkpoint']=='FINAL_EPOCH300_ONLY','Best-Val cannot replace final state')
    require(state['global_step']==done['global_step']==state['protocol']['total_steps'],'Incomplete final schedule')
    if not cpu_fixture:require(state['global_step']==208800 and state['protocol']['scope']=='BANDGAP_OPT_IGNITE_300','Not formal300')
    return cp,state

def evaluate_records(model,records,norm,device,partition):
    import torch
    from ignite.engine import create_supervised_evaluator,Events
    from ignite.metrics import MeanAbsoluteError,Loss
    from .flow import loader,prepare_batch,original_test_metrics
    metrics={'loss':Loss(torch.nn.MSELoss()),'mae':MeanAbsoluteError()*norm['std']}
    evaluator=create_supervised_evaluator(model,metrics=metrics,prepare_batch=prepare_batch,device=device)
    rows=[];pp=[];yy=[]
    @evaluator.on(Events.ITERATION_COMPLETED)
    def collect(engine):
        p,y=engine.state.output
        for meta,pred,target in zip(engine.state.batch[2],p.detach().cpu().reshape(-1).tolist(),y.detach().cpu().reshape(-1).tolist()):
            rows.append(dict(meta,prediction=pred*norm['std']+norm['mean'],
                             normalized_prediction=pred,normalized_target=target))
            pp.append(pred);yy.append(target)
    evaluator.run(loader(records,partition))
    if partition=='validation':
        m=dict(count=len(rows),mae=float(evaluator.state.metrics['mae']),
             rmse=float(evaluator.state.metrics['loss'])**.5*norm['std'],units='eV',metric='original Ignite normalized MAE*std')
    else:
        m=original_test_metrics(pp,yy,norm['std']);m['metric']='original sklearn MAE(normalized target,pred)*train_std'
    return rows,m

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--user-authorized-evaluation',action='store_true');p.add_argument('--user-authorized-gpu',action='store_true');a=p.parse_args()
    require(a.user_authorized_evaluation and a.user_authorized_gpu,'Manual evaluation/GPU authorization required')
    validate_gpu_selection();source=verify_sources();validate_full_cpu_report(PREP/'CPU_ACCEPTANCE.json');meta,split=verify_cache()
    run=Path(a.run_dir);require(run.is_absolute() and run.resolve().parent==HOME and not run.is_symlink(),'Direct formal Home run required')
    require(read_json(run/'source_record.json')==source,'Run sources changed')
    require(shutil.disk_usage(HOME).free>=RESERVE+EVAL_BUDGET,'Evaluation space insufficient')
    with exclusive_lock():
        cp,state=select_final(run)
        pr=state['protocol'];require(pr['full_sources']==source['full_sources'] and pr['original_OPT_protocol_sha256']==digest(SPEC),'Foreign source/protocol')
        require(pr['cache_sha256']==meta['graph_cache_sha256'] and pr['task_labels_sha256']==meta['labels_sha256'] and pr['normalization']==split['normalization'],'Data identity changed')
        mapping=probe_gpu1();out=new_output(a.output_dir);install_io_guard(out);os.chdir(out);track_generated_cache()
        T=bootstrap(cpu_only=False);require(T.cuda.is_available() and T.cuda.device_count()==1,'Only GPU1 allowed')
        from .model import Pilot
        from .data import validation_stream,graph_record
        cpu_seed(pr['training_seed']);m=Pilot(pr['arm'],pr['original_baseline_config']['model'],pr['training_seed'])
        m.load_state_dict(state['model'],strict=True);m.to('cuda:0')
        val=[(g,yn,item['jid'],item['target'],item['raw_pos']) for g,item,yn in validation_stream(T,pr['normalization'])]
        vr,vm=evaluate_records(m,val,pr['normalization'],'cuda:0','validation')
        require(len(vr)==5568 and abs(vm['mae']-state['current_metrics']['validation']['mae_eV'])<1e-6,'Final-state Val reproduction failed; Test blocked')
        write_json(out/'validation_predictions.json',vr)
        require(digest(meta['archive_path'])==meta['archive_sha256'],'Archive changed')
        with zipfile.ZipFile(meta['archive_path']) as z:
            names=[n for n in z.namelist() if n.endswith('.json')];require(len(names)==1,'Archive layout')
            raw=json.loads(z.read(names[0]))
        from ppaic_s1_pilot.provenance import trace_graph
        from matformer.graphs import PygStructureDataset
        from jarvis.core.atoms import Atoms
        lookup=PygStructureDataset._get_attribute_lookup('cgcnn');tests=[]
        for pos,jid in zip(split['test_raw_positions'],split['test_jids']):
            row=raw[pos];y=row.get(TARGET)
            require(row['jid']==jid and type(y) in (int,float) and math.isfinite(y) and y>=0,'Test raw identity invalid')
            g,trace=trace_graph(Atoms.from_dict(row['atoms']));require(trace['row_exact_replay'],'Graph semantics changed')
            zz=g.x.to(T.int64).reshape(-1)
            rec=dict(x=lookup[zz.numpy()].tolist(),edge_index=g.edge_index.tolist(),edge_attr=g.edge_attr.tolist(),origin=g.pilot_origin.tolist())
            yn=float((T.tensor(y,dtype=T.float32)-pr['normalization']['mean'])/pr['normalization']['std'])
            tests.append((graph_record(rec,T),yn,jid,float(y),pos))
        require(len(tests)==5572,'Full Test5572 required')
        rows,metrics=evaluate_records(m,tests,pr['normalization'],'cuda:0','test')
        require([r['raw_pos'] for r in rows]==split['test_raw_positions'] and len(rows)==5572,'Test record order lost')
        write_json(out/'test_predictions.json',rows)
        report=dict(status='PASS_FINAL_EPOCH300_OPT_TEST',checkpoint=str(cp),checkpoint_sha256=digest(cp),epoch=300,
          formal_weights='final_epoch300_not_best_Validation',training_seed=pr['training_seed'],arm=pr['arm'],split_seed=123,
          validation_reproduction=vm,test=metrics,test_display_eV={k:format(metrics[k],'.6f') for k in ('mae','rmse')},
          normalization=pr['normalization'],source_record=source,import_paths=import_paths(),Test_model_selection=False)
        write_json(out/'evaluation_report.json',report)
    print(str(out/'evaluation_report.json'))
if __name__=='__main__':main()
