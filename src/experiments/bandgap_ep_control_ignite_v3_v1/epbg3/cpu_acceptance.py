"""Synthetic-only CPU acceptance; never imports a formal training CLI or Test data."""
from pathlib import Path
import os,sys,json,gzip,hashlib,copy,gc,traceback
from types import SimpleNamespace
from .runtime import *
def fingerprint(v):
    import torch as T
    import numpy as np
    h=hashlib.sha256()
    def walk(x):
        if isinstance(x,T.Tensor):
            x=x.detach().cpu().contiguous();h.update(str(x.dtype).encode()+str(list(x.shape)).encode()+x.numpy().tobytes())
        elif isinstance(x,np.ndarray):h.update(str(x.dtype).encode()+x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=lambda z:(str(type(z)),str(z))):h.update(str(k).encode());walk(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(str(type(x)).encode())
            for q in x:walk(q)
        else:h.update((str(type(x))+repr(x)).encode())
    walk(v);return h.hexdigest()
def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1' and sys.dont_write_bytecode,'CPU -B only')
    out=CPU_RECEIPT.parent
    require(out.resolve().parent==HOME and not CPU_RECEIPT.exists(),'New exact EP acceptance output')
    source=verify_sources();meta,split=verify_cache()
    DR.validate_full_cpu_report(PREP/'CPU_ACCEPTANCE.json')
    space=require_space()
    DR.install_io_guard(out);os.chdir(out);DR.track_generated_cache()
    archive=Path(meta['archive_path']).resolve()
    opened_new_checkpoints=set()
    def boundary(event,args):
        if event=='open' and not isinstance(args[0],int):
            p=Path(os.fsdecode(args[0])).resolve()
            require(p!=archive,'Formal raw/Test archive forbidden')
            require(not(p.name in ('test_predictions.json','test_predictions.csv')),'Formal Test predictions forbidden')
            if p.suffix in ('.pt','.pth','.ckpt'):
                require(out in p.parents,'Historical checkpoint load forbidden')
                opened_new_checkpoints.add(str(p))
    sys.addaudithook(boundary)
    T=bootstrap(cpu_only=True)
    import ignite.utils
    from torch_geometric.data import Data,Batch
    from .model import Pilot,parameter_report
    from ppaic_s1_full.multiseed.model import Pilot as DRModel
    from . import flow,rolling as rs
    from .reuse import audit
    from .evaluate import select_final
    from .training import train
    cfg=CFG['task_config']['model'];norm=CFG['normalization']
    require(norm==meta['normalization']==split['normalization'],'Normalization differs')
    # Synthetic tensors only, not crystal construction or dataset access.
    def graph(offset=0):
        x=((T.arange(4*92,dtype=T.float32).reshape(4,92)%19)+offset)/19
        ei=T.tensor([[0,1,1,2,2,3,3,0,0,0,1,1],[1,0,2,1,3,2,0,3,0,0,1,1]],dtype=T.long)
        ea=T.tensor([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.],[1,1.,0],[-1,-1.,0],[2.,0,0],[-2.,0,0],[0,2.,0],[0,-2.,0]])
        physical=T.tensor([1,1,1,1,1,1,1,1,0,0,0,0],dtype=T.bool)
        return Data(x=x,edge_index=ei,edge_attr=ea,pilot_geo=T.zeros(12,1),pilot_gate=T.zeros(12),pilot_physical=physical)
    batch=Batch.from_data_list([graph(0),graph(1)]);target=T.tensor([-.25,.75])
    def init_sha(m):
        h=hashlib.sha256()
        for n,t in m.state_dict().items():h.update(n.encode());h.update(t.detach().contiguous().numpy().tobytes())
        return h.hexdigest()
    def optimizer(m):
        decay=[];nd=[];names=[[],[]]
        for n,p in m.named_parameters():
            k=int(any(s in n for s in ('bias','bn','norm')));(nd if k else decay).append(p);names[k].append(n)
        o=T.optim.AdamW([{'params':decay},{'params':nd,'weight_decay':0}],lr=.0008,weight_decay=1e-5)
        s=T.optim.lr_scheduler.OneCycleLR(o,max_lr=.0008,epochs=300,steps_per_epoch=696,pct_start=.3)
        return o,s,names
    historic=json.loads((ROOT/'experiments/sftgnn_reorganized/dr/bandgap_opt/core/ignite_v3/protocol_v3.json').read_text())
    moved=ROOT.parents[3]/'dr-rizhimove'
    moved=Path(__import__('matformer_public.paths', fromlist=['location']).location('lab', 'dr-rizhimove'))
    runs={123:moved/'bandgap_opt_300_runs/bgopt3_dr_seed123_20261027_135937',42:moved/'bandgap_opt_300_runs/bgopt3_dr_seed42_20261027_212237',3407:HOME/'bgopt3_dr_seed3407_20261028_115647'}
    models=[];optimizer_audit=[]
    for seed in SEEDS:
        ignite.utils.manual_seed(seed);dr=DRModel('dr',cfg,seed);dr_rng=T.get_rng_state().clone();dr_hash=init_sha(dr)
        ignite.utils.manual_seed(seed);ep=Pilot(ARM,cfg,seed);ep_rng=T.get_rng_state().clone();ep_hash=init_sha(ep)
        require(dr_hash==ep_hash and T.equal(dr_rng,ep_rng),'Same-seed initial state/RNG mismatch')
        require(list(dr.state_dict())==list(ep.state_dict()) and all(T.equal(v,ep.state_dict()[n]) for n,v in dr.state_dict().items()),'Initial public state not bitwise matched')
        parameter=parameter_report(ep);require(parameter['total']==3026881 and parameter_report(dr)==parameter,'Parameter mismatch')
        historical=read_json(runs[seed]/'config.json')['protocol']
        require(ep_hash==historical['initial_model_sha256'],'Current constructor differs from historical DR')
        probe=T.Generator();probe.set_state(ep_rng);engine_seed=int(T.randint(0,int(1e9),(1,),generator=probe).item())
        require(engine_seed==historical['engine_seed'],'Ignite engine seed differs from history')
        do,ds,dnames=optimizer(dr);eo,es,enames=optimizer(ep)
        require(dnames==enames==historical['optimizer_parameter_names'],'AdamW names/grouping mismatch')
        require(json.loads(json.dumps(do.state_dict()['param_groups']))==json.loads(json.dumps(eo.state_dict()['param_groups']))==historical['optimizer_initial_groups'],'AdamW options mismatch after original JSON serialization')
        require(rs.pack_scheduler(ds)==rs.pack_scheduler(es)==historical['scheduler_initial_state'],'Complete OneCycle plan differs')
        # Conditional local linear probe. It does not alter any model parameters.
        f=(T.arange(8*384,dtype=T.float32).reshape(8,384)%23+1)/23
        features=T.cat((f,T.zeros(8,1)),dim=-1).requires_grad_()
        first=ep.backbone.att_layers[0].geometry_residual[0]
        eo.zero_grad(set_to_none=True);first(features).sum().backward()
        require(int(T.count_nonzero(features.grad[:,256:384]))==0,'EP direct z leakage')
        require(int(T.count_nonzero(first.weight.grad[:,256:384]))==4096,'EP replacement weight gradient unavailable')
        require(int(T.count_nonzero(features.grad[:,:256]))>0 and int(T.count_nonzero(first.weight.grad[:,384:]))==0,'Endpoint/zero-slot gradient error')
        features2=features.detach().clone().requires_grad_()
        do.zero_grad(set_to_none=True);dr.backbone.att_layers[0].geometry_residual[0](features2).sum().backward()
        require(int(T.count_nonzero(features2.grad[:,256:384]))>0,'DR direct radial path missing')
        predictions={};gradient_records={}
        for name,m,opt,sch in [('DR',dr,do,ds),('EP',ep,eo,es)]:
            rows=[]
            for step in range(2):
                opt.zero_grad(set_to_none=True);pred=m(batch.clone())
                require(pred.shape==(2,) and T.isfinite(pred).all().item(),'Prediction shape/finite check')
                loss=T.nn.functional.mse_loss(pred,target);require(T.isfinite(loss).item(),'Nonfinite loss');loss.backward()
                require(all(p.grad is None or T.isfinite(p.grad).all().item() for p in m.parameters()),'Nonfinite gradient')
                entrances=[int(T.count_nonzero(l.geometry_residual[0].weight.grad[:,256:384])) for l in m.backbone.att_layers]
                require(all(int(T.count_nonzero(l.geometry_residual[0].weight.grad[:,384:]))==0 for l in m.backbone.att_layers),'Fixed geometry slot has data gradient')
                if step==0:require(sum(entrances)==0,'Zero-initialized W2 should initially block W1')
                else:require(all(v>0 for v in entrances),'Residual input gradient never unlocks')
                rows.append(dict(step=step+1,loss=float(loss.detach()),replacement_gradient_entries=entrances,shape=list(pred.shape)))
                if step==0:predictions[name]=pred.detach().clone()
                opt.step();sch.step()
            gradient_records[name]=rows
        require(T.equal(predictions['DR'],predictions['EP']),'Initial zero-residual forward not identical')
        models.append(dict(training_seed=seed,initial_state_sha256=ep_hash,post_constructor_rng_sha256=fingerprint(ep_rng),
          matches_historical_DR=True,engine_seed=engine_seed,parameters=parameter,
          same_seed_all_shared_initial_parameters_bitwise_equal=True,local_EP_direct_z_gradient_entries=0,
          local_EP_replacement_gradient_entries=4096,full_model_gradient=gradient_records))
        optimizer_audit.append(dict(seed=seed,parameter_group_names_sha256=fingerprint(enames),initial_groups=eo.state_dict()['param_groups'],
            initial_scheduler=historical['scheduler_initial_state'],actual_optimizer_steps=2,
            note='reported initial scheduler is frozen pre-update oracle; optimizer groups here include2 test steps'))
        del dr,ep,do,ds,eo,es;gc.collect()
        print('PASS synthetic DR/EP initialization and forward/backward seed',seed,flush=True)
    write_json(out/'CPU_MODEL_RESULTS.json',dict(models=models,optimizer_scheduler=optimizer_audit))
    require(len({x['initial_state_sha256'] for x in models})==3 and len({x['engine_seed'] for x in models})==3,'Different seeds not effective')
    require(flow.loader is importlib.import_module('bgopt3.flow').loader and flow.create_flow is importlib.import_module('bgopt3.flow').create_flow,'Flow not exact reuse')
    one=graph()
    train_records=[(one,0.,'CPU_ONLY',0.,i) for i in range(44578)]
    val_records=[(one,0.,'CPU_ONLY',0.,100000+i) for i in range(5572)]
    tl=flow.loader(train_records,'train');vl=flow.loader(val_records,'validation')
    require(len(tl)==696 and len(vl)==87 and tl.batch_size==vl.batch_size==64 and tl.drop_last and vl.drop_last and tl.num_workers==vl.num_workers==10,'DataLoader contract mismatch')
    require(tl.generator is None and tl.sampler.__class__.__name__=='RandomSampler' and vl.sampler.__class__.__name__=='SequentialSampler','Sampling contract mismatch')
    del tl,vl,train_records,val_records
    derivations={n:audit(n)[1] for n in ('training.py','rolling.py','run_train.py','evaluate.py')}
    # Fresh synthetic-only states; no historic binary is loaded.
    fixture={}
    for part,count,offset in [('train',64,0),('validation',68,100000)]:
        fixture[part]=[]
        for i in range(count):
            yn=float((i%11-5)/7);raw=norm['mean']+norm['std']*yn
            fixture[part].append((graph(i%2),yn,'CPU_SYNTH_'+str(offset+i),raw,offset+i))
    synthetic_meta=dict(config=CFG['task_config'],graph_cache_sha256=hashlib.sha256(b'synthetic-graphs').hexdigest(),
        split_sha256=hashlib.sha256(b'synthetic-split').hexdigest(),labels_sha256=hashlib.sha256(b'synthetic-labels').hexdigest())
    comparisons={};observations={};current='';reference={}
    def observe(epoch,path):
        state=rs.safe_load(path)
        keep={k:state[k] for k in ('model','optimizer','scheduler','engine','rng','global_step','engine_seed','best','best_model_state')}
        record=state['current_metrics']
        keep['metrics']={k:record[k] for k in ('validation','train_normalized_mse','shuffle_order_sha256','shuffle_raw_pos_sha256','lr_schedule_sha256','trained_records','validation_records','gradient_audit')}
        keep['prediction_sha256']=state['history'][-1]['predictions_sha256']
        h=fingerprint(keep);observations.setdefault(current,{})[str(epoch)]=dict(fingerprint=h,global_step=state['global_step'],scheduler_last_epoch=state['scheduler']['last_epoch'],
              order=record['shuffle_order_sha256'],validation=record['validation'])
        if current=='continuous':reference[epoch]=h
        else:require(h==reference[epoch],'Continuous/resume state differs at epoch'+str(epoch))
    def execute(name,pause=None,resume=None):
        nonlocal current
        current=name;p=out/('cpu_'+name);p.mkdir()
        args=SimpleNamespace(arm=ARM,training_seed=123,device='cpu',epochs=4,user_authorized_training=True,
             user_authorized_gpu=False,cpu_acceptance=True,acceptance_data=(fixture,synthetic_meta,norm),
             cpu_report=str(CPU_RECEIPT),resume_from=str(resume) if resume else None,recover_previous=False,
             pause_after_epoch=pause,observer=observe)
        write_json(p/'source_record.json',source)
        train(args,p)
        return p
    continuous=execute('continuous');part=execute('part',pause=2);resume=execute('resumed',resume=part/'epoch_002/state.pt')
    final,state=select_final(resume,cpu_fixture=True)
    require(final.parent.name=='epoch_004' and state['global_step']==4,'Final CPU selector wrong')
    require(len(list(continuous.glob('epoch_*/state.pt')))==2 and (continuous/'best_model.pt').exists(),'Rolling2/Best retention wrong')
    require(len([l for l in (resume/'metrics.jsonl').read_text().splitlines() if l])==4,'Resume duplicated/missed metrics')
    for field,value in [('arm','dr'),('training_seed',42),('split_seed',42),('epochs',500),('cache_sha256','0'*64),('full_sources',{})]:
        expected=copy.deepcopy(state['protocol']);expected[field]=value
        try:rs.check_protocol(state,expected)
        except RuntimeError:pass
        else:raise RuntimeError('Foreign protocol accepted: '+field)
    try:select_final(resume,cpu_fixture=False)
    except RuntimeError:pass
    else:raise RuntimeError('CPU state accepted as formal300')
    try:rs.check_protocol(dict(state,schema='bandgap_OPT300_Ignite_final_epoch_storage_v3'),state['protocol'])
    except RuntimeError:pass
    else:raise RuntimeError('DR schema accepted as EP state')
    print('PASS synthetic actual-Ignite4 versus2+2 resume, rolling2 and identity rejection',flush=True)
    # Compare actual short-fixture DR and EP data order using the unchanged loader/engine.
    # No claim of full300-epoch historical pairing follows from this bounded check.
    from ignite.engine import DeterministicEngine,Events
    order={}
    for label in ('DR','EP'):
        ignite.utils.manual_seed(123);m=DRModel('dr',cfg,123) if label=='DR' else Pilot(ARM,cfg,123)
        d=flow.loader(fixture['train'],'train');engine=DeterministicEngine(lambda e,b:None);seq=[]
        @engine.on(Events.ITERATION_COMPLETED)
        def record(e):seq.append([z['raw_pos'] for z in e.state.batch[2]])
        engine.run(d,max_epochs=4)
        it=getattr(engine,'_dataloader_iter',None)
        if hasattr(it,'_shutdown_workers'):it._shutdown_workers()
        order[label]=seq;del m;gc.collect()
    require(order['DR']==order['EP'],'Actual CPU data order not matched')
    checks={k:True for k in ('model_smoke_three_seeds','initialization_alignment','gradient_paths','config_data','optimizer_scheduler','shuffle_rules','loader_counts','source_integrity','derive_AST','checkpoint_identity','synthetic_resume')}
    details=dict(models=models,optimizer_scheduler=optimizer_audit,loader=dict(train_length=44578,validation_length=5572,train_batches=696,validation_batches=87,records_per_epoch=44544,validation_selection=5568,workers=10,drop_last=True,generator=None),
      derivations=derivations,continuous_resume=observations,actual_synthetic_order_sha256={k:fingerprint(v) for k,v in order.items()},
      actual_synthetic_order_seed=123,actual_synthetic_order_epochs=4,paired_at_this_scope=True,
      limitations=['No formal training/Test or historical checkpoints','All model inputs synthetic','Actual DR/EP short order compared only seed123/4epochs',
       'Seeds42/3407 initialization/engine seed and gradient tested; their full actual training histories do not yet exist',
       'Same parameter allocation does not prove equal functional capacity or optimization difficulty'],
      newly_generated_checkpoint_files_opened=len(opened_new_checkpoints),GPU_operations=False,formal_Test_data_access=False)
    write_json(out/'CPU_DETAILS.json',details)
    verify_sources()
    report=dict(status='PASS_EP_BANDGAP_CPU',cpu_only=True,source_record=source,software_versions=software_versions(),checks=checks,
      evidence_sha256={'CPU_DETAILS.json':digest(out/'CPU_DETAILS.json')},completed_cpu_optimizer_steps=dict(synthetic_model_probes=12,synthetic_ep_resume=8),
      scope='synthetic model/4epoch Ignite smoke only; not formal training or Test',
      full_300_epoch_shuffle_pairing='NOT_YET_MEASURED',GPU_probed_or_initialized=False,historical_checkpoint_loaded=False,Test_data_read=False)
    write_json(CPU_RECEIPT,report)
    print('PASS_EP_BANDGAP_CPU',CPU_RECEIPT,flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        out=CPU_RECEIPT.parent
        p=out/'CPU_FAILURE.json'
        if not p.exists():write_json(p,dict(status='FAIL',traceback=traceback.format_exc()))
        raise
