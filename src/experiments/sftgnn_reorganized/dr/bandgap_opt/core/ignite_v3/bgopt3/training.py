"""OPT300: original Ignite execution; durable full-epoch recovery; no automatic Test."""
import os,json,math,time,hashlib
from pathlib import Path
from .runtime import *
from . import rolling as rs
from .engine_state import pack_engine,unpack_engine

def train(args,out,fault=None):
    import torch as T
    import ignite.utils
    from ignite.engine import Events
    from ignite.handlers import TerminateOnNan
    from .model import Pilot,parameter_report,residual_seed
    from .data import load_prepared
    from .flow import loader,create_flow,train_evaluation_due
    cpu=bool(getattr(args,'cpu_acceptance',False))
    require(args.user_authorized_training and (args.device=='cpu' or args.user_authorized_gpu),'Human authorization required')
    require((args.epochs in (4,21) if cpu else args.epochs==300),'Frozen epoch plan')
    require(not cpu or args.device=='cpu','CPU fixtures cannot use GPU')
    if not cpu:validate_full_cpu_report(args.cpu_report)
    source=verify_sources()
    splits,meta,norm=args.acceptance_data if cpu else load_prepared(PREP,PREP/'BANDGAP_DATA_AUDIT.json')
    require([len(splits[k]) for k in ('train','validation')]==([64,68] if cpu else [44578,5572]),'Data counts changed')
    cfg=meta['config'];require(cfg==CFG['task_config'] and cfg['batch_size']==64 and cfg['num_workers']==10,'Original OPT config changed')
    rs.create_run(out,group_id(args.arm,args.training_seed))
    # Actual original seed routine; CPU bootstrap preserves its CPU RNG effects.
    ignite.utils.manual_seed(args.training_seed)
    model=Pilot(args.arm,cfg['model'],args.training_seed)
    h=hashlib.sha256()
    for name,t in model.state_dict().items():h.update(name.encode());h.update(t.detach().contiguous().numpy().tobytes())
    model.to(args.device)
    decay=[];no_decay=[];names=[[],[]]
    for name,p in model.named_parameters():
        k=int(any(s in name for s in ('bias','bn','norm')));(no_decay if k else decay).append(p);names[k].append(name)
    opt=T.optim.AdamW([{'params':decay},{'params':no_decay,'weight_decay':0}],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    train_loader=loader(splits['train'],'train');val_loader=loader(splits['validation'],'validation')
    steps=len(train_loader);sch=T.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['learning_rate'],epochs=args.epochs,steps_per_epoch=steps,pct_start=.3)
    criterion=T.nn.MSELoss()
    trainer,evaluator,train_eval=create_flow(model,opt,criterion,norm['std'],args.device)
    # Determine exact seed _init_run will draw, without consuming main RNG.
    probe=T.Generator();probe.set_state(T.get_rng_state());engine_seed=int(T.randint(0,int(1e9),(1,),generator=probe).item())
    generator=T.Generator().manual_seed(args.training_seed)  # compatibility RNG record only; NEVER sampler input.
    protocol=dict(target=TARGET,units='eV',arm=args.arm,seed=args.training_seed,training_seed=args.training_seed,split_seed=123,
      group_id=group_id(args.arm,args.training_seed),epochs=args.epochs,batch_size=64,
      learning_rate=.0008,weight_decay=1e-5,optimizer='adamw',scheduler='onecycle',pct_start=.3,loss='normalized_mse',
      steps_per_epoch=steps,total_steps=steps*args.epochs,train=len(splits['train']),validation=len(splits['validation']),
      drop_last=True,validation_drop_last=True,validation_selection_records=(len(splits['validation'])//64)*64,
      test_records=5572,test_batch_size=1,test_drop_last=False,formal_Test_checkpoint='FINAL_EPOCH300_ONLY',
      workers=10,shuffle='actual Ignite ReproducibleBatchSampler/RandomSampler; generator=None',engine_seed=engine_seed,
      engine_class=trainer.__class__.__module__+'.'+trainer.__class__.__name__,train_evaluation_period=20,
      data_policy='original_matformer_positional_rows_seed123_v1',cache_sha256=meta['graph_cache_sha256'],
      split_sha256=meta['split_sha256'],task_labels_sha256=meta['labels_sha256'],normalization=norm,
      task_data_sha256=digest(PREP/'TASK_DATA.json'),original_OPT_protocol_sha256=digest(SPEC),
      original_baseline_config=cfg,device=args.device,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES') if args.device!='cpu' else None,
      checkpoint_storage='rolling_best_snapshot_no_val_predictions_v3',scope='OPT300_IGNITE_CPU' if cpu else 'BANDGAP_OPT_IGNITE_300',initial_model_sha256=h.hexdigest(),
      model_state_spec={n:[list(t.shape),str(t.dtype)] for n,t in model.state_dict().items()},
      optimizer_parameter_names=names,optimizer_initial_groups=opt.state_dict()['param_groups'],
      scheduler_initial_state=rs.pack_scheduler(sch),full_sources=source['full_sources'],
      software_versions=software_versions(),gradient_clipping=None,early_stopping=None,
      CPU_seed_only_accelerator_side_effects_suppressed=cpu)
    protocol=json.loads(json.dumps(protocol))
    conf=dict(protocol=protocol,parameters=parameter_report(model),output_dir=str(out),cpu_report=str(args.cpu_report),
      engineering_differences=['Complete recovery commit after original Val/periodic-train evaluation, so all epoch RNG is durable',
       '2 full states+1 extra best-Val; final formal Test strictly final epoch, never best-Val',
       'Cached model-used graph input identical; unused duplicate line graph batch omitted for use_angle=False',
       'No automatic Test; user manual evaluator only'])
    history=[];parent=None;resumed=None;best_snapshot=None
    if args.resume_from:
        cp=rs.inside_run(args.resume_from,expected_group=protocol['group_id']);resumed=rs.safe_load(cp)
        chosen,selection=rs.select_recovery(cp.parent.parent,allow_previous=getattr(args,'recover_previous',False))
        require(chosen==cp,'Requested resume is not the verified recovery selection')
        rs.check_protocol(resumed,protocol);parent=rs.verify_chain(cp,resumed,allow_newer=getattr(args,'recover_previous',False))
        projection_audit=rs.validate_projections(cp.parent.parent,resumed,allow_tail=getattr(args,'recover_previous',False))
        write_json(Path(out)/'RECOVERY_SELECTION.json',dict(selection=selection,projection_audit=projection_audit))
        best_snapshot=resumed['best_model_state']
        require(read_json(cp.parent.parent/'source_record.json')==source,'Resume source provenance differs')
        model.load_state_dict(resumed['model'],strict=True);opt.load_state_dict(resumed['optimizer']);rs.restore_scheduler(sch,resumed['scheduler'])
        trainer.load_state_dict(unpack_engine(resumed['engine']));history=resumed['history']
        rs.restore_rng(resumed['rng'],generator,T.device(args.device));rs.project(out,resumed,cp)
        conf['resume']=dict(checkpoint=str(cp),sha256=digest(cp),next_epoch=resumed['completed_epoch']+1,parent_read_only=True)
    write_json(Path(out)/'config.json',conf)
    @trainer.on(Events.STARTED)
    def restore_offset(engine):
        if resumed:
            engine.state.seed=resumed['engine_seed']
            rs.restore_rng(resumed['rng'],generator,T.device(args.device))
        require(engine.state.seed==engine_seed,'Ignite initial seed offset changed')
    trainer.add_event_handler(Events.EPOCH_COMPLETED,TerminateOnNan())
    trainer.add_event_handler(Events.ITERATION_COMPLETED,lambda e:sch.step())
    working={};predictions=[]
    @trainer.on(Events.EPOCH_STARTED)
    def start_epoch(engine):
        working.clear();working.update(order=[],positions=[],lr=[],loss_sum=0.,trained=0,radial=0.,time=time.monotonic())
    @trainer.on(Events.ITERATION_STARTED)
    def before_batch(engine):working['lr'].append([g['lr'] for g in opt.param_groups])
    @trainer.on(Events.ITERATION_COMPLETED)
    def after_batch(engine):
        b=engine.state.batch;items=b[2];working['order'] += [x['index'] for x in items];working['positions'] += [x['raw_pos'] for x in items]
        working['trained']+=len(items);working['loss_sum']+=float(engine.state.output)*len(items)
        require(math.isfinite(float(engine.state.output)) and all(p.grad is None or T.isfinite(p.grad).all().item() for p in model.parameters()),'Nonfinite update; no epoch committed')
        if args.arm=='dr':
            g=[l.geometry_residual[0].weight.grad[:,256:384] for l in model.backbone.att_layers]
            require(all(x is not None for x in g),'Missing radial data gradient')
            working['radial']=max(working['radial'],max(float(x.abs().max()) for x in g))
    @evaluator.on(Events.STARTED)
    def clear_predictions(engine):predictions.clear()
    @evaluator.on(Events.ITERATION_COMPLETED)
    def capture_predictions(engine):
        pred,y=engine.state.output
        for info,p,yn in zip(engine.state.batch[2],pred.detach().cpu().reshape(-1).tolist(),y.detach().cpu().reshape(-1).tolist()):
            predictions.append(dict(raw_pos=info['raw_pos'],jid=info['jid'],target=info['target'],prediction=p*norm['std']+norm['mean'],normalized_prediction=p,normalized_target=yn))
    @trainer.on(Events.EPOCH_COMPLETED)
    def complete_epoch(engine):
        nonlocal parent,history,best_snapshot
        epoch=engine.state.epoch
        evaluator.run(val_loader)  # same order as original log_results
        vm=evaluator.state.metrics
        require(len(predictions)==protocol['validation_selection_records'],'Original Val count mismatch')
        validation=dict(mae_eV=float(vm['mae']),rmse_eV=math.sqrt(float(vm['loss']))*norm['std'],loss_normalized=float(vm['loss']))
        periodic=None
        if train_evaluation_due(epoch):
            train_eval.run(train_loader);periodic={k:float(x) for k,x in train_eval.state.metrics.items()}
        require(engine.state.iteration==epoch*steps and sch.last_epoch==engine.state.iteration,'Ignite/scheduler step mismatch')
        record=dict(epoch=epoch,global_step=engine.state.iteration,validation=validation,train_normalized_mse=working['loss_sum']/working['trained'],
          trained_records=working['trained'],validation_records=len(predictions),scheduler_calls=steps,
          shuffle_order_sha256=hashlib.sha256(rs.json_bytes(working['order'])).hexdigest(),
          shuffle_raw_pos_sha256=hashlib.sha256(rs.json_bytes(working['positions'])).hexdigest(),
          lr_schedule_sha256=hashlib.sha256(rs.json_bytes(working['lr'])).hexdigest(),
          gradient_audit=dict(radial_data_gradient_max=working['radial'],steps_checked=steps),
          periodic_train_evaluation=periodic,engine_seed=engine.state.seed,seconds=time.monotonic()-working['time'])
        history=history+[dict(record=record,commit_dir=str(Path(out)/('epoch_%03d'%epoch)),predictions_sha256=hashlib.sha256(rs.json_bytes(predictions)).hexdigest())]
        best_info=rs.best_from_history(history)
        if best_info['epoch']==epoch:best_snapshot={n:v.detach().cpu().clone() for n,v in model.state_dict().items()}
        state=dict(schema=rs.SCHEMA,protocol=protocol,config=conf,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=rs.pack_scheduler(sch),
          completed_epoch=epoch,global_step=engine.state.iteration,engine=pack_engine(trainer),engine_seed=engine.state.seed,
          rng=rs.capture_rng(generator,T.device(args.device)),history=history,best=best_info,best_model_state=best_snapshot,best_model_sha256=rs.model_digest(best_snapshot),current_metrics=record)
        if cpu:require(shutil.disk_usage(HOME).free>=RESERVE+64*1024**2,'CPU fixture must keep reserve plus next atomic write')
        else:require_space(protocol['group_id'],per_epoch=True)
        parent=rs.commit_epoch(out,state,list(predictions),working['order'],parent,fault=fault,lr=working['lr'])
        if getattr(args,'observer',None):require(cpu,'CPU observers only');args.observer(epoch,Path(out)/('epoch_%03d/state.pt'%epoch))
        print(json.dumps(dict(record,validation_display_eV={k:format(validation[k],'.6f') for k in ('mae_eV','rmse_eV')})),flush=True)
        if getattr(args,'pause_after_epoch',None)==epoch:
            require(cpu and epoch in (2,19,20) and not args.resume_from,'Only CPU epoch2 pause')
            write_json(Path(out)/'paused.json',dict(epoch=epoch,total_plan=args.epochs));trainer.terminate()
    trainer.run(train_loader,max_epochs=args.epochs)
    if trainer.state.epoch==args.epochs:
        rs.atomic_projection(Path(out)/'completed.json',rs.json_bytes(dict(status='COMPLETE_CPU_ACCEPTANCE' if cpu else 'COMPLETE_FULL_300',
         epochs=args.epochs,global_step=trainer.state.iteration,formal_Test_checkpoint=str(Path(out)/('epoch_%03d/state.pt'%args.epochs)),
         formal_Test_weights='final_epoch_model',no_automatic_Test=True)))

    # Foreground DataLoader workers must not survive a completed/paused call.
    for engine in (trainer,evaluator,train_eval):
        iterator=getattr(engine,'_dataloader_iter',None)
        if hasattr(iterator,'_shutdown_workers'):iterator._shutdown_workers()
