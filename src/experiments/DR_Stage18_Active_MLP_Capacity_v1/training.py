"""Full 500-epoch protocol with bounded verified recovery states; no work on import."""
import hashlib
import os
from pathlib import Path
import time
import math
import json
from .common import (require, verify_sources, cpu_seed, write_json, read_json,
                      software_versions, digest, shuffle_generator, group_id, require_space)
from . import rolling as rs


def train(args, out, fault=None):
    require(args.user_authorized_training, 'Explicit human training authorization required')
    require(args.device == 'cpu' or args.user_authorized_gpu, 'Explicit human GPU authorization required')
    import torch
    from torch_geometric.data import Batch
    from .data import load_prepared,inspect
    from .active_mlp import ActiveMLP, parameter_report
    cpu_test=bool(getattr(args,'cpu_acceptance',False))
    require(args.arm=='active_mlp' and args.training_seed in (123,42,3407),'Only four declared seed/model groups; A0 forbidden')
    if cpu_test:
        require(args.device=='cpu' and args.epochs==4,'CPU acceptance only')
    else:
        from .common import validate_full_cpu_report
        validate_full_cpu_report(args.cpu_report)
    inspect(args.prepared_dir,args.prepared_audit)
    cache_audit=dict(path=str(Path(args.prepared_audit).resolve()),sha256=digest(args.prepared_audit))
    if cpu_test and getattr(args,'acceptance_data',None) is not None:
        splits,meta,normalization=args.acceptance_data
    else:
        splits,meta,normalization=load_prepared(args.prepared_dir,args.prepared_audit,subset=cpu_test)
    rs.create_run(out,group_id(args.arm,args.training_seed))
    manifest = verify_sources()
    config = meta['config']
    require((cpu_test and args.epochs==4 and [len(splits[k]) for k in ('train','validation')]==[64,64])
            or (not cpu_test and args.epochs==500 and [len(splits[k]) for k in ('train','validation')]==[44578,5572]),
            'Frozen FULL protocol or explicit isolated CPU acceptance required')
    require(config['batch_size'] == 64 and config['optimizer'] == 'adamw'
            and config['scheduler'] == 'onecycle' and config['criterion'] == 'mse', 'Frozen optimizer protocol')
    stop=getattr(args,'pause_after_epoch',None)
    require(stop is None or stop==2,'Only epoch2 may pause under unchanged total schedule')
    require(stop is None or not args.resume_from,'Cannot pause an already resumed branch')
    require(fault is None or cpu_test,'Fault hooks are CPU acceptance only')
    device = torch.device(args.device)
    cpu_seed(args.training_seed)
    model = ActiveMLP(config['model'])
    initial_hash=hashlib.sha256()
    for n,t in model.state_dict().items():
        initial_hash.update(n.encode());initial_hash.update(t.detach().contiguous().numpy().tobytes())
    model.to(device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.training_seed)  # Only after explicit human GPU authorization.
        torch.cuda.reset_peak_memory_stats(device)
    decay, no_decay, decay_names, no_decay_names = [], [], [], []
    for name, p in model.named_parameters():
        if any(s in name for s in ('bias', 'bn', 'norm')):
            no_decay.append(p)
            no_decay_names.append(name)
        else:
            decay.append(p)
            decay_names.append(name)
    optimizer = torch.optim.AdamW([{'params': decay}, {'params': no_decay, 'weight_decay': 0}],
                                 lr=config['learning_rate'], weight_decay=config['weight_decay'])
    steps_per_epoch = len(splits['train']) // 64
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config['learning_rate'],
                                                    epochs=args.epochs, steps_per_epoch=steps_per_epoch,
                                                    pct_start=.3)
    generator = shuffle_generator(args.training_seed)
    criterion = torch.nn.MSELoss()
    protocol = dict(initial_model_sha256=initial_hash.hexdigest(),arm=args.arm, seed=args.training_seed, epochs=args.epochs, batch_size=64,
                    learning_rate=config['learning_rate'], weight_decay=config['weight_decay'],
                    optimizer='adamw', scheduler='onecycle', pct_start=.3, loss='normalized_mse',
                    steps_per_epoch=steps_per_epoch, total_steps=steps_per_epoch * args.epochs,
                    train=len(splits['train']), validation=len(splits['validation']), drop_last=True,validation_drop_last=True,validation_selection_records=(64 if cpu_test else 5568),
                    data_policy='original_matformer_positional_rows_seed123_v1',
                    cache_sha256=meta['graph_cache_sha256'], split_sha256=meta['split_sha256'],
                    prepared_metadata_sha256=digest(Path(args.prepared_dir) / 'prepared.json'),
                    normalization=normalization, device=args.device,
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES') if device.type == 'cuda' else None,
                    original_baseline_config=config, software_versions=software_versions(),
                    pilot_sources=manifest['pilot_sources'], protected=manifest['protected'],
                    scope='CPU_ACCEPTANCE_ONLY' if cpu_test else 'STAGE18_ACTIVE_MLP_FINAL500',
                    training_seed=args.training_seed,split_seed=123,group_id=group_id(args.arm,args.training_seed),
                    input_mask='residual_direct_z_256_384_zero_v1' if args.arm=='mask' else 'none',
                    silenced_data_gradient_weights=20480 if args.arm=='mask' else 0,
                    residual_initialization_seed=None,
                    residual_seed_rule='NOT_APPLICABLE_ACTIVE_MLP',
                    post_initialization_cpu_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    retention='two_verified_states_one_best_model_v1',
                    full_sources=manifest['full_sources'], extension_sources=manifest['extension'],
                    model_state_spec={n: [list(t.shape), str(t.dtype)] for n, t in model.state_dict().items()},
                    optimizer_parameter_names=[decay_names, no_decay_names],
                    optimizer_initial_groups=optimizer.state_dict()['param_groups'],
                    scheduler_initial_state=rs.pack_scheduler(scheduler), cpu_threads=torch.get_num_threads())
    protocol = json.loads(json.dumps(protocol, allow_nan=False))  # Stable JSON container types.
    run_config = dict(protocol=protocol, arm=args.arm, seed=args.training_seed, epochs=args.epochs, batch_size=64,
                      total_steps=protocol['total_steps'], output_dir=str(out),
                      prepared_dir=str(Path(args.prepared_dir).resolve()), prepared_audit=cache_audit,
                      cpu_report=str(Path(args.cpu_report).resolve()), cpu_report_sha256=digest(args.cpu_report),
                      parameters=parameter_report(model),
                      deviations=['Original raw positional rows including duplicate JIDs; no deduplication', 'workers=0; original cached graph rows',
                                  'same AdamW decay groups and OneCycle semantics',
                                  'original validation drop_last=True; 5568/5572 used for model selection; test never evaluated',
                                  'Training seed varies; splitseed123; noDRbranch; actualworkers0 preserved',
                                  'ActiveMLP fixedwidths230,230,230,230,229; allocated3026942'])
    parent, history, global_step, first_epoch = None, [], 0, 1
    if args.resume_from:
        checkpoint = rs.inside_run(args.resume_from)
        state = rs.safe_load(checkpoint)
        rs.check_protocol(state, protocol)
        require(read_json(checkpoint.parent.parent / 'config.json')['protocol'] == protocol,
                'Source run configuration differs')
        require(read_json(checkpoint.parent.parent / 'source_record.json') == manifest,
                'Source run provenance differs')
        parent = rs.verify_chain(checkpoint, state)
        projection = rs.validate_projections(checkpoint.parent.parent, state)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        rs.restore_scheduler(scheduler, state['scheduler'])
        require(scheduler.last_epoch == state['global_step'] and scheduler.total_steps == protocol['total_steps'],
                'Restored OneCycle schedule differs')
        history, global_step = state['history'], state['global_step']
        first_epoch = state['completed_epoch'] + 1
        rs.restore_rng(state['rng'], generator, device)  # AFTER construction/loading; before next shuffle.
        run_config['resume'] = dict(checkpoint=str(checkpoint), sha256=digest(checkpoint),
                                   next_epoch=first_epoch, projection_check=projection,
                                   ignored_uncommitted_paths=sorted(x.name for x in checkpoint.parent.parent.glob('.epoch_*.pending.*')),
                                   parent_outputs_read_only=True)
        rs.project(out, state, checkpoint)  # Controlled reconstruction in new output only.
    write_json(out / 'config.json', run_config)
    if not args.resume_from:
        with (out/"INITIAL_STATE.pt").open("xb") as f:
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=rs.pack_scheduler(scheduler),rng=rs.capture_rng(generator,device),protocol=protocol),f)
        write_json(out/"INITIAL_STATE_SHA256.json",dict(SHA256=digest(out/"INITIAL_STATE.pt")))


    def batch(records):
        graph = Batch.from_data_list([r[0] for r in records]).to(device)
        y = torch.tensor([r[1] for r in records], dtype=torch.float32, device=device)
        return graph, y

    def evaluate(records):
        model.eval()
        absolute, square, n = 0., 0., 0
        predictions = []
        with torch.no_grad():
            for start in range(0, (len(records)//64)*64, 64):
                selected = records[start:start + 64]
                graph, y = batch(selected)
                pred = model((graph,None,None))
                require(pred.numel()==len(selected), "Validation output count mismatch")
                pred=pred.reshape(-1)
                require(torch.isfinite(pred).all().item(), 'Nonfinite validation prediction')
                original_prediction = pred.double() * normalization['std'] + normalization['mean']
                original_target = torch.tensor([r[3] for r in selected], dtype=torch.float64, device=device)
                residual = original_prediction - original_target
                absolute += (pred-y).abs().sum().item()*normalization['std']
                square += residual.square().sum().item()
                n += len(selected)
                for jid, yh, yt in zip([r[2] for r in selected], original_prediction.cpu().tolist(),
                                       original_target.cpu().tolist()):
                    predictions.append(dict(jid=jid, prediction=yh, target=yt))
        return dict(mae_eV_per_atom=absolute / n, rmse_eV_per_atom=math.sqrt(square / n)), predictions

    raw_positions=read_json(Path(args.prepared_dir)/'split_manifest.json')['train_raw_positions']
    for epoch in range(first_epoch, args.epochs + 1):
        wall_start=time.perf_counter()
        model.train()
        order = torch.randperm(len(splits['train']), generator=generator).tolist()
        loss_sum, trained = 0., 0
        gradient_steps_checked = 0; epoch_radial_gradient_max=0.
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        for start in range(0, steps_per_epoch * 64, 64):
            records = [splits['train'][j] for j in order[start:start + 64]]
            graph, y = batch(records)
            optimizer.zero_grad(set_to_none=True)
            pred = model((graph,None,None))
            require(pred.numel()==len(records), "Training output count mismatch")
            pred=pred.reshape(-1)
            loss = criterion(pred, y)
            require(torch.isfinite(loss).item(), 'Nonfinite loss; stopping without skips')
            loss.backward()
            require(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
                    'Nonfinite gradient')
            mlp_grads=[p.grad for layer in model.att_layers for p in layer.lin_msg_update.parameters()]
            require(all(g is not None for g in mlp_grads),"Missing active MLP gradient")
            radial_max=max(g.abs().max().item() for g in mlp_grads)
            epoch_radial_gradient_max=max(epoch_radial_gradient_max,radial_max)
            gradient_steps_checked += 1
            optimizer.step()
            scheduler.step()
            global_step += 1
            loss_sum += float(loss.detach().cpu()) * len(records)
            trained += len(records)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start_time
        val, predictions = evaluate(splits['validation'])
        record = dict(epoch=epoch, global_step=global_step, train_normalized_mse=loss_sum / trained,
                      validation=val, shuffle_order_sha256=hashlib.sha256(rs.json_bytes(order)).hexdigest(),
                      trained_records=trained,
                      gradient_audit=dict(steps_checked=gradient_steps_checked,active_MLP_gradient_max=epoch_radial_gradient_max,silenced_weights=0),
                      shuffle_raw_pos_sha256=hashlib.sha256(rs.json_bytes([raw_positions[j] for j in order])).hexdigest(),
                      training_seconds=elapsed, training_crystals_per_second=trained / elapsed,
                      timing_note='training component only; wall files include full epoch/commit/GC')
        if device.type == 'cuda':
            record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        history = history + [dict(record=record, commit_dir=str(out / ('epoch_%03d' % epoch)),
                                  predictions_sha256=hashlib.sha256(rs.json_bytes(predictions)).hexdigest())]
        state = dict(schema=rs.SCHEMA, protocol=protocol, config=run_config,
                     model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=rs.pack_scheduler(scheduler),
                     completed_epoch=epoch, global_step=global_step, rng=rs.capture_rng(generator, device),
                     best=rs.best_from_history(history), history=history,
                     current_metrics=record)
        require(global_step == epoch * steps_per_epoch and scheduler.last_epoch == global_step,
                'Epoch/global schedule step mismatch')
        import shutil
        require(shutil.disk_usage(out).free>=2*1024**3+128*1024**2,'Need 2 GiB reserve plus atomic-write allowance')
        if not cpu_test:require_space(group_id(args.arm,args.training_seed),per_epoch=True)
        parent = rs.commit_epoch(out, state, predictions, order, parent, fault=fault)
        write_json(out/('wall_%03d.json'%epoch),dict(epoch=epoch,seconds=time.perf_counter()-wall_start,
                   includes='shuffle,train,validation,atomic state serialization/read-back/hash,projections,GC'))
        observer=getattr(args,'observer',None)
        if observer:
            require(cpu_test,'Observers allowed only in isolated CPU acceptance')
            observer(epoch,out/('epoch_%03d/state.pt'%epoch))
        print(json.dumps(record), flush=True)
        if (out/"STOP").exists():
            write_json(out/"PAUSED_AFTER_COMMIT.json",dict(epoch=epoch,global_step=global_step,checkpoint=str(out/("epoch_%03d/state.pt"%epoch))))
            return
        if stop == epoch:
            write_json(out / 'paused.json', dict(completed_epoch=epoch,total_plan=args.epochs,scope=protocol['scope']))
            return
    # COMPLETE is published ONLY after the final epoch commit and all projections.
    rs.atomic_projection(out / 'completed.json', rs.json_bytes(dict(status='COMPLETE_CPU_ACCEPTANCE' if cpu_test else 'COMPLETE_FULL_500',
                         epochs=args.epochs, global_step=global_step, no_test_model_selection=True,
                         no_speed_claim=True, last_checkpoint=str(out / ('epoch_%03d/state.pt' % args.epochs)))))
