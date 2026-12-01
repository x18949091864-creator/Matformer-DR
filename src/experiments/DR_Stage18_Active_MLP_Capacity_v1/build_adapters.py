from pathlib import Path
import json,hashlib,ast,difflib
C=Path(__file__).resolve().parent;R=C.parents[1];A=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_Stage18_Active_MLP_Capacity_v1/preparation_20261119T134941_060258Z'))
p=R/'ppaic_s1_full/multiseed/training.py';before=p.read_text();t=before
for old,new in [
('from .runtime import','from .common import'),
('from ppaic_s1_full.original_protocol.data import load_prepared,inspect','from .data import load_prepared,inspect'),
('from .model import Pilot, parameter_report, residual_seed','from .active_mlp import ActiveMLP, parameter_report'),
("args.arm in ('dr','mask') and args.training_seed in (42,3407)","args.arm=='active_mlp' and args.training_seed in (123,42,3407)"),
("model = Pilot(args.arm,config['model'],args.training_seed)","model = ActiveMLP(config['model'])"),
("residual_initialization_seed=residual_seed(args.training_seed)","residual_initialization_seed=None"),
("residual_seed_rule='20261021+training_seed-123'","residual_seed_rule='NOT_APPLICABLE_ACTIVE_MLP'"),
("'MULTISEED_ORIGINAL_500'","'STAGE18_ACTIVE_MLP_FINAL500'"),
('Training seed varies; split seed remains123; residual stream=20261021+training_seed-123','Training seed varies; splitseed123; noDRbranch; actualworkers0 preserved'),
('MASK only:20480 allocated weights lose data gradients; effective capacity is not fully matched','ActiveMLP fixedwidths230,230,230,230,229; allocated3026942')]:
 assert old in t,old;t=t.replace(old,new)
t=t.replace('                pred = model(graph).reshape(-1)','                pred = model((graph,None,None))\n                require(pred.numel()==len(selected), "Validation output count mismatch")\n                pred=pred.reshape(-1)')
t=t.replace('            pred = model(graph).reshape(-1)','            pred = model((graph,None,None))\n            require(pred.numel()==len(records), "Training output count mismatch")\n            pred=pred.reshape(-1)')
i=t.index('            masked_grads =');j=t.index('            optimizer.step()',i)
t=t[:i]+'''            mlp_grads=[p.grad for layer in model.att_layers for p in layer.lin_msg_update.parameters()]
            require(all(g is not None for g in mlp_grads),"Missing active MLP gradient")
            radial_max=max(g.abs().max().item() for g in mlp_grads)
            epoch_radial_gradient_max=max(epoch_radial_gradient_max,radial_max)
            gradient_steps_checked += 1
'''+t[j:]
t=t.replace("radial_data_gradient_max=epoch_radial_gradient_max,silenced_weights=20480 if args.arm=='mask' else 0","active_MLP_gradient_max=epoch_radial_gradient_max,silenced_weights=0")
t=t.replace('        print(json.dumps(record), flush=True)','        print(json.dumps(record), flush=True)\n        if (out/"STOP").exists():\n            write_json(out/"PAUSED_AFTER_COMMIT.json",dict(epoch=epoch,global_step=global_step,checkpoint=str(out/("epoch_%03d/state.pt"%epoch))))\n            return')
s="    write_json(out / 'config.json', run_config)"
t=t.replace(s,s+'''
    if not args.resume_from:
        with (out/"INITIAL_STATE.pt").open("xb") as f:
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=rs.pack_scheduler(scheduler),rng=rs.capture_rng(generator,device),protocol=protocol),f)
        write_json(out/"INITIAL_STATE_SHA256.json",dict(SHA256=digest(out/"INITIAL_STATE.pt")))
''')
ast.parse(t);(C/'training.py').write_text(t)
(A/'source_audit/TRAINING_ADAPTATION.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),t.splitlines(True),fromfile=str(p),tofile=str(C/'training.py'))))
p=R/'ppaic_s1_full/multiseed/rolling.py';t=p.read_text().replace('from .runtime import','from .common import').replace("SCHEMA='ppaic_multiseed_paired_rolling_v1'","SCHEMA='stage18_active_mlp_rolling_v1'")
(C/'rolling.py').write_text(t)
p=R/'ppaic_s1_full/original_protocol/data.py';t=p.read_text();node=next(x for x in ast.parse(t).body if isinstance(x,ast.FunctionDef) and x.name=='load_prepared')
t='from pathlib import Path\nimport gzip,json,math\nfrom .common import require,read_json,digest,inspect_cache\nCOUNTS={"train":44578,"validation":5572}\ndef inspect(directory,audit=None):return inspect_cache(directory,audit)\n\n'+ast.get_source_segment(t,node)+'\n'
(C/'data.py').write_text(t)
run=Path(__import__('matformer_public.paths', fromlist=['location']).location('lab', 'dr-rizhimove/full_original_dense_seed123_v1'))
cfg=json.loads((run/'config.json').read_text());baseline=run.parents[1]/'bandgap_DR/matformer_jarvis_formation_energy'
s14=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1/14_jarvis_fe_ep_mask_final500_test_v1/batch_20261119T104509Z/INPUT_BINDINGS.json'));v=json.loads(s14.read_text())
bind=dict(cache=cfg['prepared_dir'],cache_sha256=cfg['protocol']['cache_sha256'],split_sha256=cfg['protocol']['split_sha256'],normalization=cfg['protocol']['normalization'],original_config=cfg['protocol']['original_baseline_config'],baseline_config=str(baseline/'config.json'),baseline_split=str(baseline/'ids_train_val_test.json'),archive=v['archive'],test_identity=v['test_identity'],graph_kwargs=v['graph_kwargs'],historical_graph_snapshot=v['historical_graph_snapshot'],source_dr_configs={str(seed):str(run/'config.json') if seed==123 else str(run.parent/('multiseed_dr_seed'+str(seed)+'_'+('20261023_180800' if seed==42 else '20261024_155108'))/'config.json') for seed in [123,42,3407]},runtime_workers=0,legacy_config_workers=10,evidence='Actual DR loops and savedrun deviations say workers0')
(C/'BINDINGS.json').write_text(json.dumps(bind,indent=2))
for seed in [123,42,3407]:
 (C/'configs'/('seed_'+str(seed)+'.json')).write_text(json.dumps(dict(seed=seed,model='Standard_Matformer_Active_MLP',parameters=3026942,widths=[230,230,230,230,229],epochs=500,steps_per_epoch=696,total_steps=348000,batch_size=64,accumulation=1,learning_rate=.001,weight_decay=.00001,optimizer='AdamW',scheduler='OneCycleLR',pct_start=.3,AMP=False,gradient_clipping=None,split_seed=123,actual_workers=0,legacy_unused_config_workers=10,train=44578,validation=5572,test=5572,validation_evaluated=5568,selection='FINAL_EPOCH500',unit='eV/atom',normalization=bind['normalization']),indent=2))
print('ADAPTERS_CREATED')
