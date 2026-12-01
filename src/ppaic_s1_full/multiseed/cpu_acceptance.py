"""Four paired CPU 4-step continuous vs2+2 resumes; no GPU/test-set access."""
import argparse,copy,gzip,json,hashlib,traceback
from types import SimpleNamespace
from contextlib import redirect_stdout
from .runtime import *

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','Explicit CPU visibility required')
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',required=True);a=parser.parse_args()
    source=verify_sources();require_space();out=new_output(a.output_dir);install_io_guard(out)
    try:
        T=bootstrap(cpu_only=True)
        from torch_geometric.data import Data
        from .model import Pilot,parameter_report,residual_seed
        from ppaic_s1_full.original_protocol.model import Pilot as FrozenDense
        from ppaic_s1_full.radial_ablation.model import Pilot as FrozenMask
        from . import rolling as rs
        from .training import train
        from .run_train import checkpoint_identity
        from .evaluate import infer_stream,validate_predictions,graph_record
        from .summarize import aggregate,aligned_difference
        meta,split=verify_cache();norm=split['normalization'];frozen=frozen_protocol()
        protected={str(CACHE/n):digest(CACHE/n) for n in ('prepared.json','graphs.jsonl.gz','split_manifest.json','source_record.json','audit/full_cache_audit.json')}
        for v in frozen['seed123_registry'].values():
            run=Path(v['run']);best=read_json(run/'best.json')
            for p in (run/'config.json',run/'best.json',Path(best['checkpoint'])):protected[str(p)]=digest(p)
        data={'train':[],'validation':[]};raw_records={k:[] for k in data};selected={k:[] for k in data};count={k:0 for k in data}
        with gzip.open(CACHE/'graphs.jsonl.gz','rt') as stream:
            for line in stream:
                v=json.loads(line);k=v['partition'];i=count[k];count[k]+=1
                if len(data[k])>=64:continue
                require(v['jid']==split[k+'_jids'][i] and v['raw_pos']==split[k+'_raw_positions'][i],'CPU cache identity differs')
                require(v['label']==float((T.tensor(v['raw_label'],dtype=T.float32)-norm['mean'])/norm['std']),'CPU cache target differs')
                g=graph_record(v,T);data[k].append((g,v['label'],v['jid'],v['raw_label']));raw_records[k].append(v);selected[k].append(v['raw_pos'])
                if all(len(v)==64 for v in data.values()):break
        require([len(v) for v in data.values()]==[64,64],'CPU64/64 unavailable')
        def model_hash(m,part=None):
            h=hashlib.sha256()
            for n,t in m.state_dict().items():
                if part=='residual' and 'geometry_residual.' not in n:continue
                h.update(n.encode());h.update(t.detach().contiguous().numpy().tobytes())
            return h.hexdigest()
        initial={};order_audit={}
        # Explicit compatibility test anchors the newly seed-dependent residual
        # stream to the previous seed123 experiment, rather than silently
        # changing how seed123 would initialize.
        for arm,cls in [('dr',FrozenDense),('mask',FrozenMask)]:
            cpu_seed(123);old=cls('A2-Dense-Radial-Control',meta['config']['model']) if arm=='dr' else cls(meta['config']['model'])
            old_hash=model_hash(old);old_rng=T.get_rng_state().clone()
            cpu_seed(123);new=Pilot(arm,meta['config']['model'],123)
            require(old_hash==model_hash(new) and T.equal(old_rng,T.get_rng_state()),'Seed123 compatibility failed')
            del old,new
        for seed in (42,3407):
            pair={};rngs={}
            for arm in ('dr','mask'):
                cpu_seed(seed);m=Pilot(arm,meta['config']['model'],seed)
                require(parameter_report(m)['total']==3026881 and parameter_report(m)['residual']==146240,'Parameter count differs')
                pair[arm]=model_hash(m);rngs[arm]=T.get_rng_state().clone()
                initial[group_id(arm,seed)]=dict(initial_model_sha256=pair[arm],residual_initial_sha256=model_hash(m,'residual'),
                    residual_seed=residual_seed(seed),post_constructor_cpu_rng_sha256=hashlib.sha256(rngs[arm].numpy().tobytes()).hexdigest(),parameters=parameter_report(m))
                del m
            require(pair['dr']==pair['mask'] and T.equal(rngs['dr'],rngs['mask']),'Same seed initialization/RNG mismatch')
            schedule={}
            for arm in ('dr','mask'):
                gen=shuffle_generator(seed);shas=[]
                for epoch in range(500):
                    order=T.randperm(44578,generator=gen).tolist()
                    shas.append(hashlib.sha256(rs.json_bytes(order)).hexdigest())
                schedule[arm]=shas
            require(schedule['dr']==schedule['mask'],'Same seed500-epoch shuffle schedule differs')
            order_audit[str(seed)]=dict(epoch_sha256=schedule['dr'],paired_all500_equal=True)
        require(initial['dr_seed42']['initial_model_sha256']!=initial['dr_seed3407']['initial_model_sha256'],'Training seed does not affect model')
        require(initial['dr_seed42']['residual_initial_sha256']!=initial['dr_seed3407']['residual_initial_sha256'],'Training seed does not affect residual')
        require(all(x!=y for x,y in zip(order_audit['42']['epoch_sha256'],order_audit['3407']['epoch_sha256'])),'Different seed shuffle did not change')
        write_json(out/'RANDOMNESS_AUDIT.json',dict(initialization=initial,shuffle_500_epochs=order_audit,seed123_initialization_compatibility=True,split_seed=123))
        print('PASS initialization and500-epoch shuffle audit',flush=True)
        groups={};compared_elements=0;compared_tensors=0;actual_orders={}
        def equal(x,y):
            nonlocal compared_elements,compared_tensors
            if isinstance(x,T.Tensor):
                require(isinstance(y,T.Tensor) and x.dtype==y.dtype and T.equal(x,y),'Tensor state difference')
                compared_elements+=x.numel();compared_tensors+=1
            elif isinstance(x,dict):
                require(x.keys()==y.keys(),'State keys differ')
                for k in x:equal(x[k],y[k])
            elif isinstance(x,(list,tuple)):
                require(type(x)==type(y) and len(x)==len(y),'Sequence differs')
                for u,v in zip(x,y):equal(u,v)
            else:require(x==y,'Scalar state differs')
        for seed in (42,3407):
            for arm in ('dr','mask'):
                group=group_id(arm,seed);baseline={};observed=[]
                def continuous(epoch,path):baseline[epoch]=rs.safe_load(path)
                def split_observe(epoch,path):
                    state=rs.safe_load(path);ref=baseline[epoch]
                    for k in ('protocol','model','optimizer','scheduler','rng','global_step'):equal(ref[k],state[k])
                    for k in ('validation','train_normalized_mse','shuffle_order_sha256','shuffle_raw_pos_sha256','trained_records','gradient_audit'):equal(ref['current_metrics'][k],state['current_metrics'][k])
                    require(ref['best']['epoch']==state['best']['epoch'],'Best epoch changed')
                    for n in ('validation.json.gz','order.json.gz'):
                        require(gzip.decompress((Path(ref['history'][-1]['commit_dir'])/n).read_bytes())==gzip.decompress((path.parent/n).read_bytes()),'Validation or shuffle bytes differ')
                    observed.append(epoch)
                def execute(name,stop=None,resume=None,observer=None):
                    d=out/(group+'_'+name);d.mkdir();write_json(d/'source_record.json',source)
                    args=SimpleNamespace(user_authorized_training=True,user_authorized_gpu=False,device='cpu',arm=arm,training_seed=seed,
                        epochs=4,cpu_acceptance=True,acceptance_data=(data,meta,norm),prepared_dir=str(CACHE),prepared_audit=str(CACHE/'audit/full_cache_audit.json'),
                        cpu_report=str(CACHE/'audit/full_cache_audit.json'),pause_after_epoch=stop,resume_from=resume,observer=observer)
                    with (out/(group+'_'+name+'.log')).open('x') as log:
                        with redirect_stdout(log):train(args,d)
                    return d
                cont=execute('continuous',observer=continuous)
                paused=execute('paused',stop=2,observer=split_observe)
                cp=paused/'epoch_002/state.pt';parent_state=rs.safe_load(cp);parent=rs.verify_chain(cp,parent_state);previous=digest(cp)
                fault=copy.deepcopy(baseline[3]);fault['history']=copy.deepcopy(parent_state['history'])+[copy.deepcopy(baseline[3]['history'][-1])]
                fault['history'][-1]['commit_dir']=str(paused/'epoch_003');fault['best']=rs.best_from_history(fault['history'])
                preds=json.loads(gzip.decompress((cont/'epoch_003/validation.json.gz').read_bytes()));order=json.loads(gzip.decompress((cont/'epoch_003/order.json.gz').read_bytes()))
                def fail(epoch,stream):stream.write(b'partial');raise OSError('Injected partial write')
                try:rs.commit_epoch(paused,fault,preds,order,parent,fault=fail)
                except OSError as e:require('Injected' in str(e),'Unexpected file error')
                else:raise AssertionError('Write failure not injected')
                require(not(paused/'epoch_003').exists() and digest(cp)==previous,'Incomplete state published')
                rs.verify_chain(cp,parent_state)
                resumed=execute('resumed',resume=str(cp),observer=split_observe)
                require(observed==[1,2,3,4],'Missing epoch comparison')
                final=rs.safe_load(resumed/'epoch_004/state.pt');rs.verify_chain(resumed/'epoch_004/state.pt',final,allow_completed=True)
                require(final['global_step']==4 and final['scheduler']['total_steps']==4 and final['scheduler']['last_epoch']==4,'Schedule reset on resume')
                require(final['protocol']['initial_model_sha256']==initial[group]['initial_model_sha256'],'Recorded seed initialization differs')
                for field,value in [('training_seed',3407 if seed==42 else 42),('seed',3407 if seed==42 else 42),('arm','mask' if arm=='dr' else 'dr'),('cache_sha256','0'*64),('split_sha256','0'*64),('epochs',500),('group_id','foreign')]:
                    bad=copy.deepcopy(parent_state['protocol']);bad[field]=value
                    try:rs.check_protocol(parent_state,bad)
                    except RuntimeError:pass
                    else:raise AssertionError('Foreign '+field+' accepted')
                for other in GROUPS:
                    if other==group:continue
                    try:rs.inside_run(cp,expected_group=other)
                    except RuntimeError:pass
                    else:raise AssertionError('Cross-group owner accepted')
                try:checkpoint_identity(cp,arm,seed,formal=True)
                except RuntimeError:pass
                else:raise AssertionError('CPU4-step checkpoint accepted for formal348000-step run')
                try:rs.verify_chain(resumed/'epoch_004/state.pt',final)
                except RuntimeError:pass
                else:raise AssertionError('Completed run accepted for resume')
                require(len((resumed/'metrics.jsonl').read_text().splitlines())==4,'Duplicate metrics')
                for d in (cont,resumed):require(len(list(d.glob('epoch_*/state.pt')))==2 and len(list(d.glob('epoch_*/best_model.pt')))<=1,'Retention failed')
                audit=[baseline[i]['current_metrics']['gradient_audit'] for i in range(1,5)]
                if arm=='mask':require(all(v['radial_data_gradient_max']==0 and v['silenced_weights']==20480 for v in audit),'Mask gradient leakage')
                else:require(any(v['radial_data_gradient_max']>0 for v in audit),'DR residual radial block inactive')
                actual_orders[group]=[baseline[i]['current_metrics']['shuffle_order_sha256'] for i in range(1,5)]
                groups[group]=dict(status='PASS',arm=arm,training_seed=seed,initialization=initial[group],compared_epochs=observed,
                    continuous=str(cont),paused=str(paused),resumed=str(resumed),max_abs_error=0,global_step=4,scheduler_last_epoch=4,
                    continuous_steps=4,interrupted_resumed_steps=4,gradient_audit=audit,partial_write_safe=True,retention=True)
                write_json(out/(group+'_ACCEPTANCE.json'),groups[group]);print('PASS '+group+' continuous/resume/gradient/foreign-checkpoint',flush=True)
                del baseline,final,parent_state,fault
        for s in (42,3407):require(actual_orders[group_id('dr',s)]==actual_orders[group_id('mask',s)],'Actual same-seed optimizer runs shuffled differently')
        # Foreign old123 schemas are rejected without deserializing weights.
        for old in (HOME/'full_original_dense_seed123_v1/epoch_500/state.pt',HOME/'full_original_direct_radial_mask_seed123_20261023_104158/epoch_500/state.pt'):
            try:rs.inside_run(old)
            except RuntimeError:pass
            else:raise AssertionError('Frozen seed123 checkpoint accepted')
        # The actual inventory verifier is tested on an isolated fixture;
        # neither real source nor true manifest is edited for a negative test.
        fixture=out/'source_fixture';fixture.mkdir()
        with (fixture/'model.py').open('x') as stream:stream.write('value = 1\n')
        inventory=dict(sources={'model.py':digest(fixture/'model.py')},assets={});verify_inventory(fixture,inventory)
        bad_inventory=copy.deepcopy(inventory);bad_inventory['sources']['model.py']='0'*64
        try:verify_inventory(fixture,bad_inventory)
        except RuntimeError:pass
        else:raise AssertionError('Wrong source hash accepted')
        fixture_entries={}
        for i,s in enumerate((123,42,3407)):
            for arm in ('dr','mask'):
                rows=[dict(raw_pos=k,jid='duplicate_jid',target=float(k),prediction=float(k)+.1+i*.1+(.05 if arm=='mask' else 0)) for k in (0,1)]
                fixture_entries[(s,arm)]=dict(rows=rows,validation_mae=.1+i*.1)
        summary=aggregate(fixture_entries)
        require(abs(summary['paired_difference_mean_meV']-50)<1e-9 and abs(summary['summary']['dr']['validation_MAE_std_ddof1']-.1)<1e-12,'Summary sample-SD or sign wrong')
        require(aligned_difference(fixture_entries[(42,'dr')]['rows'],list(reversed(fixture_entries[(42,'mask')]['rows'])))['n']==2,'Pairing used JID/order instead of raw_pos')
        try:validate_predictions([fixture_entries[(42,'dr')]['rows'][0]]*2,fixture_entries[(42,'dr')]['rows'])
        except RuntimeError:pass
        else:raise AssertionError('Duplicate raw_pos accepted')
        missing=dict(fixture_entries);missing.pop((42,'mask'))
        try:aggregate(missing)
        except RuntimeError:pass
        else:raise AssertionError('Missing/favorable seed subset accepted')
        # Shared actual inference helper CPU check, including final4 records.
        m=Pilot('mask',meta['config']['model'],3407);state=rs.safe_load(Path(groups['mask_seed3407']['resumed'])/'epoch_004/state.pt');m.load_state_dict(state['model'],strict=True)
        expected=[]
        def fixture_stream():
            for i in range(68):
                g,yn,jid,y=data['validation'][i%64];item=dict(raw_pos=i,jid=jid,target=y);expected.append(item);yield g,item,yn
        before_inference=model_hash(m)
        predicted,em=infer_stream(m,fixture_stream(),norm,'cpu',out/'EVALUATION_CPU_FIXTURE.jsonl')
        validate_predictions(predicted,expected);require(em['count']==68 and not m.training,'Evaluation tail/eval failed')
        require(all(p.grad is None for p in m.parameters()),'Evaluation unexpectedly generated parameter gradients')
        require(model_hash(m)==before_inference,'Evaluation changed model state')
        require(source==verify_sources() and all(digest(p)==h for p,h in protected.items()),'Frozen source/cache/results changed')
        require_space()
        report=dict(status='PASS_MULTISEED_CPU',cpu_only=True,source_record=source,software_versions=software_versions(),
            checks={k:True for k in ('cache_protocol','initialization_alignment','different_seeds','shuffle_alignment_500_epochs','four_group_resume','checkpoint_rejection','atomicity','mask_gradient','evaluation_helpers','source_integrity')},
            groups=groups,randomness_audit=str(out/'RANDOMNESS_AUDIT.json'),randomness_audit_sha256=digest(out/'RANDOMNESS_AUDIT.json'),
            tensor_elements_compared=compared_elements,tensors_compared=compared_tensors,max_abs_error=0,
            actual_CPU_orders=actual_orders,cpu_sample_raw_positions=selected,cpu_train=64,cpu_validation=64,
            formal_train=44578,formal_validation=5572,formal_steps=348000,split_seed=123,
            total_CPU_optimizer_steps=32,real_graph_constructions=0,test_labels_read=False,cuda_initialized=False,
            protected_sha256=protected,free_bytes=shutil.disk_usage(HOME).free,
            evaluation_helper_tail_count=68,summary_fixture_only=True,
            limitations=['CPU exact equality is not a promise of GPU bitwise resume equality','Mask20480 allocated weights lose data gradients; effective capacity not matched','All Test evaluations are deferred to explicit post-training authorization'])
        write_json(out/'MULTISEED_CPU_ACCEPTANCE.json',report)
    except BaseException:write_json(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    print('PASS ALL '+str(out/'MULTISEED_CPU_ACCEPTANCE.json'),flush=True)

if __name__=='__main__':main()
