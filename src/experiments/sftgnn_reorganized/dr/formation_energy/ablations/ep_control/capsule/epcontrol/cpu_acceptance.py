"""One cached CPU4-epoch run versus2+2 recovery; never access Test/GPU/history weights."""
import os,sys,json,gzip,copy,hashlib,ast,traceback,time
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
from .runtime import *

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1' and sys.dont_write_bytecode,'Explicit CPU-only/no bytecode required')
    require(not(PREP/'EP_CONTROL_CPU_ACCEPTANCE.json').exists(),'Do not overwrite CPU receipt')
    require(shutil.disk_usage(HOME).free>=RESERVE+384*1024**2,'CPU test needs reserve plus384MiB')
    source=verify_sources();meta,split=verify_cache();install_io_guard(PREP)
    def audit(event,args):
        if event=='open' and not isinstance(args[0],int) and Path(os.fsdecode(args[0])).suffix in ('.pt','.pth','.ckpt'):
            require(PREP in Path(os.fsdecode(args[0])).resolve().parents,'Historical checkpoint access forbidden')
    sys.addaudithook(audit)
    start=time.monotonic();T=bootstrap(cpu_only=True)
    from torch_geometric.data import Data
    from .model import Pilot,parameter_report
    from .training import train,DERIVATION_AUDIT as td
    from . import rolling as rs
    from .evaluate import infer_stream,validate_predictions,metrics,graph_record,DERIVATION_AUDIT as ed
    from .run_train import checkpoint_identity
    from .derive import derived
    design=read_json(DESIGN/'CPU_ACCEPTANCE.json');reference={};protected={str(p):digest(p) for p in CACHE.glob('*') if p.is_file()}
    # No lookup for Baseline/EC weights. Only source/metadata/design receipts and
    # this task's newly produced CPU states may be opened.
    init={};shuffle={};gradient_entrances={}
    for seed in (123,42,3407):
        cpu_seed(seed);m=Pilot(ARM,meta['config']['model'],seed);h=hashlib.sha256()
        for n,t in m.state_dict().items():h.update(n.encode());h.update(t.detach().contiguous().numpy().tobytes())
        require(h.hexdigest()==design['initialization']['endpoint_product_seed'+str(seed)]['all_state_sha256'],'New signature adapter changed initialization')
        require(parameter_report(m)['total']==3026881 and parameter_report(m)['residual']==146240,'EP architecture changed')
        rng=hashlib.sha256(T.get_rng_state().numpy().tobytes()).hexdigest()
        require(rng==design['initialization']['endpoint_product_seed'+str(seed)]['post_constructor_rng_sha256'],'Constructor RNG differs')
        init[str(seed)]=dict(sha256=h.hexdigest(),parameters=parameter_report(m),post_constructor_rng_sha256=rng)
        probe_gen=T.Generator(device='cpu').manual_seed(9988)
        features=T.randn(64,385,generator=probe_gen);features[:,384]=0.;features.requires_grad_();entrances=0
        for layer in m.backbone.att_layers:
            layer.geometry_residual[0].zero_grad();features.grad=None
            layer.geometry_residual[0](features).sum().backward()
            require(int(T.count_nonzero(features.grad[:,256:384]))==0,'Direct radial input leakage')
            require(int(T.count_nonzero(layer.geometry_residual[0].weight.grad[:,384:]))==0,'Fixed-zero geo input changed')
            entrances+=int(T.count_nonzero(layer.geometry_residual[0].weight.grad[:,256:384]))
        require(entrances==20480,'Endpoint-product weight entries are not active')
        oldgrad=design['gradient_checks']['endpoint_product_seed'+str(seed)]
        require(sum(v['replacement_nonzero'] for v in oldgrad['steps'][1]['residual_layers'])==20480 and oldgrad['direct_radial_input_grad_nonzero']==0,'Frozen full-model gradient receipt incomplete')
        gradient_entrances[str(seed)]=dict(fresh_linear_gradient_entries=entrances,direct_z_input_gradient_entries=0,frozen_full_model_second_step_entries=20480)
        del m
        gen=shuffle_generator(seed);hs=hashlib.sha256()
        for epoch in range(500):
            order=T.randperm(44578,generator=gen);hs.update(order.numpy().tobytes())
            if epoch<4:require(hashlib.sha256(rs.json_bytes(order.tolist())).hexdigest()==design['shuffle_500_epochs'][str(seed)]['epoch_sha256'][epoch],'First4 order JSON differs')
        require(hs.hexdigest()==design['shuffle_500_epochs'][str(seed)]['permutation_stream_sha256'],'Full500 permutation stream differs')
        shuffle[str(seed)]=dict(all500_match_design_and_history=True,sha256=hs.hexdigest())
    print('PASS three-seed initialization and all500 shuffle streams',flush=True)
    data={'train':[],'validation':[]};fixture={k:[] for k in data};raw_fixture={k:[] for k in data};counts={k:0 for k in data}
    with gzip.open(CACHE/'graphs.jsonl.gz','rt') as f:
        for line in f:
            v=json.loads(line);k=v['partition'];j=counts[k];counts[k]+=1
            if len(data[k])>=64:continue
            require(v['raw_pos']==split[k+'_raw_positions'][j] and v['jid']==split[k+'_jids'][j],'Cache fixture position differs')
            require(v['label']==float((T.tensor(v['raw_label'],dtype=T.float32)-split['normalization']['mean'])/split['normalization']['std']),'Fixture normalization differs')
            g=graph_record(v,T);data[k].append((g,v['label'],v['jid'],v['raw_label']));fixture[k].append(v['raw_pos']);raw_fixture[k].append(v)
            if all(len(x)==64 for x in data.values()):break
    require(all(len(x)==64 for x in data.values()),'Need64 train and64 validation cached graphs')
    tensor_elements=0;tensor_count=0
    def equal(a,b):
        nonlocal tensor_elements,tensor_count
        if isinstance(a,T.Tensor):
            require(isinstance(b,T.Tensor) and a.dtype==b.dtype and T.equal(a,b),'CPU tensor mismatch')
            tensor_elements+=a.numel();tensor_count+=1
        elif isinstance(a,dict):
            require(a.keys()==b.keys(),'Dictionary keys differ')
            for k in a:equal(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            require(type(a)==type(b) and len(a)==len(b),'Sequence differs')
            for x,y in zip(a,b):equal(x,y)
        else:require(a==b,'Scalar state differs')
    root=PREP/'cpu_runs';root.mkdir();observed=[]
    def continuous(epoch,path):reference[epoch]=rs.safe_load(path)
    def split_observer(epoch,path):
        s=rs.safe_load(path);ref=reference[epoch]
        for k in ('protocol','model','optimizer','scheduler','rng','global_step'):equal(ref[k],s[k])
        for k in ('validation','train_normalized_mse','shuffle_order_sha256','shuffle_raw_pos_sha256','trained_records','gradient_audit'):equal(ref['current_metrics'][k],s['current_metrics'][k])
        require(ref['best']['epoch']==s['best']['epoch'],'Best validation epoch differs')
        for n in ('validation.json.gz','order.json.gz'):
            require(gzip.decompress((Path(ref['history'][-1]['commit_dir'])/n).read_bytes())==gzip.decompress((path.parent/n).read_bytes()),'Prediction/order bytes differ')
        observed.append(epoch)
    def execute(name,pause=None,resume=None,observer=None):
        out=root/name;out.mkdir();write_json(out/'source_record.json',source)
        a=SimpleNamespace(user_authorized_training=True,user_authorized_gpu=False,device='cpu',arm=ARM,training_seed=123,
            epochs=4,cpu_acceptance=True,acceptance_data=(data,meta,split['normalization']),prepared_dir=str(CACHE),
            prepared_audit=str(CACHE/'audit/full_cache_audit.json'),cpu_report=str(DESIGN/'CPU_ACCEPTANCE.json'),
            pause_after_epoch=pause,resume_from=resume,observer=observer)
        with (PREP/(name+'.log')).open('x') as log:
            with redirect_stdout(log):train(a,out)
        return out
    cont=execute('continuous',observer=continuous);print('PASS continuous CPU4 epochs/4 steps',flush=True)
    paused=execute('paused',pause=2,observer=split_observer);cp=paused/'epoch_002/state.pt';s2=rs.safe_load(cp);parent=rs.verify_chain(cp,s2)
    cp_before=digest(cp);fault_state=copy.deepcopy(reference[3]);fault_state['history']=copy.deepcopy(s2['history'])+[copy.deepcopy(reference[3]['history'][-1])]
    fault_state['history'][-1]['commit_dir']=str(paused/'epoch_003');fault_state['best']=rs.best_from_history(fault_state['history'])
    predictions=json.loads(gzip.decompress((cont/'epoch_003/validation.json.gz').read_bytes()));order=json.loads(gzip.decompress((cont/'epoch_003/order.json.gz').read_bytes()))
    def fail(epoch,f):f.write(b'partial-write');raise OSError('Injected interrupted state write')
    try:rs.commit_epoch(paused,fault_state,predictions,order,parent,fault=fail)
    except OSError as e:require('Injected' in str(e),'Unexpected write error')
    else:raise RuntimeError('Fault was not exercised')
    require(not(paused/'epoch_003').exists() and digest(cp)==cp_before,'Partial epoch was committed')
    rs.verify_chain(cp,s2)
    parent_protected={str(p):digest(p) for p in paused.rglob('*') if p.is_file()}
    resumed=execute('resumed',resume=str(cp),observer=split_observer)
    require(observed==[1,2,3,4],'CPU comparison missed epochs')
    final=rs.safe_load(resumed/'epoch_004/state.pt');rs.verify_chain(resumed/'epoch_004/state.pt',final,allow_completed=True)
    require(all(digest(p)==v for p,v in parent_protected.items()),'Resume mutated read-only parent')
    require(final['global_step']==4 and final['scheduler']['last_epoch']==4 and final['scheduler']['total_steps']==4,'CPU4-plan schedule reset')
    require(len((resumed/'metrics.jsonl').read_text().splitlines())==4,'Repeated epoch metrics')
    # Wrong model/seed/cache/source/schedule/group must fail before loading any
    # historical model. Strict equality also covers decay parameter groups.
    rejections=[]
    for field,value in [('arm','dr'),('training_seed',42),('seed',42),('cache_sha256','0'*64),('split_sha256','0'*64),('epochs',500),('group_id','ep_control_seed3407'),('input_transform','radial'),('control_id','Dense'),('full_sources',{}),('learning_rate',.02),('model_state_spec',{})]:
        expected=copy.deepcopy(s2['protocol']);expected[field]=value
        try:rs.check_protocol(s2,expected)
        except RuntimeError:rejections.append(field)
        else:raise RuntimeError('Foreign '+field+' accepted')
    for seed in (42,3407):
        try:rs.inside_run(cp,expected_group=group_id(ARM,seed))
        except RuntimeError:pass
        else:raise RuntimeError('Cross-seed owner accepted')
    try:rs.check_protocol(final,final['protocol'])
    except RuntimeError:pass
    else:raise RuntimeError('Completed run accepted for repeat resume')
    try:checkpoint_identity(cp,123,formal=True)
    except RuntimeError:pass
    else:raise RuntimeError('CPU4 state accepted as500 epoch GPU state')
    badlog=PREP/'bad_log_fixture';badlog.mkdir()
    with (badlog/'metrics.jsonl').open('x') as f:f.write(json.dumps({'epoch':999})+'\n')
    try:rs.validate_projections(badlog,s2)
    except RuntimeError:pass
    else:raise RuntimeError('Divergent log accepted')
    # Check validation-minimum / earliest-tie selection with no Test values.
    h=copy.deepcopy(reference[4]['history'])
    for entry,val in zip(h,(.3,.1,.1,.2)):entry['record']['validation']['mae_eV_per_atom']=val
    require(rs.best_from_history(h)['epoch']==2,'Best selection/tie rule changed')
    # Best checkpoint from ACTUAL CPU chain, strict loading into EP model,
    # shared evaluation helper and final incomplete batch. Only Val fixtures.
    best=Path(final['best']['checkpoint']);weights=rs.safe_load(best)
    require(weights['schema']==rs.SCHEMA and weights['protocol']==final['protocol'] and weights['epoch']==final['best']['epoch'],'Best checkpoint schema')
    model=Pilot(ARM,meta['config']['model'],123);model.load_state_dict(weights['model'],strict=True);before_model={n:t.clone() for n,t in model.state_dict().items()}
    expected=[]
    def fixtures():
        for i in range(68):
            g,yn,jid,y=data['validation'][i%64];v=dict(raw_pos=i,jid=jid,target=y);expected.append(v);yield g,v,yn
    output,em=infer_stream(model,fixtures(),split['normalization'],'cpu',PREP/'CPU_EVALUATION_FIXTURE.jsonl')
    validate_predictions(output,expected);require(len(output)==68 and not model.training,'CPU eval tail/eval failed')
    require(all(p.grad is None for p in model.parameters()),'Evaluation generated gradients')
    require(all(T.equal(t,before_model[n]) for n,t in model.state_dict().items()),'Evaluation updated parameters/buffers')
    full_expected=[dict(raw_pos=i,jid='deliberately_nonunique_jid',target=float(i)) for i in range(5572)]
    full_rows=[dict(v,prediction=v['target']) for v in full_expected];validate_predictions(full_rows,full_expected)
    require(metrics(full_rows)==dict(count=5572,mae=0.,rmse=0.),'5572 schema/record weighting fixture')
    try:validate_predictions([full_rows[0]]*5572,full_expected)
    except RuntimeError:pass
    else:raise RuntimeError('Duplicate raw_pos accepted')
    require(len(range(0,(5572//64)*64,64))*64==5568 and 44578//64==696,'Full record-count arithmetic')
    # File-lock collision tested with same-process independent fds on a fixture,
    # never open the live physical-GPU lock or query any device during acceptance.
    with exclusive_lock(PREP/'cpu_gpu_lock_fixture'):
        try:
            with exclusive_lock(PREP/'cpu_gpu_lock_fixture'):pass
        except RuntimeError:pass
        else:raise RuntimeError('Lock collision not rejected')
    for env in ({'CUDA_VISIBLE_DEVICES':'0','CUDA_DEVICE_ORDER':'PCI_BUS_ID'},{'CUDA_VISIBLE_DEVICES':'GPU-foreign','CUDA_DEVICE_ORDER':'PCI_BUS_ID'}):
        try:validate_gpu_selection(env)
        except RuntimeError:pass
        else:raise RuntimeError('GPU0/foreign environment accepted')
    validate_gpu_selection({'CUDA_VISIBLE_DEVICES':GPU1,'CUDA_DEVICE_ORDER':'PCI_BUS_ID'})
    # Exercise entry authorization gates without acquiring the live GPU lock or
    # invoking any device query. No report/flags can implicitly authorize GPU.
    from .run_train import main as launch_main
    from .evaluate import main as eval_main
    argv=sys.argv
    try:
        for fn,arguments in [(launch_main,['--training-seed','123','--output-dir',str(PREP/'must_not_exist')]),(eval_main,[])]:
            sys.argv=['cpu_authorization_fixture']+arguments
            try:fn()
            except RuntimeError:pass
            else:raise RuntimeError('Unauthorized entry was accepted')
    finally:sys.argv=argv
    require(final['protocol']['control_id']==CONTROL_ID and final['protocol']['input_transform']=='h_i_times_h_j_no_direct_z_v1','Wrong EP protocol')
    require(any(reference[i]['current_metrics']['gradient_audit']['replacement_data_gradient_max']>0 for i in (2,3,4)),'EP replacement branch inactive')
    derivation={'training':td,'rolling':rs.DERIVATION_AUDIT,'evaluate':ed}
    require(all(all(v is True for v in x['checks'].values()) for x in derivation.values()),'Derivation checks fail')
    require(source==verify_sources() and all(digest(p)==v for p,v in protected.items()),'Frozen source/cache changed')
    for out in (cont,resumed):
        require(len(list(out.glob('epoch_*/state.pt')))==2 and len(list(out.glob('epoch_*/best_model.pt')))<=1,'Rolling retention mismatch')
    result=dict(status='PASS_EP_CONTROL_CPU',cpu_only=True,source_record=source,software_versions=software_versions(),
        checks={k:True for k in ('initialization','shuffle_500','gradient','continuous_resume','atomicity','foreign_rejection','best_selection','evaluation_contract','gpu_lock','source_integrity','derivation')},
        initialization=init,shuffle_500=shuffle,gradient_entrances=gradient_entrances,derivation=derivation,fixture_raw_positions=fixture,
        CPU_training_seed=123,continuous_epochs=4,continuous_steps=4,resumed_epochs=[1,2,3,4],split_steps=4,total_CPU_optimizer_steps=8,
        CPU_train=64,CPU_validation=64,formal_train=44578,formal_validation=5572,formal_epochs=500,formal_steps=348000,
        same_schedule_from_start=True,compared_state_fields=['model','optimizer','scheduler','python_rng','numpy_rng','torch_cpu_rng','shuffle_generator_rng','protocol','global_step','validation_predictions','best_epoch','shuffle_order'],
        tensors_compared=tensor_count,tensor_elements_compared=tensor_elements,max_abs_difference=0.,
        continuous=str(cont),paused=str(paused),resumed=str(resumed),best_CPU_checkpoint=str(best),
        rejected_protocol_fields=rejections,evaluation_real_validation_fixture_rows=68,evaluation_synthetic_schema_rows=5572,
        GPU_operations=0,real_Test_inference=0,Test_labels_read=False,new_graph_constructions=0,historical_checkpoint_files_read=0,
        protected_sha256=protected,parent_resume_inputs_unchanged=True,
        elapsed_seconds=time.monotonic()-start,free_bytes_after=shutil.disk_usage(HOME).free,
        limitations=['One short CPU4 versus2+2 experiment uses seed123; seeds42/3407 initialization/shuffle and previously frozen branch gradients are verified, not separate resumed trainings',
            'CPU equality does not promise GPU bitwise equality','No actual full5572 Test inference performed; only metadata/schema fixture and68 cached Validation predictions',
            'Formal GPU availability/performance not probed, and cumulative disk readiness is reported separately'])
    write_json(PREP/'EP_CONTROL_CPU_ACCEPTANCE.json',result)
    print('PASS EP CONTROL CPU continuous/resume/evaluation/guards '+str(PREP),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:write_json(PREP/'CPU_FAILURE.json',dict(traceback=traceback.format_exc()));raise
