"""One 4-step continuous run versus 2+2 CPU resume; no formal/GPU training."""
import argparse,os,json,gzip,copy,shutil
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
from .runtime import *

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU visibility required')
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);a=p.parse_args()
    require(shutil.disk_usage(HOME).free>=3*1024**3,'Need reserve and CPU acceptance budget')
    source=verify_sources();out=new_output(a.output_dir);install_io_guard(out)
    try:
        T=bootstrap(cpu_only=True)
        from torch_geometric.data import Data
        from ppaic_s1_full.original_protocol.data import inspect
        from ppaic_s1_full.original_protocol.model import Pilot as Dense
        from .model import Pilot,parameter_report
        from .training import train
        from . import rolling as rs
        from .run_ablation import validate_gpu_selection,require_space,GPU1
        cache=HOME/'prepared_original_dense_seed123_v1';audit=cache/'audit/full_cache_audit.json'
        meta,split=inspect(cache,audit);norm=split['normalization']
        dense_run=HOME/'full_original_dense_seed123_v1';dense_cfg=read_json(dense_run/'config.json')
        dense_protocol=dense_cfg['protocol']
        require(meta['config']==dense_protocol['original_baseline_config'] and norm==dense_protocol['normalization'],'Dense config/normalization differs')
        protected={str(f):digest(f) for f in [dense_run/'config.json',dense_run/'best.json',dense_run/'epoch_490/best_model.pt',cache/'prepared.json',cache/'split_manifest.json']}
        data={'train':[],'validation':[]};selected={k:[] for k in data};counts={k:0 for k in data}
        with gzip.open(cache/'graphs.jsonl.gz','rt') as f:
            for line in f:
                v=json.loads(line);k=v['partition'];i=counts[k];counts[k]+=1
                if len(data[k])>=64:continue
                require(v['jid']==split[k+'_jids'][i] and v['raw_pos']==split[k+'_raw_positions'][i],'CPU row identity differs')
                origin=T.tensor(v['origin']);e=len(origin)
                require(v['label']==float((T.tensor(v['raw_label'],dtype=T.float32)-norm['mean'])/norm['std']),'CPU normalized target differs')
                g=Data(x=T.tensor(v['x'],dtype=T.float32),edge_index=T.tensor(v['edge_index'],dtype=T.long),
                       edge_attr=T.tensor(v['edge_attr'],dtype=T.float32),pilot_geo=T.zeros(e,1),pilot_gate=T.zeros(e),pilot_physical=origin==1)
                data[k].append((g,v['label'],v['jid'],v['raw_label']));selected[k].append(v['raw_pos'])
                if all(len(v)==64 for v in data.values()):break
        require([len(data[k]) for k in data]==[64,64],'CPU first64/64 unavailable')
        cpu_seed(123);ref=Dense('A2-Dense-Radial-Control',meta['config']['model']);rng=T.get_rng_state().clone()
        cpu_seed(123);ab=Pilot(meta['config']['model'])
        require(T.equal(rng,T.get_rng_state()),'Ablation construction consumed extra RNG')
        require(all(T.equal(v,ab.state_dict()[k]) for k,v in ref.state_dict().items()),'Initialization tensors differ')
        require(parameter_report(ref)==parameter_report(ab) and parameter_report(ab)['total']==3026881,'Parameter allocation differs')
        del ref,ab
        baseline={};observed=[];compared_elements=0;compared_tensors=0
        def equal(x,y):
            nonlocal compared_elements,compared_tensors
            if isinstance(x,T.Tensor):
                require(isinstance(y,T.Tensor) and x.dtype==y.dtype and T.equal(x,y),'Tensor difference')
                compared_elements+=x.numel();compared_tensors+=1
            elif isinstance(x,dict):
                require(x.keys()==y.keys(),'State keys differ')
                for k in x:equal(x[k],y[k])
            elif isinstance(x,(list,tuple)):
                require(type(x)==type(y) and len(x)==len(y),'State sequence differs')
                for u,v in zip(x,y):equal(u,v)
            else:require(x==y,'Scalar differs')
        def observe_cont(epoch,path):baseline[epoch]=rs.safe_load(path)
        def observe_split(epoch,path):
            s=rs.safe_load(path);r=baseline[epoch]
            for k in ('protocol','model','optimizer','scheduler','rng','global_step'):equal(r[k],s[k])
            for k in ('validation','train_normalized_mse','shuffle_order_sha256','global_step','trained_records','mask_gradient_audit'):equal(r['current_metrics'][k],s['current_metrics'][k])
            require(r['best']['epoch']==s['best']['epoch'],'Best epoch differs')
            for n in ('order.json.gz','validation.json.gz'):
                require(gzip.decompress((Path(r['history'][-1]['commit_dir'])/n).read_bytes())==gzip.decompress((path.parent/n).read_bytes()),'Order/predictions differ')
            observed.append(epoch)
        def execute(name,stop=None,resume=None,observer=None):
            d=out/name;d.mkdir();write_json(d/'source_record.json',source)
            args=SimpleNamespace(user_authorized_training=True,user_authorized_gpu=False,device='cpu',arm=ARM,
                epochs=4,cpu_acceptance=True,acceptance_data=(data,meta,norm),prepared_dir=str(cache),prepared_audit=str(audit),
                cpu_report=str(audit),pause_after_epoch=stop,resume_from=resume,observer=observer)
            with (out/(name+'.log')).open('x') as log:
                with redirect_stdout(log):train(args,d)
            return d
        cont=execute('continuous',observer=observe_cont)
        paused=execute('paused',stop=2,observer=observe_split)
        cp=paused/'epoch_002/state.pt';parent_state=rs.safe_load(cp);parent=rs.verify_chain(cp,parent_state)
        previous=digest(cp)
        # Simulate failure during epoch3 checkpoint serialization, without
        # another optimizer update. Epoch3 is NOT published; epoch2 survives.
        fault_state=copy.deepcopy(baseline[3]);fault_state['history']=copy.deepcopy(parent_state['history'])+[copy.deepcopy(baseline[3]['history'][-1])]
        fault_state['history'][-1]['commit_dir']=str(paused/'epoch_003');fault_state['best']=rs.best_from_history(fault_state['history'])
        predictions=json.loads(gzip.decompress((cont/'epoch_003/validation.json.gz').read_bytes()))
        order=json.loads(gzip.decompress((cont/'epoch_003/order.json.gz').read_bytes()))
        def fail(epoch,f):f.write(b'partial');raise OSError('Injected partial checkpoint write')
        try:rs.commit_epoch(paused,fault_state,predictions,order,parent,fault=fail)
        except OSError as ex:require('Injected' in str(ex),'Unexpected I/O failure')
        else:raise AssertionError('Fault injection did not fire')
        require(not(paused/'epoch_003').exists() and digest(cp)==previous,'Incomplete epoch published or prior state changed')
        rs.verify_chain(cp,parent_state)
        resumed=execute('resumed',resume=str(cp),observer=observe_split)
        require(observed==[1,2,3,4],'Incomplete comparison')
        final=rs.safe_load(resumed/'epoch_004/state.pt');rs.verify_chain(resumed/'epoch_004/state.pt',final,allow_completed=True)
        require(final['global_step']==4 and final['scheduler']['last_epoch']==4 and final['scheduler']['total_steps']==4,'Schedule reset or incorrect steps')
        require(final['protocol']['initial_model_sha256']==dense_protocol['initial_model_sha256'],'Initialization differs from completed Dense')
        require(final['protocol']['optimizer_parameter_names']==dense_protocol['optimizer_parameter_names'] and final['protocol']['optimizer_initial_groups']==dense_protocol['optimizer_initial_groups'],'Optimizer grouping/options differ from Dense')
        for field,value in [('arm','A2-Dense-Radial-Control'),('cache_sha256','0'*64),('split_sha256','0'*64),('epochs',500),('input_mask','unmasked')]:
            bad=copy.deepcopy(parent_state['protocol']);bad[field]=value
            try:rs.check_protocol(parent_state,bad)
            except RuntimeError:pass
            else:raise AssertionError('Incompatible '+field+' accepted')
        for foreign in [dense_run/'epoch_500/state.pt',HOME/'full_Dense_seed123_timing_20261022_1810/epoch_002/state.pt']:
            try:rs.inside_run(foreign)
            except RuntimeError:pass
            else:raise AssertionError('Foreign Dense/dedup state accepted')
        try:rs.verify_chain(resumed/'epoch_004/state.pt',final)
        except RuntimeError:pass
        else:raise AssertionError('Complete run accepted for resume')
        require(len((resumed/'metrics.jsonl').read_text().splitlines())==4,'Repeated/missing epoch logs')
        for d in (cont,resumed):
            require(len(list(d.glob('epoch_*/state.pt')))==2 and len(list(d.glob('epoch_*/best_model.pt')))<=1,'Retention policy failed')
        for env in [{'CUDA_VISIBLE_DEVICES':'0','CUDA_DEVICE_ORDER':'PCI_BUS_ID'}, {'CUDA_VISIBLE_DEVICES':'1','CUDA_DEVICE_ORDER':'PCI_BUS_ID'}]:
            try:validate_gpu_selection(env)
            except RuntimeError:pass
            else:raise AssertionError('GPU0/logical-index selection accepted')
        validate_gpu_selection({'CUDA_VISIBLE_DEVICES':GPU1,'CUDA_DEVICE_ORDER':'PCI_BUS_ID'})
        try:require_space(2*1024**3)
        except RuntimeError:pass
        else:raise AssertionError('Insufficient space accepted')
        # Observations use no RNG; the split stream equals the continuous stream
        # for Python/NumPy/Torch/shuffle RNG and every full optimizer state.
        require(source==verify_sources() and all(digest(k)==v for k,v in protected.items()),'Frozen evidence changed')
        report=dict(status='PASS_RADIAL_TRAINING_CPU',cpu_only=True,source_record=source,software_versions=software_versions(),
            checks={k:True for k in ('cache_protocol','initialization_match','resume_equivalence','protocol_rejection','epoch_atomicity','retention','mask_gradient','entry_guards')},
            cpu_samples={k:len(v) for k,v in data.items()},sample_raw_positions=selected,epochs=4,
            continuous_optimizer_updates=4,interrupted_then_resumed_updates=4,global_step=4,
            scheduler_total_steps=4,compared_epochs=observed,tensor_elements_compared=compared_elements,tensors_compared=compared_tensors,
            max_abs_error=0,continuous=str(cont),paused=str(paused),resumed=str(resumed),
            source_and_existing_results_unchanged=True,protected_sha256=protected,cache_sha256=meta['graph_cache_sha256'],
            initial_model_sha256=final['protocol']['initial_model_sha256'],formal_parameters=3026881,
            silenced_data_gradient_weights=20480,mask_gradient_records=[baseline[i]['current_metrics']['mask_gradient_audit'] for i in range(1,5)],
            interrupted_write_incomplete_epoch_not_published=True,repeated_completed_resume_rejected=True,
            cuda_initialized=False,gpu_queries=0,real_graph_constructions=0,
            disk_free_bytes=shutil.disk_usage(HOME).free,
            formal_comparison='Original Dense training logic copied and source-diff recorded; only model/arm/mask/source identity, gradient observations and CPU-only64/64 test guard changed.',
            limitations=['CPU exactness does not prove GPU bitwise resumed equality','20480 allocated weights lose data gradients; effective capacity is not completely matched'])
        write_json(out/'cpu_report.json',report)
    except BaseException:write_json(out/'failure.json',dict(traceback=__import__('traceback').format_exc()));raise
    print('PASS '+str(out/'cpu_report.json'))

if __name__=='__main__':main()
