"""Small CPU-only acceptance; existing two training graphs, no optimizer step."""
import os,json,gzip,hashlib,argparse,ast
from pathlib import Path
from ppaic_s1_full.original_protocol.runtime import (
    verify_sources,digest,read_json,new_output,install_io_guard,bootstrap,cpu_seed,write_json,HOME,ROOT)


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise RuntimeError('Explicit CPU visibility required')
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);a=p.parse_args()
    here=Path(__file__).resolve().parent;manifest=read_json(here/'SOURCE_MANIFEST.json')
    parent=ROOT/'ppaic_s1_full/original_protocol/SOURCE_MANIFEST.json'
    assert digest(parent)==manifest['parent_manifest_sha256']
    assert {v.name for v in here.glob('*.py')}==set(manifest['sources'])
    for n,sha in manifest['sources'].items():
        assert digest(here/n)==sha
        ast.parse((here/n).read_text())
        compile((here/n).read_text(),str(here/n),'exec')
    frozen=verify_sources()
    cache=HOME/'prepared_original_dense_seed123_v1';run=HOME/'full_original_dense_seed123_v1'
    from ppaic_s1_full.original_protocol.data import inspect
    meta,split=inspect(cache,cache/'audit/full_cache_audit.json')
    protected={str(f):digest(f) for f in [run/'best.json',run/'config.json',run/'epoch_490/best_model.pt',cache/'prepared.json',cache/'split_manifest.json']}
    out=new_output(a.output_dir);install_io_guard(out)
    T=bootstrap(cpu_only=True)
    from torch_geometric.data import Data,Batch
    from ppaic_s1_full.original_protocol.model import Pilot as Dense
    from .model import Pilot as Ablation,parameter_report,ABLATION_ID,DENSE_ARM
    cfg=meta['config']['model']
    cpu_seed(123);dense=Dense(DENSE_ARM,cfg);dense_rng=T.get_rng_state().clone()
    cpu_seed(123);abl=Ablation(cfg);abl_rng=T.get_rng_state().clone()
    assert T.equal(dense_rng,abl_rng)
    assert dense.state_dict().keys()==abl.state_dict().keys()
    assert all(T.equal(v,abl.state_dict()[k]) for k,v in dense.state_dict().items())
    assert parameter_report(dense)==parameter_report(abl)
    def groups(m):
        return [[n for n,_ in m.named_parameters() if any(x in n for x in ('bias','bn','norm'))],
                [n for n,_ in m.named_parameters() if not any(x in n for x in ('bias','bn','norm'))]]
    assert groups(dense)==groups(abl)
    # Test the intervention locally, including preservation of BOTH endpoint
    # blocks and the final scalar; no learned model prediction is used here.
    first=dense.backbone.att_layers[0].geometry_residual[0]
    masked=abl.backbone.att_layers[0].geometry_residual[0]
    x=T.arange(770,dtype=T.float32).reshape(2,385)/1000
    perturbed=x.clone();perturbed[:,256:384]+=1
    expected=x.clone();expected[:,256:384]=0
    assert T.equal(masked(x),T.nn.functional.linear(expected,first.weight,first.bias))
    assert T.equal(masked(x),masked(perturbed))
    assert not T.equal(first(x),first(perturbed))
    for block in [0,128,384]:
        changed=x.clone();changed[:,block]+=1
        assert not T.equal(masked(x),masked(changed))
    graphs=[];targets=[];norm=split['normalization'];sample=[]
    with gzip.open(cache/'graphs.jsonl.gz','rt') as f:
        for _ in range(2):sample.append(json.loads(next(f)))
    for i,v in enumerate(sample):
        assert v['partition']=='train' and v['raw_pos']==split['train_raw_positions'][i]
        e=len(v['edge_attr']);origin=T.tensor(v['origin'],dtype=T.long)
        graphs.append(Data(x=T.tensor(v['x'],dtype=T.float32),edge_index=T.tensor(v['edge_index'],dtype=T.long),
            edge_attr=T.tensor(v['edge_attr'],dtype=T.float32),pilot_geo=T.zeros(e,1),
            pilot_gate=T.zeros(e),pilot_physical=origin==1))
        targets.append(v['label'])
    batch=Batch.from_data_list(graphs);assert batch.pilot_physical.any()
    dense.eval();abl.eval()
    with T.no_grad():
        initial_dense=dense(batch);initial_abl=abl(batch)
        assert T.equal(initial_dense,initial_abl)  # Zero-initialized residuals.
        for m in (dense,abl):
            for layer in m.backbone.att_layers:
                layer.geometry_residual[-1].weight.fill_(0.01)
        # Nonzero synthetic branch weights reveal masking; no checkpoint loaded.
        active_dense=dense(batch);active_abl=abl(batch)
        assert not T.equal(active_dense,active_abl)
        dense.geometry_enabled=False;abl.geometry_enabled=False
        assert T.equal(dense(batch),abl(batch))
        dense.geometry_enabled=True;abl.geometry_enabled=True
    abl.train();prediction=abl(batch).reshape(-1)
    loss=(prediction-T.tensor(targets,dtype=T.float32)).square().mean()
    assert T.isfinite(loss);loss.backward()
    radial_grad_max=0.;node_grad_sum=0.
    for layer in abl.backbone.att_layers:
        g=layer.geometry_residual[0].weight.grad
        assert g is not None and T.isfinite(g).all()
        assert T.count_nonzero(g[:,256:384])==0
        radial_grad_max=max(radial_grad_max,float(g[:,256:384].abs().max()))
        node_grad_sum+=float(g[:,:256].abs().sum())
    assert node_grad_sum>0
    assert all(p.grad is None or T.isfinite(p.grad).all() for p in abl.parameters())
    assert digest(parent)==manifest['parent_manifest_sha256'] and verify_sources()==frozen
    assert all(digest(k)==v for k,v in protected.items())
    write_json(out/'cpu_report.json',dict(status='PASS',ablation_id=ABLATION_ID,
        source_manifest=manifest,frozen_source_record=frozen,protected_sha256=protected,
        parameters=parameter_report(abl),checks=['syntax','source_and_cache_normal_verification',
        'identical_initial_tensors_and_parameter_names','identical_post_constructor_CPU_RNG',
        'identical_decay_group_parameter_names','only_direct_radial_columns_masked',
        'two_node_blocks_and_final_scalar_preserved','initial_prediction_exact_equality',
        'nonzero_residual_reveals_intervention','disabled_residual_exact_equality',
        'two_cached_train_graph_forward_backward_finite','radial_weight_gradients_exact_zero',
        'nonradial_residual_gradients_nonzero','frozen_sources_and_results_unchanged'],
        radial_weight_grad_max=radial_grad_max,node_weight_grad_abs_sum=node_grad_sum,
        active_prediction_max_abs_difference=float((active_dense-active_abl).abs().max()),
        cpu_loss=float(loss.detach()),cpu_only=True,optimizer_updates=0,graphs_loaded=2,
        real_neighbor_graph_builds=0,gpu_used=False,checkpoint_loaded=False,
        formal_training_entry='NOT_CONNECTED_NOT_AUTHORIZED',
        effective_radial_weight_columns_silenced=5*32*128,
        interpretation='Controls allocated parameter count, not identical functional capacity; node states retain backbone radial information.'))
    print('PASS '+str(out/'cpu_report.json'))

if __name__=='__main__':main()
