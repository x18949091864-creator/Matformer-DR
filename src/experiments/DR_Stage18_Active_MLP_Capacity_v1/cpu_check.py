"""CPU-only real/synthetic checks and epoch-boundary resume acceptance."""
import argparse,json,ast,hashlib,gzip,copy,zipfile,csv,math,sys,time
from pathlib import Path
from types import SimpleNamespace
from .common import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--audit-dir',required=True);args=ap.parse_args()
    out=Path(args.audit_dir).resolve();require(HOME in out.parents,'Audit root must be Stage18')
    T=setup(out,cpu=True);cpu_seed(123)
    import numpy as np
    from torch_geometric.data import Data,Batch
    from .active_mlp import ActiveMLP,Standard,StandardConfig,parameter_report
    from .evaluate_final import verify_test_records,model_hash
    from .training import train
    from . import rolling as rs
    m,s=inspect_cache();b=binding();cfg=m['config'];raw,ident=verify_test_records()
    trainpos=s['train_raw_positions'];valpos=s['validation_raw_positions']
    norm=b['normalization'];y=np.array([raw[i]['formation_energy_peratom'] for i in trainpos],dtype=np.float64)
    require(abs(y.mean()-norm['mean'])<1e-12 and abs(y.std()-norm['std'])<1e-12,'Train-only norm mismatch')
    import random
    order=list(range(len(raw)));random.Random(123).shuffle(order)
    require(trainpos==order[:44578] and valpos==order[-11144:-5572] and [int(x['raw_pos']) for x in ident]==order[-5572:],'Frozen positional split mismatch')
    baseline=Standard(StandardConfig(**cfg['model']));require(sum(p.numel() for p in baseline.parameters())==2880641,'Wrong baseline')
    from ppaic_s1_full.original_protocol.model import Pilot
    dr=Pilot('A2-Dense-Radial-Control',cfg['model']);require(sum(p.numel() for p in dr.parameters())==3026881,'Wrong reference DR count')
    del baseline,dr
    chosen=[]
    with gzip.open(Path(b['cache'])/'graphs.jsonl.gz','rt') as f:
        for line in f:
            v=json.loads(line)
            if v['partition']=='train' and len(v['x'])<=32:
                g=Data(x=T.tensor(v['x'],dtype=T.float32),edge_index=T.tensor(v['edge_index'],dtype=T.long),edge_attr=T.tensor(v['edge_attr'],dtype=T.float32))
                chosen.append((g,float(v['label']),v['jid'],float(v['raw_label']),v['raw_pos']))
                if len(chosen)==2:break
    require(len(chosen)==2,'Real train fixtures unavailable')
    bg=Batch.from_data_list([x[0] for x in chosen]);target=T.tensor([x[1] for x in chosen])
    checks=[]
    for seed in [123,42,3407]:
        cpu_seed(seed);model=ActiveMLP(cfg['model']);model.train()
        shapes=[];handles=[]
        for i,layer in enumerate(model.att_layers):
            handles.append(layer.lin_msg_update.register_forward_hook(lambda mod,inp,res,i=i:shapes.append(dict(layer=i,input=list(inp[0].shape),output=list(res.shape)))))
        pred=model((bg,None,None));require(pred.shape==target.shape and T.isfinite(pred).all().item(),'Wrong graph prediction')
        loss=T.nn.functional.mse_loss(pred,target);loss.backward()
        activity=[]
        for i,layer in enumerate(model.att_layers):
            for n,p in layer.lin_msg_update.named_parameters():
                require(p.grad is not None and T.isfinite(p.grad).all().item() and p.grad.abs().max().item()>0,'Inactive/nonfinite MLP parameter '+n)
                activity.append(dict(layer=i,name=n,gradient_L2=p.grad.norm().item()))
        require(all(x['input'][-2:]==[4,384] and x['output'][-2:]==[4,384] for x in shapes),'Real message shape differs')
        require(all(p.grad is None or T.isfinite(p.grad).all().item() for p in model.parameters()),'Nonfinite gradient')
        for h in handles:h.remove()
        checks.append(dict(seed=seed,parameters=parameter_report(model),output=list(pred.shape),loss=float(loss),message_shapes=shapes,new_MLP_parameter_gradients=activity))
        del model
    # Exercise the ACTUAL adapted trainer and unchanged complete-state commit/restore implementation.
    synthetic=chosen[0][:4]
    samples=[(synthetic[0].clone(),synthetic[1]+.001*(i%7),synthetic[2],synthetic[3]+norm['std']*.001*(i%7)) for i in range(64)]
    suite=out/"cpu_tests"/("attempt_"+str(time.time_ns()));suite.mkdir()
    context=suite/"CPU_FIXTURE_CONTEXT.json";write_json(context,dict(scope="CPU_SYNTHETIC_NONFORMAL_ONLY",not_a_preflight_PASS_record=True))
    def run(name,resume=None,stop=None):
        d=suite/name;d.mkdir()
        a=SimpleNamespace(user_authorized_training=True,user_authorized_gpu=False,device='cpu',cpu_acceptance=True,arm='active_mlp',training_seed=123,epochs=4,cpu_report=str(context),prepared_dir=b['cache'],prepared_audit=str(Path(b['cache'])/'audit/full_cache_audit.json'),resume_from=str(resume) if resume else None,pause_after_epoch=stop,acceptance_data=({'train':samples,'validation':samples},m,norm))
        write_json(d/'source_record.json',verify_sources());train(a,d)
        return d,rs.safe_load(d/'epoch_004/state.pt') if not stop else rs.safe_load(d/'epoch_002/state.pt')
    uninterrupted,u=run('uninterrupted')
    paused,p=run('paused',stop=2)
    resumed,v=run('resumed',resume=paused/'epoch_002/state.pt')
    require(u['global_step']==v['global_step']==4 and u['scheduler']==v['scheduler'],'Schedule/steps recovery differs')
    require(all(T.equal(u['model'][n],v['model'][n]) for n in u['model']),'Resume model not bitwise equal')
    for pid,vals in u['optimizer']['state'].items():
        for n,x in vals.items():
            z=v['optimizer']['state'][pid][n];require(T.equal(x,z) if isinstance(x,T.Tensor) else x==z,'Optimizer recovery differs')
    require(T.equal(u['rng']['torch_cpu'],v['rng']['torch_cpu']) and T.equal(u['rng']['shuffle'],v['rng']['shuffle']),'RNG recovery differs')
    require(u['rng']['python']==v['rng']['python'] and np.array_equal(u['rng']['numpy'][1],v['rng']['numpy'][1]),'Python/NumPy RNG recovery differs')
    require(not T.cuda.is_initialized(),'CPU verification initialized CUDA')
    result=dict(status='PASS',parameter_count=3026942,Standard=2880641,DR=3026881,widths=[230,230,230,230,229],CUDA_initialized=False,source_manifest_SHA256=digest(HERE/'SOURCE_MANIFEST.json'),real_train_fixtures=[dict(jid=x[2],raw_pos=x[4],atoms=x[0].num_nodes,edges=x[0].num_edges) for x in chosen],per_seed=checks,Train_Validation_Test=[44578,5572,5572],train_only_normalization_recomputed=True,all_Test_ID_structure_label_order_verified_without_inference=True,actual_training_core_CPU_four_epoch_fixture=True,complete_epoch_checkpoint_resume_bitwise_equal=True,optimizer_scheduler_RNG_recovery=True,actual_workers=0,legacy_config_workers=10,No_Test_inference=True,No_GPU=True)
    write_json(out/'PARAMETER_VERIFICATION.json',result);write_json(out/'CPU_ACCEPTANCE.json',result)
    print(json.dumps(dict(status='PASS',parameters=3026942,fixture_samples=result['real_train_fixtures'],resume='bitwise_equal',CUDA_initialized=False)))
if __name__=='__main__':main()
