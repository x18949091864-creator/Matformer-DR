"""CPU smoke from a clean archive extraction. All graphs are synthetic."""
import io, os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from torch_geometric.data import Batch,Data
from mp_bulk_portable import data,state
from mp_bulk_portable.common import SEEDS, read, HERE, require
from mp_bulk_portable.statistics import analyze
torch.set_num_threads(1)

def fixture():
    g=Data(x=torch.linspace(.01,1.0,184).reshape(2,92),edge_index=torch.tensor([[0,1,0,1],[1,0,0,1]]),
           edge_attr=torch.tensor([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0]]))
    g.pilot_origin=torch.tensor([1,1,2,3]);g.pilot_image=torch.tensor([[0,0,0],[0,0,0],[0,1,0],[0,-1,0]])
    g.pilot_physical=g.pilot_origin==1;g.pilot_geo=torch.zeros(4,1);g.pilot_gate=torch.zeros(4)
    return Batch.from_data_list([g,g])

def main():
    from mp_bulk_portable.dr_all import all_edge_gate
    x=fixture()
    require(all_edge_gate(x).all(),'Periodically translated auxiliaries excluded')
    obs={}
    for arm,count in [('Standard',2880641),('DR',3026881),('ActiveMLP',3026942),('DRAll',3026881)]:
        torch.random.default_generator.manual_seed(123)
        net=data.model(arm)
        require(sum(p.numel() for p in net.parameters())==count,'Parameter count')
        net.eval()
        with torch.no_grad():
            z=net((x,None,None))
        obs[arm]=z.clone()
        net.train()
        z=net((x,None,None))
        z.square().mean().backward()
        require(all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None),'Nonfinite gradient')
        serialized=io.BytesIO();torch.save(state.pack(dict(model=net.state_dict())),serialized);serialized.seek(0)
        restored=data.model(arm);restored.load_state_dict(torch.load(serialized,map_location='cpu',weights_only=True)['model'],strict=True)
    require(torch.equal(obs['Standard'],obs['DR']) and torch.equal(obs['DR'],obs['DRAll']),'Zero initialization changed')
    base=data.model('DR');gate_only=data.model('DRAll');gate_only.load_state_dict(base.state_dict(),strict=True)
    require(all(torch.equal(base.state_dict()[k],v) for k,v in gate_only.state_dict().items()),'DR state_dict incompatibility')
    inputs=[]
    for arm,error in [('Standard',.25),('DR',.125)]:
        for seed in SEEDS:
            inputs.append([dict(arm=arm,seed=seed,test_index=i,material_id=str(i),structure_SHA256=str(i//2),
                normalized_target=0.,raw_label_log10_GPa=1.,absolute_error=error,squared_error=error**2) for i in range(393)])
    stat=analyze(inputs,None)
    require(stat['mean_improvement']==.125 and stat['overall_material_cluster_CI95']==[.125,.125] and stat['structure_clusters']==197,'Frozen bootstrap fixture')
    require(not torch.cuda.is_initialized(),'CPU check initialized CUDA')
    print('PORTABLE_CPU_SMOKE_PASS: four models, synthetic gradients, gate, strict states, paired bootstrap')
if __name__=='__main__':main()
