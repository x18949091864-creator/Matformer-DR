"""Run isolated, single-thread CPU original/archive comparisons from an explicit private job."""
import argparse
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch as T
from torch_geometric.data import Batch, Data

T.set_num_threads(1)
T.set_num_interop_threads(1)
# Some historical feature imports probe is_available. Prevent a driver probe in this audit.
T.cuda.is_available = lambda: False

def arrays_digest(t):
    t = t.detach().cpu().contiguous()
    return [list(t.shape), str(t.dtype), hashlib.sha256(t.numpy().tobytes()).hexdigest()]

def obj(paths):
    rows = {}
    with gzip.open(paths["jarvis_cache"], "rt") as f:
        rows["jarvis_fe"] = [json.loads(next(f)) for i in range(2)]
    for row in rows["jarvis_fe"]:
        assert row["partition"] == "train"
    split = json.loads(Path(paths["opt_split"]).read_text())
    assert [r["raw_pos"] for r in rows["jarvis_fe"]] == split["train_raw_positions"][:2]
    rows["jarvis_opt"] = rows["jarvis_fe"]
    with Path(paths["mp_train"]).open() as f:
        rows["mp_fe"] = [json.loads(next(f)) for i in range(2)]
    with gzip.open(paths["bulk_train"], "rt") as f:
        rows["mp_bulk"] = [json.loads(next(f)) for i in range(2)]
    for row in rows["mp_bulk"]:assert row["split"] == "train"
    return rows

def graph(row, dataset):
    if dataset == "mp_fe":
        from jarvis.core.atoms import Atoms
        from ppaic_s1_pilot.provenance import trace_graph
        from matformer.graphs import PygStructureDataset
        g, trace = trace_graph(Atoms.from_dict(row["atoms"]))
        assert trace["row_exact_replay"]
        x = PygStructureDataset._get_attribute_lookup("cgcnn")[g.x.to(T.int64).reshape(-1).numpy()]
        edge_index, edge_attr, origins = g.edge_index, g.edge_attr, g.pilot_origin
    else:
        x, edge_index, edge_attr, origins = (row[k] for k in ("x", "edge_index", "edge_attr", "origin"))
    d = Data(x=T.as_tensor(x, dtype=T.float32), edge_index=T.as_tensor(edge_index, dtype=T.int64),
             edge_attr=T.as_tensor(edge_attr, dtype=T.float32))
    d.pilot_origin=T.as_tensor(origins,dtype=T.int64)
    d.pilot_physical=d.pilot_origin==1
    d.pilot_geo=T.zeros(d.num_edges,1)
    d.pilot_gate=T.zeros(d.num_edges)
    d.shuffle_id=T.tensor([int(row.get("raw_pos", row.get("split_index",0)))])
    if "images" in row:d.pilot_image=T.as_tensor(row["images"],dtype=T.int64)
    return d

def synthetic():
    g=Data(x=T.linspace(.01,1.,184).reshape(2,92),edge_index=T.tensor([[0,1,0,0],[1,0,0,0]]),
        edge_attr=T.tensor([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0]]))
    g.pilot_origin=T.tensor([1,1,2,3]);g.pilot_image=T.tensor([[0,0,0],[0,0,0],[0,1,0],[0,-1,0]])
    g.pilot_physical=g.pilot_origin==1;g.pilot_geo=T.zeros(4,1);g.pilot_gate=T.zeros(4);g.shuffle_id=T.tensor([0])
    return Batch.from_data_list([g,g])

def state_digest(model):
    names={n:arrays_digest(p) for n,p in model.state_dict().items()}
    return hashlib.sha256(json.dumps(names).encode()).hexdigest()

def forward_trace(model, recipe, batch, api, grads=False):
    handles=[]
    signals={}
    for name, child in model.named_modules():
        if type(child).__name__ not in ("MatformerConv","GeometryConv"):
            continue
        def capture(tag):
            def save(obj, inputs, out):
                signals[tag]=arrays_digest(out)
            return save
        handles.extend([child.register_message_forward_hook(capture(name+".message")),
                        child.register_aggregate_forward_hook(capture(name+".aggregate")),
                        child.lin_msg_update.register_forward_hook(capture(name+".pre_attention"))])
        if hasattr(child,"geometry_residual"):
            handles.append(child.geometry_residual.register_forward_hook(capture(name+".residual")))
        if hasattr(child,"layer_norm") and isinstance(child.layer_norm,T.nn.LayerNorm):
            handles.append(child.layer_norm.register_forward_hook(capture(name+".layer_norm")))
    model.eval()
    try:
        with T.set_grad_enabled(grads):
            out=api.forward(model,recipe,batch)
            assert bool(T.isfinite(out).all())
            answer=dict(output=arrays_digest(out),geometry={n:arrays_digest(getattr(batch,n))
                     for n in ("x","edge_index","edge_attr","pilot_physical","pilot_origin")}, intermediate=signals)
            if grads:
                out.square().mean().backward()
                gd={n:arrays_digest(p.grad) for n,p in model.named_parameters() if p.grad is not None}
                assert all(T.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                answer["gradients"]=hashlib.sha256(json.dumps(gd).encode()).hexdigest()
        return answer
    finally:
        for handle in handles:handle.remove()
        model.zero_grad(set_to_none=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--job",type=Path,required=True);p.add_argument("--mode",choices=("portable","canonical"),required=True)
    p.add_argument("--result",type=Path,required=True)
    args=p.parse_args();s=json.loads(args.job.read_text())
    if args.mode=="portable":
        import matformer_public.models as api
        from matformer_public.checkpoint import state_dict
    else:
        import importlib.util
        spec=importlib.util.spec_from_file_location("adapter_dispatch",s["models_adapter"])
        api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
        spec=importlib.util.spec_from_file_location("reader",s["checkpoint_adapter"])
        reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader);state_dict=reader.state_dict
    rows=obj(s["fixture_paths"])
    batches={k:Batch.from_data_list([graph(row,k) for row in rr]) for k,rr in rows.items()}
    result=[]
    current_dataset=None
    canonical_make=api.make
    if args.mode=="canonical":
        def make(recipe, config, seed):
            if recipe=="bulk_DRAll":
                from mp_bulk_core_ablations_official_strict_v1.data import model
                return model("DRAll")
            if recipe=="bulk_ActiveMLP":
                from mp_bulk_activemlp_official_strict_v1.data import model
                return model("ActiveMLP")
            if recipe.startswith("bulk_"):
                from bulk_modulus_mp_official_strict_v1.runtime_v1.data import model
                return model(recipe.split("_",1)[1])
            return canonical_make(recipe,config,seed)
        api.make=make
    for row in s["bindings"]:
        T.random.default_generator.manual_seed(row["seed"])
        mark=dict(id=row["id"],dataset=row["dataset"],arm=row["arm"],selection=row["selection"])
        try:
            net=api.make(row["recipe"],row["model_config"],row["seed"])
            mark["source"]=str(Path(inspect.getfile(type(net))).resolve())
            if args.mode=="portable":
                # Local nested bulk wrappers can have a non-module qualname.
                assert Path(s["portable_src"]).resolve() in Path(mark["source"]).parents,mark["source"]
            mark["initial_state"]=state_digest(net)
            mark["initial_CPU_rng"]=arrays_digest(T.get_rng_state())
            mark["parameters"]=sum(x.numel() for x in net.parameters())
            assert mark["parameters"]==row["parameters"]
            if row.get("checkpoint"):
                weight=state_dict(row["checkpoint"],row["checkpoint_SHA256"],allow_legacy=True)
                bad=net.load_state_dict(weight,strict=True)
                assert not bad.missing_keys and not bad.unexpected_keys
                assert all(T.equal(t,weight[n]) for n,t in net.state_dict().items())
                del weight
                mark["strict_load"]=True
            else:
                mark["strict_load"]="INDEPENDENT_FIXTURE_NO_LIVE_CHECKPOINT"
            mark["state_parameters"]=state_digest(net)
            mark["synth"]=forward_trace(net,row["recipe"],synthetic(),api) 
            mark["train"]=forward_trace(net,row["recipe"],batches[row["dataset"]],api,grads=bool(row.get("gradient")))
            mark["status"]="PASS"
        except Exception as exc:
            mark["status"]="FAIL"
            mark["reason"]=f"{type(exc).__name__}: {exc}"
        result.append(mark)
        print(mark["id"],mark["status"],mark.get("reason",""),flush=True)
    for recipe, baseline, seed in [("jarvis_dr_original","standard",123),("multiseed_dr","standard",42),("mp_dr2025","mp_standard",2025),("bulk_DRAll","bulk_Standard",42)]:
        pair=[]
        for kind in (recipe,baseline):
            T.random.default_generator.manual_seed(seed)
            net=api.make(kind,s["config"],seed);net.eval()
            with T.no_grad():pair.append(api.forward(net,kind,synthetic()))
        result.append(dict(id="zero_"+recipe,status="PASS" if T.equal(*pair) else "FAIL",
                           maximum_absolute_difference=float((pair[0]-pair[1]).abs().max())))
    assert not T.cuda.is_initialized()
    trail={}
    import sys
    for name,module in tuple(sys.modules.items()):
        if name.split(".")[0] in ("matformer","matformer_public","ppaic_s1_full","ppaic_s1_pilot","ppaic_s1_followup","experiments","mp_bulk_portable"):
            where=getattr(module,"__file__",None)
            if where:
                trail[name]=str(Path(where).resolve())
                if args.mode=="portable":
                    candidate=Path(where).resolve()
                    src=Path(s["portable_src"]).resolve()
                    scratch=Path(os.environ["TMPDIR"]).resolve()
                    if src not in candidate.parents:
                        generated=(scratch in candidate.parents and candidate.name.startswith(name+"_") and
                                   name.endswith("_propagate") and candidate.suffix==".py")
                        assert generated,(name,where)
    with args.result.open("x") as f:json.dump({"results":result,"modules":trail,"CUDA":False,"threads":T.get_num_threads()},f,indent=2)

if __name__=="__main__": main()
