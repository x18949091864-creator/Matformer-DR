"""Read-only stage-1 residual extraction from the accepted MP FE source manifest."""
import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import math
import os
from pathlib import Path
import shutil
import sys
import time

from radial_stats import BIN_COUNT, TableWriter, add_features, finish_analysis

HERE = Path(__file__).resolve().parent
FROZEN = Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1/00_frozen_evidence'))
CODE = Path(__import__('matformer_public.paths', fromlist=['location']).location('src', 'experiments/MP_FE_FiveTask_Batch32_v1'))
ROOT = CODE.parent.parent
SEEDS = (123, 42, 2025)
GPU = __import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
COUNT = 4239
PRED_ATOL, PRED_RTOL = 1e-7, 1e-7
GPU_PRED_ATOL, GPU_PRED_RTOL = 2e-5, 2e-5
BATCH_ATOL, BATCH_RTOL = 4e-5, 5e-5
GEOM_ATOL, GEOM_RTOL = 2e-6, 3e-7
RATIO_SCALE_FRACTION = 1e-3
PREFLIGHT_PASS = "MECHANISM_STAGE1_CPU_PREFLIGHT_PASS"
sys.path.insert(0, str(FROZEN.parent))
import freeze_stage0 as frozen


def require(claim, message):
    if not claim:
        raise RuntimeError(message)


def write_json(path,value):
    frozen.write_json(path,value)


def check_inputs():
    # Includes original scientific code, stage-0 files, and historical model/receipt seals.
    frozen.verify(FROZEN)
    acc = frozen.json_object(FROZEN / "FREEZE_ACCEPTANCE.json")
    src = frozen.json_object(FROZEN / "SOURCE_MANIFEST.json")
    require(acc["status"] == "MECHANISM_STAGE0_FREEZE_PASS" and acc["structure_binding"] == "PASS",
            "Stage-0 structure binding is not approved")
    require(tuple(acc["eligible_paired_seeds"]) == SEEDS and acc["unique_materials"] == COUNT
            and acc["paired_rows"] == COUNT * len(SEEDS) and acc["repeat_structure_groups"] == 3
            and acc["extra_dr_seed"] == 3407 and acc["failed"] == ["FE_Matformer_seed3407"]
            and acc["legacy_format_verified"] == 1, "Stage-0 range or dispositions differ")
    require(frozen.sha(FROZEN / "SOURCE_MANIFEST.json") ==
            "a8c453b7c1a4fd3112c63f5d64c924eabb577a536a221e8eed46a0f1095e3c28", "Stage-0 source seal changed")
    csv_ck = {r["tag"]:r for r in frozen.csv_rows(FROZEN/"CHECKPOINT_SHA256.csv")}
    ck = {r["tag"]:r for r in src["checkpoint_models"]}
    require(set(ck)==set(csv_ck), "Checkpoint inventory mismatch")
    for tag,row in ck.items():
        if row["status"] == "VALID":
            require(row["selection"] == "FINAL_EPOCH500" and row["epoch"] == 500 and row["global_step"] == 937500
                    and Path(row["checkpoint_path"]).name == "last.pt", f"Wrong final checkpoint {tag}")
            require(all(str(row[k]) == csv_ck[tag][k] for k in ("checkpoint_path","checkpoint_sha256","config_sha256","epoch","global_step","selection")),
                    f"Checkpoint tables disagree {tag}")
    require(ck["FE_Matformer_seed3407"]["status"]=="FAILED" and ck["FE_Matformer_seed3407"]["collapse_epoch"]==177,
            "Missing failed-run evidence")
    legacy = [t for t in src["test_artifacts"] if t["tag"]=="FE_DR_seed123"]
    require(len(legacy)==1 and legacy[0]["provenance"]=="LEGACY_VERIFIED_VIA_COMPLETION_METRICS_AND_TRAINING_AUDIT",
            "DR123 legacy provenance differs")
    require((FROZEN/"README.md").read_text() and (FROZEN/"PROVENANCE_GAPS.md").read_text(), "Stage-0 documentation missing")
    structures = frozen.csv_rows(FROZEN/"MP_FE_TEST_STRUCTURES.csv")
    paired={}
    for row in frozen.csv_rows(FROZEN/"MP_FE_PAIRED_PREDICTIONS.csv"):
        paired[int(row["seed"]),row["material_id"]] = row
    data=src["data"]
    output_atoms = frozen.PARENT/"data/FE_test.jsonl"
    source_key = str(output_atoms)
    require(frozen.sha(output_atoms)==src["sources"][source_key]["sha256"], "Unsealed Test structures")
    import json
    with output_atoms.open() as stream:
        records=[json.loads(line) for line in stream]
    require(len(records)==len(structures)==COUNT and len(paired)==COUNT*3, "Stage-0 count mismatch")
    ordered=[]
    for index,(r,m) in enumerate(zip(records,structures,strict=True)):
        ident=r["id"],r["raw_pos"],r["target"]
        require(ident==(m["material_id"],int(m["archive_raw_pos"]),float(m["y_true"]))
                and int(m["test_index"])==index and frozen.digest(r["atoms"])==m["structure_sha256"],
                "Material/structure binding failed")
        ordered.append(ident)
    require(frozen.digest(ordered)==data["ordered_test_identity_sha256"], "Test order seal mismatch")
    return src,ck,records,structures,paired


def guarded_write_scope(path):
    """Keep temporary and output writes under this execution scope."""
    path = path.resolve()
    for key in ("TMPDIR","TMP","TEMP","MPLCONFIGDIR","XDG_CACHE_HOME","TORCH_HOME","CUDA_CACHE_PATH"):
        d=path/"runtime"/key.lower()
        d.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(d)
    sys.dont_write_bytecode=True
    import tempfile
    tempfile.tempdir=os.environ["TMPDIR"]
    def inside(arg):
        if isinstance(arg,int) or arg is None:
            return True
        p=Path(os.fsdecode(arg)).resolve()
        return p==path or path in p.parents or str(p)=="/dev/null"
    def hook(event,args):
        if event=="open":
            arg,mode,flag=args
            writing=bool(flag&(os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing:
                require(inside(arg),f"Forbidden write outside extraction output: {arg}")
        if event in ("os.mkdir","os.remove","os.rmdir","os.truncate","os.chmod","os.rename","os.link","os.symlink"):
            parts=args[:2] if event in ("os.rename","os.link","os.symlink") else args[:1]
            require(all(map(inside,parts)),f"Forbidden mutation: {event} {parts}")
    sys.addaudithook(hook)


def runtime(cpu):
    sys.path[:0]=[str(CODE),str(ROOT),str(CODE/"seed2025_supplement_v1")]
    from ppaic_s1_pilot.runtime import bootstrap
    T=bootstrap(cpu_only=cpu)
    from runtime_env import install_codegen
    install_codegen(frozen.PARENT,allow=False)
    from importlib.util import spec_from_file_location,module_from_spec
    file=CODE/"official_snapshot/matformer/graphs.py"
    spec=spec_from_file_location("matformer.graphs",file)
    module=module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    T.set_num_threads(1)
    require(T.get_default_dtype()==T.float32,"Frozen dtype mismatch")
    return T


def load_model(T,src,ck,seed,device):
    model_info=ck[f"FE_DR_seed{seed}"]
    checkpoint=Path(model_info["checkpoint_path"])
    require(frozen.sha(checkpoint)==model_info["checkpoint_sha256"],"Epoch500 checkpoint seal differs")
    state=T.load(checkpoint,map_location="cpu",weights_only=True)
    require((state["job"],state["epoch"],state["global_step"],state["config_sha256"])==
            (dict(task="FE",model="DR",seed=seed),500,937500,model_info["config_sha256"])
            and state["split_identity"]==src["data"]["split_sha256"]
            and state["normalization"]==src["data"]["train_only_normalization"]
            and frozen.digest(state["config"])==state["config_sha256"],"Loaded checkpoint identity differs")
    import inspect
    from ppaic_s1_full.multiseed.model import Pilot as Historical
    from seed2025_dr_model import Pilot as Supplemental
    from ppaic_s1_pilot.model import GeometryConv
    pilot=Supplemental if seed==2025 else Historical
    model=pilot("dr",state["config"]["model_config"],seed)
    require(model.arm=="A2-Dense-Radial-Control" and model.experiment_arm=="dr"
            and model.training_seed==seed and sum(p.numel() for p in model.parameters())==3026881,
            "Incorrect DR model")
    require(len(model.backbone.att_layers)==5 and all(type(l) is GeometryConv and
            l.out_channels==128 and l.heads==4 and l.aggr=="add" for l in model.backbone.att_layers),
            "Unexpected layer count/head or aggregation")
    runtime_classes={type(model),type(model.backbone),GeometryConv}
    hashes={str(Path(inspect.getfile(c)).resolve()):frozen.sha(inspect.getfile(c)) for c in runtime_classes}
    require(hashes==model_info["instanced_model_source_hashes"] and
            all(state["source_hashes"][q]==h for q,h in hashes.items()), "Runtime model source differs")
    model.load_state_dict(state["model_state_dict"],strict=True)
    del state
    model.to(device).eval()
    require(not any(m.training for m in model.modules()),"DR model is not entirely in eval mode")
    return model


def weight_hash(T,model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode()+b"\0")
        h.update(value.detach().cpu().contiguous().reshape(-1).view(T.uint8).numpy().tobytes())
    return h.hexdigest()


@dataclass
class Graph:
    data: object
    edges: dict
    atoms: int
    edges_total: int
    physical: int
    trace: dict


class Builder:
    def __init__(self,T):
        from matformer.graphs import PygStructureDataset
        self.T=T
        self.lookup=PygStructureDataset._get_attribute_lookup("cgcnn")

    def build(self,row):
        T=self.T
        import numpy as np
        from jarvis.core.atoms import Atoms
        from torch_geometric.data import Data
        from ppaic_s1_pilot.provenance import trace_graph
        structure=row["atoms"]
        raw,trace=trace_graph(Atoms.from_dict(structure))
        pos=np.asarray(structure["coords"],dtype=np.float64)
        archived=np.asarray(structure["lattice_mat"],dtype=np.float64)
        # JARVIS Lattice.__init__(round_off=5) rounds arrays before neighbor vectors.
        lattice=np.around(archived,decimals=5)
        if structure.get("cartesian",False):
            raw_pos=pos@np.linalg.inv(archived)
            pos=pos@np.linalg.inv(lattice)
        else:
            raw_pos=pos
        u,v=raw.edge_index.numpy()
        image=raw.pilot_image.numpy()
        types=raw.pilot_origin.numpy()
        n,e=len(pos),len(u)
        require(n>0 and e>0 and len(v)==len(image)==len(types)==e and
                min(u.min(),v.min())>=0 and max(u.max(),v.max())<n, "Invalid atom or image index")
        displacement=(pos[v]+image-pos[u])@lattice
        saved=raw.edge_attr.numpy()
        require(np.isfinite(displacement).all() and np.allclose(displacement,saved,rtol=GEOM_RTOL,atol=GEOM_ATOL),
                "Original lattice/coords/image do not reproduce actual vectors: " + row["id"])
        # Builder appends each reciprocal row immediately after the canonical row.
        require(e%2==0 and np.array_equal(u[::2],v[1::2]) and np.array_equal(v[::2],u[1::2])
                and np.array_equal(image[::2],-image[1::2]) and np.array_equal(types[::2],types[1::2])
                and np.array_equal(saved[::2],-saved[1::2]),"Reciprocal row pairing differs")
        require(set(types.tolist())<={1,2,3},"Unknown edge origin")
        radius=np.linalg.norm(displacement,axis=1)
        archive_radius=np.linalg.norm((raw_pos[v]+image-raw_pos[u])@archived,axis=1)
        model_radius=T.norm(raw.edge_attr,dim=1).numpy()
        require(np.allclose(radius,model_radius,rtol=GEOM_RTOL,atol=GEOM_ATOL),"Model radius differs: "+row["id"])
        gate=types==1
        periodic=np.any(image!=0,axis=1)
        zero_self=(u==v)&(~periodic)
        physical=gate & (~zero_self) & (radius>0)
        require(physical.any(),"Crystal has no eligible physical edges: "+row["id"])
        features=T.as_tensor(self.lookup[raw.x.to(T.int64).reshape(-1).numpy()],dtype=T.float32)
        data=Data(x=features,edge_index=raw.edge_index,edge_attr=raw.edge_attr,pilot_physical=(raw.pilot_origin==1))
        data.pilot_geo=T.zeros(e,1)
        data.pilot_gate=T.zeros(e)
        require(features.shape==(n,92) and bool(T.isfinite(features).all()),"Bad CGCNN features")
        keys=list(zip(u.tolist(),v.tolist(),*image.T.tolist()))
        repeats=Counter(keys)
        mult=Counter(zip(u.tolist(),v.tolist()))
        edges=dict(edge_row=np.arange(e,dtype=np.uint32),src_atom=u,dst_atom=v,shift_a=image[:,0],
                   shift_b=image[:,1],shift_c=image[:,2],origin=types,gate=gate,
                   physical_analysis=physical,periodic=periodic,same_atom=(u==v),
                   zero_shift_self=zero_self,tuple_multiplicity=np.array([repeats[k] for k in keys]),
                   directed_atom_pair_multiplicity=np.array([mult[k[:2]] for k in keys]),r_angstrom=radius,
                   r_model_fp32=model_radius,r_archive_angstrom=archive_radius,neighbor_recursions=np.full(e,len(trace["neighbor_radii"])-1))
        trace.update(max_vector_abs_diff=float(np.max(np.abs(displacement-saved))),
                     max_distance_abs_diff=float(np.max(np.abs(radius-model_radius))),
                     max_archive_lattice_rounding_distance_diff=float(np.max(np.abs(radius-archive_radius))))
        return Graph(data,edges,n,e,int(physical.sum()),trace)


def batched(graphs,device):
    import torch
    from torch_geometric.data import Batch
    batch=Batch.from_data_list([g.data for g in graphs])
    cursor=0
    for i,g in enumerate(graphs):
        a,b=int(batch.ptr[i]),int(batch.ptr[i+1])
        index=batch.edge_index[:,cursor:cursor+g.edges_total]
        require(b-a==g.atoms and torch.equal(index-a,g.data.edge_index)
                and torch.equal(batch.edge_attr[cursor:cursor+g.edges_total],g.data.edge_attr)
                and torch.equal(batch.pilot_physical[cursor:cursor+g.edges_total],g.data.pilot_physical),
                "PyG batch changed directed edge rows or atom mapping")
        cursor+=g.edges_total
    require(cursor==batch.num_edges and torch.equal(batch.batch[batch.edge_index[0]],batch.batch[batch.edge_index[1]]),
            "Cross-crystal edge found")
    return batch.to(device)


def instrument(T,model,batch,strict=False):
    """Observe the dispatched source operand of GeometryConv.message's index_add."""
    from torch.utils._python_dispatch import TorchDispatchMode
    active=None
    records=[]
    pending=None
    aux={}
    def start(layer,args):
        nonlocal active,pending
        require(active is None and pending is None,"Nested or stale message capture")
        active=layer
        aux.clear()
        aux["dst"]=args[0]["index"]
    def base_hook(module,args,out):
        aux["base"]=out
    def residual_hook(module,args,out):
        aux["input"],aux["ungated"]=args[0],out
    def stop(layer,args,out):
        nonlocal active,pending
        require(active is layer,"Wrong message hook owner")
        require(active.inputs is not None and active.context is not None,"Missing actual DR context")
        x,endpoints,z=active.inputs
        geo,gate=active.context
        require(T.equal(endpoints,batch.edge_index) and T.equal(aux["dst"],batch.edge_index[1])
                and T.equal(gate,batch.pilot_physical.to(gate.dtype)) and not bool(T.count_nonzero(geo)),
                "Layer edge order or DR gate differs")
        require(pending is not None and pending[3] is out,
                "No actual index_add was captured as the message returned to aggregation")
        base,ids,delta,added=pending
        active,pending=None,None  # Exclude the independent replay below from dispatch capture.
        require(tuple(base.shape)==(batch.num_edges,4,128)
                and tuple(delta.shape)==(len(ids),4,128) and T.equal(ids,gate.nonzero().flatten()),
                "Invalid message or correction shape/selection")
        if strict:
            require(base is aux["base"],"Base operand does not come from original msg_layer")
            require(T.equal(aux["input"],T.cat((x[endpoints[1,ids]],x[endpoints[0,ids]],z[ids],geo[ids]),dim=-1)),
                    "Actual branch input differs from frozen concat")
            require(T.equal(delta,aux["ungated"].reshape(-1,4,128)*gate[ids,None,None]),"Captured source differs from actual gated residual")
            require(T.equal(added,base.index_add(0,ids,delta)) and T.equal(added[gate==0],base[gate==0]),
                    "Returned message cannot be reconstructed from the captured operands")
        require(bool(T.isfinite(base).all()) and bool(T.isfinite(delta).all()) and bool(T.isfinite(added).all()),
                "Nonfinite message or residual")
        records.append((ids,base.index_select(0,ids),delta))
        aux.clear()
    class IndexAddObserver(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            nonlocal pending
            kwargs=kwargs or {}
            result=func(*args,**kwargs)
            if active is not None and func is T.ops.aten.index_add.default:
                require(pending is None and args[1]==0 and kwargs.get("alpha",1)==1,
                        "Unexpected index_add semantics")
                pending=(args[0],args[2],args[3],result)
            return result
    model_radii=[]
    def trace_rbf(_module,args):
        model_radii.append(args[0])
    handles=[model.backbone.rbf.register_forward_pre_hook(trace_rbf)]
    for layer in model.backbone.att_layers:
        handles.extend([layer.register_message_forward_pre_hook(start),layer.register_message_forward_hook(stop)])
        if strict:
            handles.extend([layer.msg_layer.register_forward_hook(base_hook),
                            layer.geometry_residual.register_forward_hook(residual_hook)])
    try:
        with T.inference_mode(),IndexAddObserver():
            prediction=model(batch).reshape(-1)
    finally:
        for h in handles:h.remove()
    require(len(records)==5 and prediction.shape==(batch.num_graphs,) and bool(T.isfinite(prediction).all()),
            "Unexpected prediction count or missing DR layer")
    require(all(T.equal(r[0],records[0][0]) for r in records),"Selected edge row identity differs between layers")
    require(len(model_radii)==1 and tuple(model_radii[0].shape)==(batch.num_edges,),"Missing actual RBF input")
    return prediction,records,model_radii[0]


def tensor_stats(T,records,graphs):
    """Reduce actual operands and attach the local denominator threshold."""
    import numpy as np
    frame=[]
    starts=np.cumsum([0]+[g.edges_total for g in graphs])
    for i,(ids,base,delta) in enumerate(records):
        n_delta=T.linalg.vector_norm(delta.flatten(1),dim=1)
        n_base=T.linalg.vector_norm(base.flatten(1),dim=1)
        mat=T.cat((n_delta[:,None],n_base[:,None],T.linalg.vector_norm(delta,dim=2),
                   T.linalg.vector_norm(base,dim=2),delta.mean(dim=2),delta.abs().amax(dim=2)),dim=1).cpu().numpy()
        edge_ids=ids.cpu().numpy()
        require(np.isfinite(mat).all(),"Nonfinite extracted statistics")
        chunks=[]
        for graph_ix,g in enumerate(graphs):
            mask=(edge_ids>=starts[graph_ix])&(edge_ids<starts[graph_ix+1])
            local=edge_ids[mask]-starts[graph_ix]
            stats=mat[mask]
            require(np.array_equal(local,np.flatnonzero(g.edges["gate"])),"Operand rows do not match local gate")
            pos=stats[:,1][stats[:,1]>0]
            threshold=RATIO_SCALE_FRACTION*float(np.median(pos)) if len(pos) else None
            ratio=np.full(len(stats),np.nan,dtype=np.float64)
            valid=np.zeros(len(stats),dtype=bool) if threshold is None else stats[:,1]>threshold
            ratio[valid]=stats[valid,0].astype(np.float64)/stats[valid,1].astype(np.float64)
            chunks.append(dict(layer_id=i,edge_row=local,stats=stats,threshold=threshold,ratio=ratio,ratio_valid=valid))
        frame.append(chunks)
    return frame

def choose_samples(builder,records,structures):
    """Bounded CPU selection with coverage of provenance classes and graph sizes."""
    ar=[len(r["atoms"]["elements"]) for r in records]
    chosen=set([0,min(range(COUNT),key=ar.__getitem__),max(range(COUNT),key=lambda i: ar[i] if ar[i]<=100 else -1)])
    chosen.update(i for i,r in enumerate(structures) if r["exact_train_test_overlap"]=="True")
    candidates=sorted(chosen)+[i for i in range(128) if i not in chosen]
    required={"eligible","periodic_eligible","eligible_periodic_self","lattice_only","mixed_origin","multiple_images","nonperiodic_eligible"}
    graphs={}
    covered=set()
    for i in candidates:
        g=builder.build(records[i])
        e=g.edges
        tags={"eligible"} if e["physical_analysis"].any() else set()
        for label,mask in (("periodic_eligible",e["periodic"]&e["physical_analysis"]),
                           ("nonperiodic_eligible",~e["periodic"]&e["physical_analysis"]),
                           ("eligible_periodic_self",e["periodic"]&e["same_atom"]&e["physical_analysis"]),
                           ("lattice_only",e["origin"]==2),("mixed_origin",e["origin"]==3),
                           ("multiple_images",e["directed_atom_pair_multiplicity"]>1)):
            if mask.any():tags.add(label)
        if i in chosen or tags-covered:
            graphs[i]=g
            covered|=tags
        if required<=covered and chosen<=graphs.keys():break
    require(required<=covered,"Missing real-sample edge category: "+str(required-covered))
    return dict(sorted(graphs.items())),sorted(covered)


def cpu_check(T,src,ck,records,structures,paired,out):
    import numpy as np
    from data import graph as official_graph
    builder=Builder(T)
    geometries,coverage=choose_samples(builder,records,structures)
    graph_list=list(geometries.values())
    geometry=batched(graph_list,"cpu")
    p=frozen.json_object(frozen.PARENT/"MP_TRAINING_PROTOCOL.json")
    sample_info=[]
    for i,g in geometries.items():
        ref=official_graph(records[i],p,cache=False)
        require(all(T.equal(getattr(ref,k),getattr(g.data,k)) for k in
                    ("x","edge_index","edge_attr","pilot_physical","pilot_geo","pilot_gate")),
                "Analysis graph differs from the frozen Test graph on "+records[i]["id"])
        sample_info.append(dict(material_id=records[i]["id"],test_index=i,raw_pos=records[i]["raw_pos"],
                                structure_sha256=structures[i]["structure_sha256"],atoms=g.atoms,
                                edges=g.edges_total,physical_edges=g.physical,trace=g.trace,
                                edge_origin_counts=dict(Counter(str(x) for x in g.edges["origin"])),
                                directed_duplicates=int((g.edges["tuple_multiplicity"]>1).sum()),
                                zero_shift_self=int(g.edges["zero_shift_self"].sum())))
    checks=[]
    writer_verified=False
    for seed in SEEDS:
        model=load_model(T,src,ck,seed,"cpu")
        before=weight_hash(T,model)
        pred0=forward(T,model,geometry)
        pred1,layer_rows,radius=instrument(T,model,geometry,strict=True)
        require(T.allclose(pred0,pred1,atol=PRED_ATOL,rtol=PRED_RTOL)
                and np.allclose(radius.cpu().numpy(),np.concatenate([g.edges["r_angstrom"] for g in graph_list]),
                                atol=GEOM_ATOL,rtol=GEOM_RTOL),"Hook changed prediction or consumed radius")
        multi_stats=tensor_stats(T,layer_rows,graph_list)
        if not writer_verified:
            from radial_stats import FeatureWriter
            import pyarrow.parquet as pq
            i,g=next(iter(geometries.items()))
            output=out/"CPU_EXAMPLE_GEOMETRY.parquet"
            payload=geometry_payload(i,records[i],structures[i],g,radius[:g.edges_total].numpy())
            with TableWriter(output,"geometry") as w:
                w.append(payload)
            example_res=out/"CPU_EXAMPLE_RESIDUALS.parquet"
            with TableWriter(example_res,"residual") as w:
                for layer in multi_stats:
                    w.append(residual_payload(i,seed,layer[0]))
            with FeatureWriter(out/"CPU_EXAMPLE_CRYSTAL_FEATURES.csv") as w:
                add_features(w,seed,i,structures[i],g,[x[0] for x in multi_stats],paired[seed,records[i]["id"]])
            example=pq.read_table(output)
            require(example.num_rows==g.edges_total and np.array_equal(example["edge_row"].to_numpy(),g.edges["edge_row"])
                    and pq.read_metadata(example_res).num_rows==5*int(g.edges["gate"].sum()),"CPU Parquet readback mismatch")
            writer_verified=True
        pred_drift, edge_delta_drift, base_drift, historic_drift, angle_drift=[],[],[],[],[]
        for j,(i,g) in enumerate(geometries.items()):
            single=batched([g],"cpu")
            ref0=forward(T,model,single)
            ref1,captures,r_single=instrument(T,model,single,strict=True)
            require(T.allclose(ref0,ref1,atol=PRED_ATOL,rtol=PRED_RTOL)
                    and T.allclose(ref1,pred1[j:j+1],atol=BATCH_ATOL,rtol=BATCH_RTOL),
                    "Prediction instrumentation or single/batched invariance failed")
            starts=sum(h.edges_total for h in graph_list[:j])
            norm=src["data"]["train_only_normalization"]
            historic=float(paired[seed,records[i]["id"]]["y_dr"])
            historic_drift.append(abs(float(ref1[0])*norm["std"]+norm["mean"]-historic))
            angle_drift.append(float((r_single-radius[starts:starts+g.edges_total]).abs().max()))
            singles=tensor_stats(T,captures,[g])
            for layer,((ix,base,delta),(multi_ix,multi_base,multi_delta)) in enumerate(zip(captures,layer_rows,strict=True)):
                sel=(multi_ix>=starts)&(multi_ix<starts+g.edges_total)
                require(T.equal(ix,multi_ix[sel]-starts)
                        and T.allclose(base,multi_base[sel],atol=BATCH_ATOL,rtol=BATCH_RTOL)
                        and T.allclose(delta,multi_delta[sel],atol=BATCH_ATOL,rtol=BATCH_RTOL),
                        "Batch edge operand mismatch at "+records[i]["id"]+f" layer {layer}")
                base_drift.append(float((base-multi_base[sel]).abs().max()))
                edge_delta_drift.append(float((delta-multi_delta[sel]).abs().max()))
                require(np.array_equal(singles[layer][0]["edge_row"],multi_stats[layer][j]["edge_row"])
                        and np.array_equal(singles[layer][0]["ratio_valid"],multi_stats[layer][j]["ratio_valid"]),
                        "Batch threshold/gate changed")
            pred_drift.append(float((ref1-pred1[j:j+1]).abs().max()))
        require(weight_hash(T,model)==before and not any(m.training for m in model.modules())
                and all(l.context is None and l.inputs is None and not l._message_forward_hooks and not l._message_forward_pre_hooks
                        for l in model.backbone.att_layers), "Observer changed model state or left hooks attached")
        checks.append(dict(seed=seed,checkpoint=ck[f"FE_DR_seed{seed}"]["checkpoint_path"],
                           checkpoint_sha256=ck[f"FE_DR_seed{seed}"]["checkpoint_sha256"],
                           before_after_weight_hash=before,eval_all_modules=True,layers_observed=len(layer_rows),
                           max_abs_hook_prediction_difference=float((pred0-pred1).abs().max()),
                           max_abs_single_batch_prediction_difference=max(pred_drift),
                           max_abs_single_batch_correction_component_difference=max(edge_delta_drift),
                           max_abs_single_batch_base_component_difference=max(base_drift),
                           max_abs_single_batch_radius_difference_angstrom=max(angle_drift),
                           max_abs_vs_historical_gpu_prediction_eV_per_atom=max(historic_drift),
                           selected_edges_per_layer=int(len(layer_rows[0][0])),
                           absolute_correction_norm_range=[
                               float(min(c["stats"][:,0].min() for layer in multi_stats for c in layer)),
                               float(max(c["stats"][:,0].max() for layer in multi_stats for c in layer))],
                           finite=True,hook_did_not_modify_weights=True))
    require(not T.cuda.is_initialized(),"CPU preflight touched CUDA")
    import pyarrow as pa
    require(pa.Codec.is_available("zstd"),"Parquet Zstd unavailable")
    # Real-data structural counts provide a transparent capacity projection; no extrapolated findings.
    atom_total=sum(len(row["atoms"]["elements"]) for row in records)
    atom_sample=sum(g.atoms for g in graph_list)
    all_edges=int(math.ceil(sum(g.edges_total for g in graph_list)/atom_sample*atom_total))
    gate_edges=int(math.ceil(sum(int(g.edges["gate"].sum()) for g in graph_list)/atom_sample*atom_total))
    rows_layer=gate_edges*5*len(SEEDS)
    estimate=dict(full_test_atoms=atom_total,estimated_total_directed_edge_rows=all_edges,
                  estimated_selected_directed_edge_rows_per_seed_layer=gate_edges,
                  estimated_total_residual_rows=rows_layer,
                  assumption="Ratio of sample edges/atoms scaled by exact full Test atom count, not a census",
                  metadata_bytes_per_edge=110,residual_bytes_per_row=120,
                  feature_rows_upper_bound=COUNT*3*6*BIN_COUNT,
                  reserve_factor=2,
                  resident_graphs_in_formal_analysis=1)
    estimate["upper_planning_bytes"]=int(2*(all_edges*110+rows_layer*120+
                                            estimate["feature_rows_upper_bound"]*300+300*1024**2))
    estimate["free_bytes_at_check"]=shutil.disk_usage(out).free
    require(estimate["free_bytes_at_check"]>=estimate["upper_planning_bytes"],"Disk room below measured planning estimate")
    report=dict(status=PREFLIGHT_PASS,samples=sample_info,covered_edge_types=coverage,seeds=checks,
      cpu_only=True,cuda_initialized=False,canonical_stage0_source_sha256=frozen.sha(FROZEN/"SOURCE_MANIFEST.json"),
      standalone_scripts_sha256={p.name:frozen.sha(p) for p in (HERE/"radial_extract.py", HERE/"radial_stats.py")},
      tolerances=dict(hook_prediction_atol=PRED_ATOL,hook_prediction_rtol=PRED_RTOL,
                      single_batch_atol=BATCH_ATOL,single_batch_rtol=BATCH_RTOL,geometry_atol=GEOM_ATOL,geometry_rtol=GEOM_RTOL),
      projected_output=estimate,parquet_pyarrow_version=pa.__version__,parquet_codec="zstd",
      parquet_and_features_real_sample_write_verified=writer_verified,
      historical_test_predictions_are_reference_only=True)
    write_json(out/"RADIAL_CPU_PREFLIGHT.json",report)
    print("CPU validation complete",out/"RADIAL_CPU_PREFLIGHT.json",flush=True)
    return report


def forward(T,model,batch):
    with T.inference_mode():
        return model(batch).reshape(-1)


def geometry_payload(idx,row,meta,g,model_radius):
    n=g.edges_total
    return dict(g.edges,r_model_fp32=model_radius,test_index=[idx]*n,material_id=[row["id"]]*n,
                structure_sha256=[meta["structure_sha256"]]*n,archive_raw_pos=[row["raw_pos"]]*n,
                atom_count=[g.atoms]*n)


def residual_payload(idx,seed,e):
    import numpy as np
    n=len(e["edge_row"])
    q=e["stats"]
    result=dict(test_index=[idx]*n,seed=[seed]*n,layer_id=[e["layer_id"]]*n,edge_row=e["edge_row"],
                delta_norm=q[:,0],base_norm=q[:,1],ratio=e["ratio"],ratio_valid=e["ratio_valid"],
                ratio_base_threshold=np.full(n,e["threshold"] if e["threshold"] is not None else np.nan))
    for h in range(4):
        result.update({f"delta_l2_head{h}":q[:,2+h],f"base_l2_head{h}":q[:,6+h],
                       f"delta_mean_head{h}":q[:,10+h],f"delta_maxabs_head{h}":q[:,14+h]})
    return result


def run_gpu(T,src,ck,records,structures,paired,out,preflight,*,collection_only):
    import numpy as np
    from gpu_guard import verify_context
    from runtime_env import environment
    from radial_stats import FeatureWriter
    gpu=verify_context(T)
    require(gpu["actual_context_uuid"]==GPU,"Unexpected physical GPU")
    info=environment(T)
    require(info["tf32"]["matmul"] is False,"Unexpected TF32 matmul policy")
    write_json(out/"RUNTIME.json",dict(gpu=gpu,environment=info,device="cuda:0"))
    models={s:load_model(T,src,ck,s,"cuda:0") for s in SEEDS}
    weight_hashes={s:weight_hash(T,model) for s,model in models.items()}
    builder=Builder(T)
    gate_rows=0
    counts=Counter()
    rows_by_seed=Counter()
    all_edges=0
    timings=time.monotonic()
    # Crystal binning is an analysis output. Both modes share the edge collectors below.
    crystal_output=(nullcontext() if collection_only else FeatureWriter(out/"CRYSTAL_RADIAL_FEATURES.csv"))
    with TableWriter(out/"DIRECTED_EDGE_GEOMETRY.parquet","geometry") as geometry, \
         TableWriter(out/"EDGE_LAYER_RESIDUALS.parquet","residual") as residual, \
         crystal_output as crystal:
        for idx, (row, meta) in enumerate(zip(records,structures,strict=True)):
            g=builder.build(row)
            batch=batched([g],"cuda:0")
            mid=row["id"]
            current_radius=None
            for seed,model in models.items():
                observed,operands,model_r=instrument(T,model,batch,strict=idx==0)
                r=model_r.cpu().numpy()
                require(np.allclose(r,g.edges["r_angstrom"],atol=GEOM_ATOL,rtol=GEOM_RTOL),
                        "Post-device radius differs from independent geometry")
                if current_radius is None:
                    current_radius=r
                require(np.array_equal(r,current_radius),"Runtime distance changed across seeds")
                if idx==0:
                    benchmark=forward(T,model,batch)
                    require(T.allclose(benchmark,observed,atol=GPU_PRED_ATOL,rtol=GPU_PRED_RTOL),
                            "Live GPU hook verification failed")
                layer=tensor_stats(T,operands,[g])
                del operands, observed, model_r
                for data in layer:
                    e=data[0]
                    residual.append(residual_payload(idx,seed,e))
                    rows_by_seed[seed]+=len(e["edge_row"])
                if crystal is not None:
                    add_features(crystal,seed,idx,meta,g,[x[0] for x in layer],paired[seed,mid])
            e=geometry_payload(idx,row,meta,g,current_radius)
            n=g.edges_total
            geometry.append(e)
            gate_rows+=int(e["gate"].sum())
            all_edges+=n
            counts.update(str(x) for x in e["origin"])
            if idx%100==0:
                # No silent subsampling. The output remains incomplete on a capacity or GPU failure.
                require(shutil.disk_usage(out).free>=preflight["projected_output"]["upper_planning_bytes"]//4,
                        "Export free space depleted")
                print(f"{idx+1}/{COUNT} materials captured",flush=True)
        require(geometry.count==all_edges and residual.count==sum(rows_by_seed.values()),"Writer counts changed")
    require(all(rows_by_seed[s]==5*gate_rows for s in SEEDS),"Incomplete seed-layer extraction")
    require(all(weight_hash(T,models[s])==h for s,h in weight_hashes.items()),"Model state changed in extraction")
    base=frozen.json_object(HERE/"RADIAL_EXTRACTION_AUDIT.json")
    base.update(status="FORMAL_RADIAL_EXTRACTION_COMPLETE",observed_materials=COUNT,observed_seeds=list(SEEDS),
                residual_rows=sum(rows_by_seed.values()),residual_rows_by_seed=rows_by_seed,
                observed_edges=all_edges,model_gate_edges=gate_rows,origins=counts,gpu=gpu,
                weights_preserved=weight_hashes,elapsed_extraction_seconds=time.monotonic()-timings,
                model_outputs_published=False,formal_test_metrics_recomputed=False)
    seal_run(out,ck,preflight,base,collection_only=collection_only)


def verify_collection_tables(out,base):
    from pyarrow.parquet import ParquetFile
    from radial_stats import parquet_schema
    tables={}
    for name,kind,expected in (
        ("DIRECTED_EDGE_GEOMETRY.parquet","geometry",base["observed_edges"]),
        ("EDGE_LAYER_RESIDUALS.parquet","residual",base["residual_rows"]),
    ):
        with ParquetFile(out/name) as table:
            metadata=table.metadata
            require(metadata.num_rows==expected>0 and metadata.num_row_groups>0
                    and table.schema_arrow.equals(parquet_schema(kind)),
                    f"Persisted collection row count or schema differs: {name}")
            tables[name]=dict(rows=metadata.num_rows,row_groups=metadata.num_row_groups)
    return tables


def write_sums(out,files):
    frozen.write_text(out/"SHA256SUMS","".join(f"{h}  {name}\n" for name,h in sorted(files.items())))


def seal_run(out,ck,preflight,base,*,collection_only):
    if collection_only:
        base.update(execution_mode="collection_only",analysis_executed=False,
                    persisted_tables=verify_collection_tables(out,base))
    write_json(out/"RADIAL_EXTRACTION_AUDIT.json",base)
    if not collection_only:
        finish_analysis(out,base)
    files={q.name:frozen.sha(q) for q in sorted(out.iterdir()) if q.is_file()}
    write_json(out/"SOURCE_INDEX.json",dict(stage0=str(FROZEN),stage0_files={
        name:frozen.sha(FROZEN/name) for name in ("SOURCE_MANIFEST.json","FREEZE_ACCEPTANCE.json","MP_FE_PAIRED_PREDICTIONS.csv","MP_FE_TEST_STRUCTURES.csv")},
        extraction_scripts=preflight["standalone_scripts_sha256"],checkpoints={
            str(s):{k:ck[f"FE_DR_seed{s}"][k] for k in ("checkpoint_path","checkpoint_sha256","config_sha256")} for s in SEEDS},
        generated_files=files))
    files["SOURCE_INDEX.json"]=frozen.sha(out/"SOURCE_INDEX.json")
    if collection_only:
        write_sums(out,files)
        status="MECHANISM_STAGE1_COLLECTION_COMPLETE"
        pending=out/".COLLECTION_COMPLETE.json.pending"
        write_json(pending,dict(status=status,files=files,sha256sums_sha256=frozen.sha(out/"SHA256SUMS"),
                                observed_materials=base["observed_materials"],observed_seeds=base["observed_seeds"],
                                analysis_executed=False,phase2_started=False))
        # Atomically publish the complete marker without overwriting an existing marker.
        os.link(pending,out/"COLLECTION_COMPLETE.json")
        pending.unlink()
        print(status,out,flush=True)
        return
    write_json(out/"COMPLETE.json",dict(status="MECHANISM_STAGE1_RADIAL_DISTANCE_COMPLETE",files=files,phase2_started=False))
    files["COMPLETE.json"]=frozen.sha(out/"COMPLETE.json")
    write_sums(out,files)
    print("MECHANISM_STAGE1_RADIAL_DISTANCE_COMPLETE",out,flush=True)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--collect-only",action="store_true",help="Seal the edge tables without statistics or figures")
    args=parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="-1" if args.check else GPU,
                      CUDA_DEVICE_ORDER="PCI_BUS_ID",PYTHONDONTWRITEBYTECODE="1")
    src,ck,records,structures,paired=check_inputs()
    if args.check:
        out=HERE/f"cpu_check_{time.time_ns()}"
        out.mkdir(exist_ok=False)
        guarded_write_scope(out)
        cpu_check(runtime(True),src,ck,records,structures,paired,out)
        return
    preflight=frozen.json_object(HERE/"RADIAL_CPU_PREFLIGHT.json")
    require(preflight["status"]==PREFLIGHT_PASS and not preflight["cuda_initialized"]
            and preflight["canonical_stage0_source_sha256"]==frozen.sha(FROZEN/"SOURCE_MANIFEST.json"),
            "Stage-1 CPU acceptance missing or stale")
    for name,h in preflight["standalone_scripts_sha256"].items():
        require(frozen.sha(HERE/name)==h,"Extraction/analysis source changed since CPU acceptance")
    require(shutil.disk_usage(HERE).free>=preflight["projected_output"]["upper_planning_bytes"],"Disk availability below planned export")
    sys.path.insert(0,str(CODE))
    from common import LOCK
    from gpu_guard import boundary
    with open(LOCK,"r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        boundary()
        out=HERE/f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{time.time_ns()}"
        out.mkdir(exist_ok=False)
        guarded_write_scope(out)
        try:
            run_gpu(runtime(False),src,ck,records,structures,paired,out,preflight,
                    collection_only=args.collect_only)
        except BaseException as exc:
            import traceback
            write_json(out/"STOP_REPORT.json",{"status":"INCOMPLETE","error":repr(exc),"trace":traceback.format_exc()})
            raise


if __name__=="__main__":
    main()
