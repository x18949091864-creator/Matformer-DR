"""Manually reproduce the bound held-out evaluator. CPU check opens no Test labels."""
import argparse
import functools
import hashlib
import csv
import json
import math
import os
import sys
import zipfile
from pathlib import Path

from .checkpoint import bindings, checked_model, digest
from .data_identity import checked_files
from .models import forward

SIZES = {"jarvis_fe": 64, "mp_fe": 1, "jarvis_opt": 1}

def bound_rows(dataset, paths, plan):
    member = {"jarvis_fe":"jdft_3d-8-18-2021.json","jarvis_opt":"jdft_3d-8-18-2021.json","mp_fe":"megnet.json"}[dataset]
    with zipfile.ZipFile(paths["archive"]) as z:
        with z.open(member) as f:
            full = json.load(f)
    if dataset == "mp_fe":
        with paths["split"].open(newline="") as f:
            identities = [r for r in csv.DictReader(f) if r["partition"] == "test"]
        positions = [int(r["archive_raw_pos"]) for r in identities]
        ids = [r["sample_id"] for r in identities]
        targets = [float(r["target"]) for r in identities]
        identity_key = "id"
    elif dataset == "jarvis_fe":
        with paths["test_order"].open(newline="") as f:
            identities = list(csv.DictReader(f))
        positions = [int(r["raw_pos"]) for r in identities]
        ids = [r["jid"] for r in identities]
        targets = [float(r["target"]) for r in identities]
        identity_key = "jid"
    else:
        manifest = json.loads(paths["split"].read_text())
        positions, ids = manifest["test_raw_positions"], manifest["test_jids"]
        targets = None
        identity_key = "jid"
    if len(positions) != len(ids) or len(positions) != plan["counts"][2]:
        raise ValueError("Held-out coverage differs from frozen plan")
    for idx, (pos, key) in enumerate(zip(positions, ids)):
        record = full[pos]
        val = float(record[plan["target"]])
        if record[identity_key] != key or not math.isfinite(val) or targets is not None and val != targets[idx]:
            raise ValueError("Row identity or target mismatch at index " + str(idx))
        if dataset in ("jarvis_fe","mp_fe"):
            expected_hash = identities[idx]["structure_sha256"]
            encoded = json.dumps(record["atoms"],sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()
            if hashlib.sha256(encoded).hexdigest()!=expected_hash:
                raise ValueError("Test structure mismatch at index "+str(idx))
        yield idx, pos, key, record["atoms"], val

@functools.lru_cache(maxsize=1)
def lookup_cgcnn():
    from matformer.graphs import PygStructureDataset
    return PygStructureDataset._get_attribute_lookup("cgcnn")

def crystallographic_graph(atoms, position):
    import torch as T
    from jarvis.core.atoms import Atoms
    from ppaic_s1_pilot.provenance import trace_graph
    graph, receipt = trace_graph(Atoms.from_dict(atoms))
    if not receipt["row_exact_replay"]:
        raise ValueError("Historical graph provenance could not be reproduced")
    lookup = lookup_cgcnn()
    graph.x = T.as_tensor(lookup[graph.x.to(T.int64).reshape(-1).numpy()],dtype=T.float32)
    graph.pilot_physical = graph.pilot_origin == 1
    graph.pilot_geo = T.zeros(graph.num_edges,1)
    graph.pilot_gate = T.zeros(graph.num_edges)
    graph.shuffle_id = T.tensor([position],dtype=T.int64)
    return graph

def predicted(rows, model, recipe, normalization, size, device, graph_builder=crystallographic_graph):
    import torch as T
    from torch_geometric.data import Batch
    from itertools import islice
    model.eval()
    iterator = iter(rows)
    while items := list(islice(iterator, size)):
        g = Batch.from_data_list([graph_builder(atoms, pos) for _,pos,_,atoms,_ in items]).to(device)
        with T.inference_mode():
            result = forward(model, recipe, g).reshape(-1).double().cpu()
        if len(result) != len(items) or not bool(T.isfinite(result).all()):
            raise ValueError("Output shape or finite-value gate failed")
        for (index, pos, mid, _, target), val in zip(items, result.tolist()):
            normalized = float((T.tensor(target,dtype=T.float32)-normalization["mean"])/normalization["std"])
            value = val*normalization["std"]+normalization["mean"]
            yield dict(test_row_id=index,raw_pos=pos,material_id=mid,target=target,prediction=value,
                normalized_target=normalized,normalized_prediction=val)

def metrics(dataset, rows, norm):
    # Match the original units and aggregation source explicitly. Raw64 is also exported for comparison.
    d = [r["prediction"]-r["target"] for r in rows]
    raw = {"mae":math.fsum(abs(x) for x in d)/len(d),
           "rmse":math.sqrt(math.fsum(x*x for x in d)/len(d))}
    if dataset == "jarvis_fe":
        return dict(raw64=raw,official=raw,rule="Stage15 common raw64")
    e = [r["normalized_prediction"]-r["normalized_target"] for r in rows]
    if dataset == "jarvis_opt":
        from sklearn.metrics import mean_absolute_error,mean_squared_error
        p=[r["normalized_prediction"] for r in rows];y=[r["normalized_target"] for r in rows]
        values={"mae":float(mean_absolute_error(y,p)*norm["std"]),
                "rmse":float(mean_squared_error(y,p)**.5*norm["std"])}
        return dict(raw64=raw,official=values,rule="OPT frozen normalized sklearn metric")
    values={"mae":math.fsum(abs(x) for x in e)/len(e)*norm["std"],
            "rmse":math.sqrt(math.fsum(x*x for x in e)/len(e))*norm["std"]}
    return dict(raw64=raw,official=values,rule="MP FE frozen normalized error × train std")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--check",action="store_true")
    m.add_argument("--run",action="store_true")
    p.add_argument("--dataset",choices=tuple(SIZES),required=True)
    p.add_argument("--id",required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--file",action="append",default=[],type=lambda x:x.split("=",1),metavar="ROLE=FILE")
    p.add_argument("--allow-legacy-state",action="store_true")
    p.add_argument("--authorize")
    p.add_argument("--gpu-index",type=int)
    p.add_argument("--gpu-uuid")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    paths={k:Path(x) for k,x in args.file}
    if len(paths)!=len(args.file):
        p.error("Duplicate input role")
    row=next((x for x in bindings(args.dataset) if x["id"]==args.id),None)
    if row is None:
        p.error("Checkpoint recipe is unavailable")
    if args.run and (args.authorize!="EVALUATE_FROZEN_REPRODUCTION" or args.gpu_index is None or not args.gpu_uuid or not args.output):
        p.error("Manual Test approval, explicit GPU identity and new output directory required")
    if args.run and args.dataset=="jarvis_opt" and row["arm"]=="Standard":
        verified=(row.get("prediction_provenance")=="V3_RECONSTRUCTED_EXPORT_BINDING"
                  and bool(row.get("prediction_SHA256")))
        if not verified:
            p.error("OPT Standard export requires the registered export binding (prediction_SHA256 + prediction_provenance); see configs/jarvis_opt/V3_OPT_STANDARD_BINDINGS.json")
        print("NOTE: OPT Standard prediction provenance is V3-reconstructed; the contemporaneous checkpoint->export receipt is absent.",file=sys.stderr)
    plan=checked_files(args.dataset,paths)
    if args.check:
        os.environ["CUDA_VISIBLE_DEVICES"]=""
        import torch
        torch.set_num_threads(1)
        torch.cuda.is_available=lambda:False
        checked_model(row,args.checkpoint,args.allow_legacy_state)
        assert not torch.cuda.is_initialized()
        print(json.dumps({"status":"CPU_TEST_INPUT_AND_MODEL_CHECK_PASS","samples_expected":plan["counts"][2],
                          "id":row["id"],"real_test":False}))
        return
    out=args.output.resolve()
    if out.exists() or not out.parent.is_dir():
        p.error("A fresh output directory with an existing parent is required")
    os.environ["MATFORMER_OUTPUT_ROOT"]=str(out.parent)
    os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu_uuid
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    from mp_bulk_portable.gpu import selected_device
    with selected_device(args.gpu_index,args.gpu_uuid):
        import torch
        torch.set_num_threads(1)
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError("Explicit mapped device unavailable")
        model=checked_model(row,args.checkpoint,args.allow_legacy_state).to("cuda:0")
        out.mkdir()
        records=list(predicted(bound_rows(args.dataset,paths,plan),model,row["recipe"],plan["normalization"],SIZES[args.dataset],"cuda:0"))
        if len(records)!=plan["counts"][2] or [x["test_row_id"] for x in records]!=list(range(len(records))):
            raise ValueError("Incomplete ordered test")
        output=out/"predictions.csv"
        with output.open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        with (out/"TEST_COMPLETE.json").open("x") as f:
            json.dump({"type":"NEW_REPRODUCTION","id":row["id"],"count":len(records),"unit":plan["unit"],
                "selection":row["selection"],"code_SHA256":digest(__file__),"checkpoint_SHA256":row["checkpoint_SHA256"],
                "prediction_SHA256":digest(output),"GPU_UUID":args.gpu_uuid,**metrics(args.dataset,records,plan["normalization"])},f,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
