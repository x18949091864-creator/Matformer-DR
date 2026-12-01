"""Exact AST copies of accepted MP tensor/edge semantics; no MP entry/runtime bindings."""
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import numpy as np
GEOM_ATOL,GEOM_RTOL=2e-6,3e-7
RATIO_SCALE_FRACTION=1e-3
def require(claim, message):
    if not claim:
        raise RuntimeError(message)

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

def parquet_schema(kind):
    import pyarrow as pa
    i, j, strict, num, wide=pa.int32(),pa.int8(),pa.bool_(),pa.float32(),pa.float64()
    if kind=="geometry":
        fields=[(k,i) for k in ("test_index","edge_row","archive_raw_pos","atom_count","src_atom","dst_atom",
                  "shift_a","shift_b","shift_c","tuple_multiplicity","directed_atom_pair_multiplicity","neighbor_recursions")]
        fields += [("material_id",pa.string()),("structure_sha256",pa.string()),("origin",j),
                   ("r_angstrom",wide),("r_archive_angstrom",wide),("r_model_fp32",num)]
        fields += [(k,strict) for k in ("gate","physical_analysis","periodic","same_atom","zero_shift_self")]
    else:
        fields=[("test_index",i),("seed",i),("layer_id",j),("edge_row",i),("delta_norm",num),("base_norm",num),
                ("ratio",wide),("ratio_valid",strict),("ratio_base_threshold",num)]
        fields += [(f"{label}_head{k}",num)
                   for label in ("delta_l2","base_l2","delta_mean","delta_maxabs") for k in range(4)]
    return pa.schema(fields)

class TableWriter:
    def __init__(self,path,kind):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.pa=pa
        self.schema=parquet_schema(kind)
        self.writer=pq.ParquetWriter(path,self.schema,compression="zstd",compression_level=4)
        self.cache=[]
        self.pending=0
        self.count=0

    def __enter__(self):
        return self

    def append(self,d):
        if d.keys()!=set(self.schema.names):
            raise ValueError("Parquet columns mismatch")
        t=self.pa.Table.from_arrays([self.pa.array(d[f.name],type=f.type,from_pandas=True) for f in self.schema],schema=self.schema)
        self.cache.append(t)
        self.pending+=t.num_rows
        self.count+=t.num_rows
        if self.pending>=65536:self.flush()

    def flush(self):
        if self.pending:
            self.writer.write_table(self.pa.concat_tables(self.cache),row_group_size=65536)
        self.cache=[]
        self.pending=0

    def __exit__(self,*args):
        self.flush()
        self.writer.close()
