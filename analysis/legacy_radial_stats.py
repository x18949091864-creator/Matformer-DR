"""Streaming Parquet and crystal-weighted stage-1 summaries."""
import csv
from itertools import combinations
import math
from pathlib import Path

import numpy as np

BINS=np.array([0,1.5,2,2.5,3,3.5,4,5,6,8,np.inf],dtype=np.float64)
BIN_COUNT=len(BINS)-1
SEEDS=(123,42,2025)
BOOTSTRAPS=999
BOOT_SEED=20251117
MIN_CORR=20
LEVELS=("mean","median","p10","p25","p75","p90")


def bin_ids(r):
    return np.searchsorted(BINS,r,side="right")-1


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


FIELDS=("seed","material_id","test_index","structure_sha256","repeat_structure","layer_id","bin_id",
        "atom_count","all_edge_count","physical_edge_count","edge_count","edge_fraction",
        "ratio_edge_count","ratio_coverage","y_true","ae_matformer","ae_dr","improvement",
        "delta_edge_sum","ratio_edge_sum","base_mean",
        *[f"{prefix}_{stat}" for prefix in ("delta","ratio") for stat in LEVELS])


class FeatureWriter:
    def __init__(self,path):
        self.path=Path(path)

    def __enter__(self):
        self.file=self.path.open("x",newline="",encoding="utf-8")
        self.writer=csv.DictWriter(self.file,fieldnames=FIELDS)
        self.writer.writeheader()
        return self.writer

    def __exit__(self,*args):
        self.file.close()


def describe(v,prefix):
    if not len(v):return {f"{prefix}_{k}":None for k in LEVELS}
    med,p10,p25,p75,p90=np.quantile(v,[.5,.1,.25,.75,.9])
    return dict(zip((f"{prefix}_{k}" for k in LEVELS),[v.mean(),med,p10,p25,p75,p90]))


def add_features(writer,seed,index,meta,g,layers,paired):
    indices=layers[0]["edge_row"]
    if not all(np.array_equal(indices,y["edge_row"]) for y in layers):
        raise ValueError("Different layer edge order")
    mask=g.edges["physical_analysis"][indices]
    bins=bin_ids(g.edges["r_angstrom"][indices])
    delta=np.array([r["stats"][:,0] for r in layers],dtype=np.float64)
    base=np.array([r["stats"][:,1] for r in layers],dtype=np.float64)
    ratio=np.array([r["ratio"] for r in layers],dtype=np.float64)
    # Require all five valid denominators for the layer-averaged edge ratio.
    for l,a,b,c in [(-1,delta.mean(0),base.mean(0),ratio.mean(0)),
                    *[(i,delta[i],base[i],ratio[i]) for i in range(len(layers))]]:
        for bi in range(BIN_COUNT):
            selected=mask&(bins==bi)
            v=a[selected]
            r=c[selected]
            valid=r[np.isfinite(r)]
            n=len(v)
            writer.writerow(dict(
                seed=seed,material_id=meta["material_id"],test_index=index,structure_sha256=meta["structure_sha256"],
                repeat_structure=meta["exact_train_test_overlap"],layer_id=l,bin_id=bi,
                atom_count=g.atoms,all_edge_count=g.edges_total,physical_edge_count=g.physical,edge_count=n,
                edge_fraction=n/g.physical,ratio_edge_count=len(valid),ratio_coverage=len(valid)/n if n else None,
                y_true=paired["y_true"],ae_matformer=paired["ae_matformer"],ae_dr=paired["ae_dr"],
                improvement=paired["improvement"],delta_edge_sum=v.sum(),ratio_edge_sum=valid.sum(),
                base_mean=b[selected].mean() if n else None,**describe(v,"delta"),**describe(valid,"ratio")))


def simple(a):
    return float(np.mean(a)) if len(a) else None


def interval(samples):
    valid=np.asarray(samples,dtype=np.float64)
    valid=valid[np.isfinite(valid)]
    return tuple(map(float,np.quantile(valid,[.025,.975]))) if len(valid) else (None,None)


def write_rows(path, rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def bin_fields(i):
    return dict(bin_id=i,lower_angstrom=BINS[i],upper_angstrom=BINS[i+1],
                interval=f"[{BINS[i]:g}, {BINS[i+1]:g})")


def mean_ci(values,rng):
    outputs=[]
    for _ in range(BOOTSTRAPS):
        draw=rng.integers(0,len(values),len(values))
        outputs.append(float(values[draw].mean()))
    return interval(outputs)


def summary(frame,rng):
    bins=[]
    paired=[]
    for bi in range(BIN_COUNT):
        block=frame[frame.bin_id==bi]
        for response in ("delta","ratio"):
            field=response+"_mean"
            matrix=block.pivot(index="test_index",columns="seed",values=field).reindex(columns=SEEDS)
            for seed in (*SEEDS,"three_seed_mean"):
                raw=block[block.seed==seed] if seed in SEEDS else block
                complete=matrix[seed].dropna() if seed in SEEDS else matrix.dropna().mean(axis=1)
                v=complete.to_numpy()
                usable=raw[raw.test_index.isin(complete.index)]
                lo,hi=mean_ci(v,rng) if len(v) else (None,None)
                edge_count=int(raw.edge_count.sum()) if seed in SEEDS else int(raw[raw.seed==SEEDS[0]].edge_count.sum())
                val_edges=int(usable[f"{response}_edge_sum"].notna().sum())
                sum_n=int(usable[("edge_count" if response=="delta" else "ratio_edge_count")].sum())
                edge_weighted=float(usable[response+"_edge_sum"].sum()/sum_n) if sum_n else None
                bins.append(dict(**bin_fields(bi),response=response,seed=seed,crystal_count=len(v),
                    crystal_coverage=len(v)/4239,physical_edges_per_seed=edge_count,
                    paired_response_crystal_seed_rows=val_edges,valid_edge_seed_observations=sum_n,
                    crystal_mean=simple(v),crystal_median=float(np.median(v)) if len(v) else None,
                    crystal_p10=float(np.quantile(v,.1)) if len(v) else None,
                    crystal_p90=float(np.quantile(v,.9)) if len(v) else None,
                    ci95_low=lo,ci95_high=hi,edge_weighted_mean=edge_weighted,
                    ci_unit="material; seed records kept together",empty_bin=edge_count==0))
            for x,y in combinations(SEEDS,2):
                from scipy.stats import spearmanr
                pair=matrix[[x,y]].dropna()
                a,b=pair[x].to_numpy(),pair[y].to_numpy()
                rho=float(spearmanr(a,b).statistic) if len(a)>=MIN_CORR and np.ptp(a)>0 and np.ptp(b)>0 else None
                paired.append(dict(**bin_fields(bi),response=response,seed_a=x,seed_b=y,paired_materials=len(a),
                                  spearman_rho=rho,mean_absolute_response_difference=simple(abs(a-b))))
    return bins,paired


def rho(stats, x, y, controls=None):
    x=stats.rankdata(x); y=stats.rankdata(y)
    if controls is not None:
        z=np.column_stack((np.ones(len(x)),stats.rankdata(controls,axis=0)))
        x=x-z@np.linalg.lstsq(z,x,rcond=None)[0]
        y=y-z@np.linalg.lstsq(z,y,rcond=None)[0]
    x=x-x.mean(); y=y-y.mean()
    denom=np.linalg.norm(x)*np.linalg.norm(y)
    return float((x@y)/denom) if denom>1e-18 else np.nan


def association(frame,rng):
    from scipy import stats
    fields={"unadjusted":None,"adjusted_for_atom_and_physical_edge_counts":["atom_count","physical_edge_count"]}
    output=[]
    for bi in range(BIN_COUNT):
        b=frame[frame.bin_id==bi]
        # Common eligible-material set provides a paired comparison between seeds.
        matrix=b.pivot(index="test_index",columns="seed",values=["delta_mean","ratio_mean","improvement",
                                                               "atom_count","physical_edge_count"])
        for response in ("delta","ratio"):
            sub=matrix[[response+"_mean","improvement","atom_count","physical_edge_count"]].dropna()
            n=len(sub)
            x=sub[response+"_mean"].reindex(columns=SEEDS).to_numpy()
            y=sub["improvement"].reindex(columns=SEEDS).to_numpy()
            z=np.column_stack([sub[k][SEEDS[0]].to_numpy() for k in ("atom_count","physical_edge_count")])
            draws=rng.integers(0,n,(BOOTSTRAPS,n)) if n>=MIN_CORR else None
            cut=np.quantile(x,[1/3,2/3],axis=0) if n else None
            groups=np.array([(x[:,j]>cut[0,j]).astype(int)+(x[:,j]>cut[1,j]).astype(int) for j in range(len(SEEDS))]).T if n else None
            for adjustment,controls in fields.items():
                for tag in (*SEEDS,"mean_of_three_seed_estimates"):
                    idxs=[SEEDS.index(tag)] if tag in SEEDS else list(range(len(SEEDS)))
                    def statistic(d):
                        values=[rho(stats,x[d,j],y[d,j],z[d] if controls else None) for j in idxs]
                        return float(np.mean(values))
                    point=statistic(slice(None)) if draws is not None else np.nan
                    lo,hi=interval([statistic(d) for d in draws]) if draws is not None and math.isfinite(point) else (None,None)
                    output.append(dict(**bin_fields(bi),response=response,analysis="spearman_rank",seed=tag,
                                       adjustment=adjustment,materials=n,group="",response_cutpoints="",
                                       value=point if math.isfinite(point) else None,ci95_low=lo,ci95_high=hi,
                                       unit="correlation"))
            for group in range(3):
                for tag in (*SEEDS,"mean_of_three_seed_estimates"):
                    idxs=[SEEDS.index(tag)] if tag in SEEDS else list(range(len(SEEDS)))
                    def statistic(d):
                        values=[y[d,j][groups[d,j]==group] for j in idxs]
                        return float(np.mean([a.mean() for a in values])) if all(len(a) for a in values) else np.nan
                    point=statistic(slice(None)) if n else np.nan
                    lo,hi=interval([statistic(d) for d in draws]) if draws is not None and math.isfinite(point) else (None,None)
                    included=int(np.any(groups[:,idxs]==group,axis=1).sum()) if n else 0
                    output.append(dict(**bin_fields(bi),response=response,analysis="mean_improvement_in_response_tertile",seed=tag,
                                       adjustment="unadjusted",materials=included,group=("low","mid","high")[group],
                                       response_cutpoints="|".join(f"{cut[0,j]:.9g},{cut[1,j]:.9g}" for j in idxs) if n else "",
                                       value=point if math.isfinite(point) else None,ci95_low=lo,ci95_high=hi,unit="eV/atom"))
    return output


def make_figure(out,bins):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos=np.arange(BIN_COUNT)
    fig,(ax,cover)=plt.subplots(2,1,figsize=(11,7),sharex=True,gridspec_kw={"height_ratios":[3,1]},layout="constrained")
    offsets=(-.17,0,.17)
    colors=("#325e93","#178270","#9c4e46")
    for seed,offset,color in zip(SEEDS,offsets,colors):
        chosen=[r for r in bins if r["response"]=="delta" and r["seed"]==seed]
        exists=[i for i,r in enumerate(chosen) if r["crystal_mean"] is not None]
        ys=[chosen[i]["crystal_mean"] for i in exists]
        low=[max(0,y-chosen[i]["ci95_low"]) for i,y in zip(exists,ys)]
        high=[max(0,chosen[i]["ci95_high"]-y) for i,y in zip(exists,ys)]
        ax.errorbar(pos[exists]+offset,ys,yerr=[low,high],fmt="o",capsize=3,label=f"Seed {seed}",color=color)
    rows=[r for r in bins if r["response"]=="delta" and r["seed"]=="three_seed_mean"]
    ns=[r["crystal_count"] for r in rows]
    cover.bar(pos,np.array(ns)/4239,color="#8197a7",width=.65)
    for i,n in enumerate(ns):cover.text(i,n/4239+.025,f"{n:,}",ha="center",fontsize=8)
    labels=[r["interval"] for r in rows]
    cover.set(xticks=pos,xticklabels=labels,ylim=(0,1.15),ylabel="Crystal coverage",xlabel="Physical edge distance (Å)")
    ax.set(ylabel="Mean gated residual L2 (message units)",
           title="MP Formation Energy · radial response of eligible directed edges")
    ax.legend(title="Equal-weight crystals; five-layer edge mean")
    ax.text(.01,.99,"95% material-bootstrap intervals · fixed three training seeds · 4,239 crystals",
            transform=ax.transAxes,ha="left",va="top",fontsize=9)
    fig.savefig(out/"FIG_RADIAL_RESPONSE.png",dpi=300)
    fig.savefig(out/"FIG_RADIAL_RESPONSE.pdf")
    plt.close(fig)


def finish_analysis(out,audit):
    import pandas as pd
    rng=np.random.default_rng(BOOT_SEED)
    columns=["test_index","seed","layer_id","bin_id","delta_mean","ratio_mean","atom_count",
             "physical_edge_count","edge_count","delta_edge_sum","ratio_edge_sum","ratio_edge_count","improvement"]
    full=pd.read_csv(out/"CRYSTAL_RADIAL_FEATURES.csv",usecols=columns)
    frame=full.loc[full.layer_id==-1].copy()
    if (len(frame)!=4239*3*BIN_COUNT or frame.duplicated(["seed","test_index","bin_id"]).any()
            or set(frame["seed"])!=set(SEEDS)):
        raise ValueError("Crystal feature coverage/grid mismatch")
    bins,paired=summary(frame,rng)
    write_rows(out/"RADIAL_DISTANCE_BINS.csv",bins)
    write_rows(out/"RADIAL_SEED_CONSISTENCY.csv",paired)
    write_rows(out/"RADIAL_ERROR_ASSOCIATION.csv",association(frame,rng))
    make_figure(out,bins)
    populated=sum(r["crystal_count"]>0 for r in bins if r["seed"]=="three_seed_mean" and r["response"]=="delta")
    with (out/"MECHANISM_01_REPORT.md").open("x",encoding="utf-8") as f:
        f.write(f"""# DR-CMS radial distance response

The extraction covers {audit['observed_materials']:,} MP FE crystals, training seeds 123, 42 and 2025, and five GeometryConv layers. Captured {audit['observed_edges']:,} directed geometry rows and {audit['residual_rows']:,} layer/seed correction rows. {populated} of {BIN_COUNT} pre-specified bins contain eligible directed physical edges.

[Distance response figure](FIG_RADIAL_RESPONSE.png) and [bin table](RADIAL_DISTANCE_BINS.csv) use equal weight per covered crystal. Edge-weighted values are supplied as a separate column. Response is the mean of the five per-layer edge norms before averaging edges in a bin. Bin coverage uses all 4,239 materials. See the extraction audit and the parent data dictionary for edge eligibility and controls.

[Cross-seed consistency](RADIAL_SEED_CONSISTENCY.csv) uses shared materials and reports rank agreement and absolute response differences. [Error association](RADIAL_ERROR_ASSOCIATION.csv) uses the frozen paired error improvement. It includes rank associations, rank adjustment for atom/physical edge counts, and fixed response tertiles within each seed and bin. Bootstrap percentile intervals use {BOOTSTRAPS} material draws with all seed rows kept together. The interval conditions on these three trained seeds. The associations are exploratory. They establish neither a causal change in predictions nor an uncertainty interval for a population of training seeds.

The stage-0 exact structural overlaps are retained. No Test prediction artifacts or metrics were recomputed. Layer-labelled values are available for a future separately authorized analysis.
""")
