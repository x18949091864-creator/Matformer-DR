"""Explicit full CPU preparation/audit; does not import or run models."""
import argparse,json,zipfile,gzip,time,signal,os,shutil,traceback,math
from pathlib import Path
from .runtime import *
from .data import ARCHIVE,ARCHIVE_SHA,POLICY,selection,inspect

def produce(out):
    torch=bootstrap(cpu_only=True)
    import numpy as np
    from jarvis.core.atoms import Atoms
    from matformer.graphs import PygStructureDataset
    from ppaic_s1_pilot.provenance import trace_graph,GRAPH_ARGS
    require(digest(ARCHIVE)==ARCHIVE_SHA,'Original archive SHA differs')
    source=verify_builder();write_json(out/'source_record.json',source)
    with zipfile.ZipFile(ARCHIVE) as z:
        members=[n for n in z.namelist() if n.endswith('.json')];require(len(members)==1,'Unexpected raw archive')
        with z.open(members[0]) as f:rows=json.load(f)
    chosen,s=selection(rows,read_json(BASE/'ids_train_val_test.json'))
    # Only training/validation targets are accessed. Test contents are never used.
    for k in ('train','validation'):
        require(all(isinstance(rows[i]['formation_energy_peratom'],(int,float)) and math.isfinite(rows[i]['formation_energy_peratom']) for i in chosen[k]),'Invalid selected target; no backfill')
    y=np.asarray([rows[i]['formation_energy_peratom'] for i in chosen['train']],dtype=float)
    norm=dict(mean=float(y.mean()),std=float(y.std(ddof=0)),ddof=0)
    s.update(normalization=norm,archive_path=str(ARCHIVE),archive_sha256=ARCHIVE_SHA,graph_args=GRAPH_ARGS,
             feature_policy='cgcnn92_displacement3_origin_trace_only; explicit d/a unused by A0/dense radial',
             original_config_sha256=digest(BASE/'config.json'),original_split_sha256=digest(BASE/'ids_train_val_test.json'))
    write_json(out/'split_manifest.json',s)
    lookup=PygStructureDataset._get_attribute_lookup('cgcnn')
    start=time.monotonic();counts={'train':0,'validation':0};edges=0;maximum=0
    def alarm(sig,frame):raise RuntimeError('Full graph exceeded 60s; no skip/backfill')
    old=signal.signal(signal.SIGALRM,alarm)
    try:
        with gzip.open(out/'graphs.jsonl.gz','xt',compresslevel=3) as cache,gzip.open(out/'provenance.jsonl.gz','xt',compresslevel=3) as traces:
            for k in ('train','validation'):
                for raw_pos in chosen[k]:
                    require(time.monotonic()-start<=7200,'Full preparation exceeds 2h bound')
                    require(shutil.disk_usage(out).free>=2*1024**3,'Home reserve below 2 GiB')
                    row=rows[raw_pos];signal.alarm(60);g,t=trace_graph(Atoms.from_dict(row['atoms']));signal.alarm(0)
                    require(t['row_exact_replay'],'Builder replay mismatch')
                    edges+=g.num_edges;maximum=max(maximum,g.num_edges);require(edges<=30000000,'Full edge safety bound exceeded')
                    z=g.x.to(torch.int64).reshape(-1);x=torch.tensor(lookup[z.numpy()],dtype=torch.float32)
                    label=row['formation_energy_peratom']
                    record=dict(partition=k,jid=row['jid'],raw_pos=raw_pos,x=x.tolist(),edge_index=g.edge_index.tolist(),
                                edge_attr=g.edge_attr.tolist(),origin=g.pilot_origin.tolist(),raw_label=label,
                                label=float((torch.tensor(label,dtype=torch.float32)-norm['mean'])/norm['std']))
                    cache.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
                    traces.write(json.dumps(dict(partition=k,jid=row['jid'],raw_pos=raw_pos,trace=t,edges=g.num_edges),separators=(',',':'))+'\n')
                    counts[k]+=1
                    if sum(counts.values())%1000==0:print(json.dumps(dict(counts=counts,edges=edges,seconds=time.monotonic()-start)),flush=True)
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,old)
    require(counts=={'train':44578,'validation':5572} and source==verify_builder() and digest(ARCHIVE)==ARCHIVE_SHA,'Preparation identity/counts changed')
    names=('graphs.jsonl.gz','provenance.jsonl.gz','split_manifest.json','source_record.json')
    write_json(out/'prepared.json',dict(status='PASS_ORIGINAL_CACHE',selection_policy=POLICY,train=44578,validation=5572,
        graph_cache_sha256=digest(out/'graphs.jsonl.gz'),split_sha256=digest(out/'split_manifest.json'),
        config=read_json(BASE/'config.json'),files={n:digest(out/n) for n in names},edges=edges,max_edges=maximum,
        prepare_seconds=time.monotonic()-start,no_test_targets=True))
    print('COMPLETE FULL CACHE '+str(out),flush=True)

def audit(directory,out):
    torch=bootstrap(cpu_only=True)
    from .data import load_prepared
    import numpy as np
    p=Path(directory).resolve();m,s=inspect(p)
    require(digest(ARCHIVE)==ARCHIVE_SHA,'Raw archive changed')
    with zipfile.ZipFile(ARCHIVE) as z:
        names=[n for n in z.namelist() if n.endswith('.json')]
        with z.open(names[0]) as f:rows=json.load(f)
    chosen,expected=selection(rows,read_json(BASE/'ids_train_val_test.json'))
    for k in ('train','validation','test'):require(s[k+'_jids']==expected[k+'_jids'],'Split changed')
    n={'train':0,'validation':0};edges=0
    # Independently stream ALL rows and ALL trace entries; no new graph construction.
    with gzip.open(p/'graphs.jsonl.gz','rt') as f,gzip.open(p/'provenance.jsonl.gz','rt') as tf:
        for line in f:
            v=json.loads(line);t=json.loads(next(tf));k=v['partition'];i=n[k];pos=chosen[k][i]
            require(v['raw_pos']==pos and v['jid']==rows[pos]['jid'] and v['raw_label']==rows[pos]['formation_energy_peratom'],'Cache/source row mismatch')
            require(t['jid']==v['jid'] and t['raw_pos']==pos and t['trace']['row_exact_replay'],'Row provenance failed')
            ei=torch.tensor(v['edge_index']);ea=torch.tensor(v['edge_attr']);origin=torch.tensor(v['origin'])
            require(ea.shape==(ei.shape[1],3) and t['edges']==len(ea) and origin.shape==(len(ea),),'Graph shape mismatch')
            require(torch.isfinite(ea).all() and ((origin>=1)&(origin<=3)).all(),'Invalid edges/origins')
            n[k]+=1;edges+=len(ea)
        require(next(tf,None) is None,'Extra provenance rows')
    require(n=={'train':44578,'validation':5572},'Missing/extra full rows')
    # Full loader contract and train-only normalization, retaining only CPU smoke tensors.
    split,meta,norm=load_prepared(p,subset=True)
    write_json(out/'full_cache_audit.json',dict(status='PASS_ORIGINAL_CACHE_AUDIT',prepared_dir=str(p),builder_record=verify_builder(),
        files={n:digest(p/n) for n in ('prepared.json','graphs.jsonl.gz','split_manifest.json','source_record.json','provenance.jsonl.gz')},
        counts=n,edges=edges,train_only_normalization=True,normalization=norm,origin_row_exact_replay_all=True,
        no_test_targets=True,no_graph_reconstruction_in_audit=True,smoke_counts={k:len(v) for k,v in split.items()}))
    print('PASS FULL CACHE AUDIT '+str(out),flush=True)


def main():
    parser=argparse.ArgumentParser(description='Produce and independently audit original positional cache; CPU only')
    parser.add_argument('--output-dir',required=True);parser.add_argument('--cpu-report',required=True)
    parser.add_argument('--user-authorized-prepare',action='store_true');a=parser.parse_args()
    require(a.user_authorized_prepare,'Explicit preparation authorization required')
    report=validate_full_cpu_report(a.cpu_report);record=verify_sources()
    require(shutil.disk_usage(HOME).free>=2*1024**3+768*1024**2,'Need 2 GiB reserve plus original-cache budget')
    out=new_output(a.output_dir);require(out.name.startswith('prepared_original_'),'Use prepared_original_ prefix')
    install_io_guard(out)
    try:
        with (out/'run.log').open('x',buffering=1) as log:
            from contextlib import redirect_stdout,redirect_stderr
            with redirect_stdout(log),redirect_stderr(log):
                produce(out)
                ap=out/'audit';ap.mkdir();audit(out,ap)
                write_json(out/'release_protocol.json',dict(status='ORIGINAL_PROTOCOL_CACHE_READY',source_record=record,
                    seed=123,epochs=500,arm='A2-Dense-Radial-Control',train=44578,validation=5572,test_identifiers=5572,
                    no_deduplication=True,start_epoch=1,old_checkpoints_forbidden=True,
                    cpu_report=str(Path(a.cpu_report).resolve()),cpu_report_sha256=digest(a.cpu_report),
                    prepared_dir=str(out),prepared_audit_sha256=digest(ap/'full_cache_audit.json'),
                    safety_reserve_bytes=2*1024**3,additional_training_budget_bytes=1024**3))
    except BaseException:write_json(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    print('ORIGINAL CACHE/AUDIT READY '+str(out))
if __name__=='__main__':main()
