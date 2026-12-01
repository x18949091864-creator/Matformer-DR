"""Independent FE final500 protocol. No execution on import."""
import argparse,csv,gzip,hashlib,json,math,os,pathlib,subprocess,sys,time,traceback
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))

OUTPUT_ROOT=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/dr_radial_shuffle_fe_runs'))
def output_path(value):
    p=pathlib.Path(value)
    if not p.is_absolute() or p.resolve()!=p or OUTPUT_ROOT not in p.parents:
        raise RuntimeError('Output must be absolute and confined to fixed Home output root: '+str(p))
    return p
def batch_path(value):
    import re
    p=output_path(value)
    if p.parent!=OUTPUT_ROOT or not re.fullmatch(r'batch_[0-9]{8}_[0-9]{6}_[0-9]{6}',p.name):
        raise RuntimeError('Expected a new timestamp batch directly under output root')
    return p
def runtime_paths(out):
    r=out/'runtime'
    return {k:str(r/v) for k,v in {
        'TMPDIR':'tmp','TMP':'tmp','TEMP':'tmp','JOBLIB_TEMP_FOLDER':'tmp',
        'XDG_CACHE_HOME':'xdg_cache','XDG_CONFIG_HOME':'xdg_config','XDG_DATA_HOME':'xdg_data',
        'MPLCONFIGDIR':'matplotlib','TORCH_HOME':'torch','TORCH_EXTENSIONS_DIR':'torch_extensions',
        'TRITON_CACHE_DIR':'triton','NUMBA_CACHE_DIR':'numba','CUDA_CACHE_PATH':'cuda_cache',
        'HF_HOME':'huggingface','PYTHONPYCACHEPREFIX':'pycache','PIP_CACHE_DIR':'pip'}.items()}
def configure_runtime_paths(out):
    for k,v in runtime_paths(out).items():
        output_path(v).mkdir(mode=0o700,parents=True,exist_ok=True)
        os.environ[k]=v
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    import tempfile
    tempfile.tempdir=os.environ['TMPDIR']
    os.chdir(out)
def print_paths(batch):
    print('Batch output: '+str(batch))
    print('Batch log: '+str(batch/'batch.console.log'))
    print('Summary: '+str(batch/'DR_RadialShuffle_FE_summary.csv'))
    print('Summary temporary: '+str(batch/'DR_RadialShuffle_FE_summary.csv.tmp'))
    print('Aggregate: '+str(batch/'AGGREGATE.json'))
    print('Final output audit: '+str(batch/'FINAL_OUTPUT_AUDIT.json'))
    for seed in (42,123,3407):
        out=batch/f'seed_{seed}'
        print(f'Seed{seed} output: {out}')
        for label,name in [('Checkpoint','final_epoch500.pt'),('Log','console.log'),('Training/Validation metrics','training.jsonl'),('Config','config.json'),('Split and material IDs','split_ids.json'),('Shuffle config','shuffle_config.json'),('Test predictions/ground truth/material IDs','test_predictions.csv'),('Test metrics','test_metrics.json'),('Completion','COMPLETE.json')]:
            print(f'  {label}: {out/name}')
        print('  Runtime temporary/cache paths: '+json.dumps(runtime_paths(out),sort_keys=True))
    print('DRY RUN: no mkdir, training, checkpoint load or GPU calls')

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,j):
 with output_path(p).open('x') as f:json.dump(j,f,indent=2,allow_nan=False)
def verify():
 m=read(HERE/'SOURCE_MANIFEST.json')
 for p,h in m['files'].items():
  if sha(p)!=h:raise RuntimeError('Source/reference changed: '+p)
 return sha(HERE/'SOURCE_MANIFEST.json')
def graph(v,T):
 from torch_geometric.data import Data
 e=len(v['edge_attr'])
 return Data(x=T.tensor(v['x'],dtype=T.float32),edge_index=T.tensor(v['edge_index'],dtype=T.long),edge_attr=T.tensor(v['edge_attr'],dtype=T.float32),pilot_geo=T.zeros(e,1),pilot_gate=T.zeros(e),pilot_physical=T.tensor(v['origin'])==1,shuffle_id=T.tensor([v['raw_pos']],dtype=T.long))
def setup_cpu():
 os.environ['CUDA_VISIBLE_DEVICES']='-1'
 from ppaic_s1_pilot.runtime import bootstrap
 return bootstrap(cpu_only=True)
def batch(items,T,device):
 from torch_geometric.data import Batch
 return Batch.from_data_list([v[0] for v in items]).to(device),T.tensor([v[1] for v in items],dtype=T.float32,device=device)
def evaluate(m,items,norm,T,device,limit=None):
 m.eval();n=0;absolute=0.;square=0.;rows=[]
 pending=[]
 def consume(items):
  nonlocal n,absolute,square
  g,y=batch(items,T,device)
  with T.no_grad():p=m(g).reshape(-1)
  if not T.isfinite(p).all():raise RuntimeError('Nonfinite evaluation')
  pred=p.double()*norm['std']+norm['mean']
  target=T.tensor([v[3] for v in items],dtype=T.float64,device=device)
  absolute+=(p-y).abs().sum().item()*norm['std'];square+=(pred-target).square().sum().item();n+=len(items)
  for v,z in zip(items,pred.cpu().tolist()):rows.append(dict(raw_pos=int(v[0].shuffle_id.item()),jid=v[2],target=v[3],prediction=z,absolute_error=abs(z-v[3])))
 for item in items:
  pending.append(item)
  if len(pending)==64:
   consume(pending);pending=[]
 if pending:consume(pending)
 errors=[v['prediction']-v['target'] for v in rows]
 return rows,dict(count=n,mae=sum(map(abs,errors))/n,rmse=math.sqrt(sum(e*e for e in errors)/n),normalized_float32_mae=absolute/n,unit='eV/atom')
def test_stream(norm,T):
 import zipfile
 from ppaic_s1_full.original_protocol.data import ARCHIVE,ARCHIVE_SHA,selection
 from ppaic_s1_pilot.runtime import BASE
 from ppaic_s1_pilot.provenance import trace_graph
 from matformer.graphs import PygStructureDataset
 from jarvis.core.atoms import Atoms
 if sha(ARCHIVE)!=ARCHIVE_SHA:raise RuntimeError('Archive changed')
 with zipfile.ZipFile(ARCHIVE) as z:
  names=[n for n in z.namelist() if n.endswith('.json')]
  if len(names)!=1:raise RuntimeError('Archive layout')
  raw=json.loads(z.read(names[0]))
 positions,_=selection(raw,read(BASE/'ids_train_val_test.json'))
 lookup=PygStructureDataset._get_attribute_lookup('cgcnn')
 for pos in positions['test']:
  r=raw[pos];g,trace=trace_graph(Atoms.from_dict(r['atoms']))
  if not trace['row_exact_replay']:raise RuntimeError('Graph provenance mismatch')
  zz=g.x.to(T.int64).reshape(-1)
  v=dict(x=lookup[zz.numpy()].tolist(),edge_index=g.edge_index.tolist(),edge_attr=g.edge_attr.tolist(),origin=g.pilot_origin.tolist(),raw_pos=pos)
  y=float(r['formation_energy_peratom']);yn=float((T.tensor(y,dtype=T.float32)-norm['mean'])/norm['std'])
  yield graph(v,T),yn,r['jid'],y
def train(a):
 c=read(HERE/f'seed_{a.seed}.json');protocol_sha=verify()
 receipt=read(HERE/'CPU_ACCEPTANCE.json')
 if receipt['status']!='PASS' or [v['seed'] for v in receipt['results']]!=[42,123,3407]:raise RuntimeError('CPU acceptance incomplete')
 for path,h in receipt['tested_files'].items():
  if sha(path)!=h:raise RuntimeError('CPU-tested model/dependency changed: '+path)
 if not a.run or not sys.stdin.isatty():raise RuntimeError('Manual interactive --run required')
 if input('Type RUN DR RADIALSHUFFLE FE: ')!='RUN DR RADIALSHUFFLE FE':raise RuntimeError('Incorrect phrase')
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='1' or os.environ.get('CUDA_DEVICE_ORDER')!='PCI_BUS_ID':raise RuntimeError('Physical GPU1 only')
 import fcntl
 lock=open(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/.dr_multiseed_gpu1.lock'),'r')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 mapping=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=index,uuid','--format=csv,noheader'],text=True).strip()
 if mapping.replace(' ','')!=__import__('os').environ['MATFORMER_GPU_INDEX'] + ',' + __import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid():raise RuntimeError('GPU UUID mismatch')
 busy=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
 if busy:raise RuntimeError('GPU1 occupied')
 batch_dir=batch_path(a.batch_dir)
 if not batch_dir.is_dir():raise RuntimeError('Batch must be exclusively created by manual launcher')
 out=output_path(batch_dir/f'seed_{a.seed}')
 if out.is_symlink():raise RuntimeError('Symlink seed output refused')
 out.mkdir(parents=False,exist_ok=False)
 configure_runtime_paths(out)
 from ppaic_s1_pilot.runtime import bootstrap,cpu_seed
 T=bootstrap(cpu_only=False)
 if not T.cuda.is_available() or T.cuda.device_count()!=1:raise RuntimeError('Exactly one visible GPU required')
 from ppaic_s1_full.original_protocol.data import load_prepared
 from model import RadialShuffleDR
 splits,meta,norm=load_prepared(c['cache'],c['cache']+'/audit/full_cache_audit.json')
 sp=read(pathlib.Path(c['cache'])/'split_manifest.json')
 for part in ('train','validation'):
  for item,pos in zip(splits[part],sp[part+'_raw_positions']):item[0].shuffle_id=T.tensor([pos],dtype=T.long)
 cpu_seed(a.seed);m=RadialShuffleDR(meta['config']['model'],a.seed);m.to('cuda:0');T.cuda.manual_seed_all(a.seed)
 decay=[];nodecay=[]
 for n,p in m.named_parameters():(nodecay if any(k in n for k in ('bias','bn','norm')) else decay).append(p)
 opt=T.optim.AdamW([{'params':decay},{'params':nodecay,'weight_decay':0}],lr=.001,weight_decay=1e-5)
 scheduler=T.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,epochs=500,steps_per_epoch=696,pct_start=.3)
 generator=T.Generator(device='cpu').manual_seed(a.seed);criterion=T.nn.MSELoss()
 c.update(source_manifest_sha256=protocol_sha,gpu_mapping=mapping,normalization=norm,parameters=sum(p.numel() for p in m.parameters()),effective_workers=0,evaluation_selection='FINAL_EPOCH500_NEW_PROTOCOL',resume_supported=False)
 c.update(batch_dir=str(batch_dir),output_dir=str(out),runtime_paths=runtime_paths(out))
 write(out/'config.json',c);write(out/'split_ids.json',sp);write(out/'shuffle_config.json',c['shuffle'])
 steps=0
 with (out/'training.jsonl').open('x',buffering=1) as log:
  for epoch in range(1,501):
   m.train();order=T.randperm(len(splits['train']),generator=generator).tolist();loss_sum=0.
   for start in range(0,696*64,64):
    items=[splits['train'][i] for i in order[start:start+64]];g,y=batch(items,T,'cuda:0');opt.zero_grad(set_to_none=True)
    pred=m(g).reshape(-1);loss=criterion(pred,y)
    if not T.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward()
    if not all(p.grad is None or T.isfinite(p.grad).all() for p in m.parameters()):raise RuntimeError('Nonfinite gradient')
    opt.step();scheduler.step();steps+=1;loss_sum+=loss.item()*64
   _,val=evaluate(m,splits['validation'][:5568],norm,T,'cuda:0')
   row=dict(epoch=epoch,global_step=steps,train_normalized_mse=loss_sum/44544,validation=val,shuffle_order_sha256=hashlib.sha256((json.dumps(order,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest())
   log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
 if steps!=348000:raise RuntimeError('Incomplete schedule')
 final=out/'final_epoch500.pt'
 with final.open('xb') as f:T.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=500,global_step=steps,training_seed=a.seed,protocol=c,shuffle_rng=m.shuffle_rng.get_state(),order_rng=generator.get_state(),torch_cpu_rng=T.get_rng_state()),f)
 # In-memory model is exactly the final training state; no Best reload.
 rows,metric=evaluate(m,test_stream(norm,T),norm,T,'cuda:0')
 if len(rows)!=5572 or len({r['raw_pos'] for r in rows})!=5572 or [r['jid'] for r in rows]!=sp['test_jids']:raise RuntimeError('Incomplete or misordered Test')
 with (out/'test_predictions.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(out/'test_metrics.json',dict(metric,epoch=500,checkpoint=str(final),checkpoint_sha256=sha(final),selection='final500_not_best',predictions_sha256=sha(out/'test_predictions.csv'),validation_used_for_selection=False))
 write(out/'COMPLETE.json',dict(seed=a.seed,epoch=500,global_step=steps,test=metric))
 summarize(batch_dir)
def summarize(batch_dir):
 batch_dir=batch_path(batch_dir)
 import statistics
 rows=[]
 for seed in (42,123,3407):
  f=batch_dir/f'seed_{seed}'/'test_metrics.json'
  if f.exists():
   j=read(f);rows.append(dict(seed=seed,test_mae=j['mae'],test_rmse=j['rmse'],selection=j['selection']))
 # New status files are atomic projections, never historical assets.
 aggregate={}
 if len(rows)==3:
  aggregate=dict(mean_mae=statistics.mean(r['test_mae'] for r in rows),sample_sd_mae=statistics.stdev(r['test_mae'] for r in rows),mean_rmse=statistics.mean(r['test_rmse'] for r in rows))
  rows.append(dict(seed='ALL',selection='final500',**aggregate))
 tmp=output_path(batch_dir/'DR_RadialShuffle_FE_summary.csv.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['seed','test_mae','test_rmse','selection','mean_mae','sample_sd_mae','mean_rmse']);w.writeheader();w.writerows(rows)
 os.replace(tmp,output_path(batch_dir/'DR_RadialShuffle_FE_summary.csv'))
 if aggregate:
  write(batch_dir/'AGGREGATE.json',aggregate)
  entries=[]
  for seed in (42,123,3407):
   out=output_path(batch_dir/f'seed_{seed}')
   entries.append(dict(seed=seed,output_dir=str(out),log=str(out/'console.log'),checkpoint=str(out/'final_epoch500.pt'),checkpoint_sha256=sha(out/'final_epoch500.pt'),predictions=str(out/'test_predictions.csv'),predictions_sha256=sha(out/'test_predictions.csv'),metrics=str(out/'test_metrics.json')))
  write(batch_dir/'FINAL_OUTPUT_AUDIT.json',dict(status='COMPLETE_OUTPUT_PATH_AUDIT',batch_dir=str(batch_dir),output_root=str(OUTPUT_ROOT),seeds=entries,batch_log=str(batch_dir/'batch.console.log'),summary=str(batch_dir/'DR_RadialShuffle_FE_summary.csv'),all_registered_outputs_within_root=True))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(42,123,3407),required=True);parser.add_argument('--run',action='store_true');parser.add_argument('--batch-dir');a=parser.parse_args()
 if not a.batch_dir:
  from datetime import datetime
  from zoneinfo import ZoneInfo
  a.batch_dir=str(OUTPUT_ROOT/('batch_'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')))
 a.batch_dir=str(batch_path(a.batch_dir))
 if a.run:train(a)
 else:print_paths(batch_path(a.batch_dir))
