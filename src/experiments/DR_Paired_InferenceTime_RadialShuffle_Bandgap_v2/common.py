"""Paired v2 configuration and immutable asset gates. No Torch imports."""
import csv,hashlib,importlib.util,json,math,pathlib,sys
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=pathlib.Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot/dr_paired_inference_radial_shuffle_bandgap_v2_runs'))
SEEDS=(42,123,3407);REPS=(1,2,3,4,5);UUID=__import__('matformer_public.paths', fromlist=['gpu_uuid']).gpu_uuid()
PHRASE='RUN DR BANDGAP PAIRED RADIALSHUFFLE V2'
FIELDS=('seed','replicate','material_id','test_row_id','index','jid','raw_pos','target','normalized_target','prediction','normalized_prediction','absolute_error')
def need(ok,message):
 if not ok:raise RuntimeError(message)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def read(path):return json.loads(pathlib.Path(path).read_text())
def safe(path):
 p=pathlib.Path(path);need(p.is_absolute() and p.resolve()==p and OUT in p.parents,'Output outside v2 root: '+str(p));return p
def write(path,value):
 with safe(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
def csvwrite(path,rows,fields=None):
 with safe(path).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def load_module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def identity(rows):return [(int(r.get('test_row_id',r['index'])),r['jid'],int(r['raw_pos']),float(r['target']),float(r['normalized_target'])) for r in rows]
def verify():
 p=read(HERE/'PROTOCOL.json')
 required={'version','p2_dir','dr_code','normal_code_dir','bindings','seeds','replicates','source_sha256','data_files','gpu_uuid','output_root','shared_lock','historical_failure','original_tolerance','historical_reproduction_status','history_policy','test_identity_sha256','shuffle_policy','storage_estimate','preflight_report','expected_environment'}
 need(required<=p.keys(),'CONFIG ERROR missing fields: '+str(sorted(required-p.keys())))
 need(p['version']=='DR_PAIRED_INFERENCE_RADIALSHUFFLE_BANDGAP_V2','Wrong version')
 need(p['seeds']==list(SEEDS) and p['replicates']==list(REPS) and p['gpu_uuid']==UUID and p['output_root']==str(OUT),'Seed/replicate/GPU/output policy changed')
 old=read(pathlib.Path(p['p2_dir'])/'PROTOCOL.json');need(p['bindings']==old['bindings'] and p['dr_code']==old['dr_code'],'Frozen checkpoint/source binding changed')
 need(p['original_tolerance']==old['normal_reproduction_tolerance'] and p['historical_reproduction_status']=='INCONCLUSIVE','Historical tolerance/status changed')
 need(p['shuffle_policy']==old['shuffle_policy'],'Original Shuffle policy changed')
 failure=read(p['historical_failure']);need(failure['status']=='STOP_NOT_REPRODUCED' and failure['tolerance']==p['original_tolerance'],'Original failure record/tolerance not preserved')
 for key in ('p2_dir','dr_code','normal_code_dir'):need(pathlib.Path(p[key]).is_absolute() and pathlib.Path(p[key]).is_dir(),'Invalid code path: '+key)
 need(p['p2_dir']==str(ROOT/'experiments/DR_InferenceTime_RadialShuffle_Bandgap_v1'),'Wrong original Bandgap P2 directory')
 for key in ('shared_lock','preflight_report','historical_failure'):need(pathlib.Path(p[key]).is_absolute() and pathlib.Path(p[key]).is_file(),'Missing path: '+key)
 for path,h in p['source_sha256'].items():need(pathlib.Path(path).is_absolute() and pathlib.Path(path).is_file() and sha(path)==h,'Frozen asset hash mismatch: '+path)
 split=read(old['split_manifest']);reference=None
 for seed in SEEDS:
  b=p['bindings'][str(seed)];need(b['seed']==seed and b['epoch']==300 and sha(b['checkpoint'])==b['checkpoint_sha256'],'Not frozen DR final300')
  need(b['normalization']==split['normalization'],'Normalization differs from frozen shared split')
  rows=read(b['prediction']);need(len(rows)==5572 and len({r['raw_pos'] for r in rows})==len({r['jid'] for r in rows})==5572,'Incomplete/duplicate original Test')
  need([(r['jid'],r['raw_pos']) for r in rows]==list(zip(split['test_jids'],split['test_raw_positions'])),'Original Test order differs')
  current=identity(rows);need(reference is None or current==reference,'Seeds do not share exact original Test/labels/normalization');reference=current
  need(hashlib.sha256(json.dumps(current,separators=(',',':')).encode()).hexdigest()==p['test_identity_sha256'],'Frozen ordered Test identity changed')
 return p
def code_paths(p):sys.path[:0]=[p['dr_code'],str(ROOT)]
def plan(p,batch,seed):
 batch=safe(batch);need(batch.parent==OUT and batch.name.startswith('batch_'),'Invalid batch');need(seed in SEEDS,'Invalid training seed');out=batch/f'seed_{seed}'
 return dict(batch=str(batch),seed=seed,output=str(out),normal=str(out/'normal_predictions.csv'),shuffle=[str(out/f'shuffle_rep{r:02d}_predictions.csv') for r in REPS],checkpoint=p['bindings'][str(seed)]['checkpoint'],log=str(batch/f'seed_{seed}.console.log'))
def bytes_needed(p,remaining=3):
 e=p['storage_estimate'];need(0<=remaining<=3,'Invalid remaining seed count')
 return math.ceil(e['estimated_outputs_bytes']*remaining/3*e['margin_multiplier'])+e['extra_reserve_bytes']
def save_predictions(path,rows,seed,rep):
 result=[]
 for r in rows:
  row=dict(seed=seed,replicate=rep,material_id=r['jid'],test_row_id=r['index'],**r)
  need(all(math.isfinite(float(row[k])) for k in ('prediction','normalized_prediction','target','normalized_target')),'Nonfinite prediction/label')
  result.append({k:row[k] for k in FIELDS})
 csvwrite(path,result,FIELDS)
