"""Identical frozen metric function; complete independent export."""
import csv,math,numpy as np
from .common import *
from .metrics import metric_arrays
def export(out,identity,pred,binding,norm,extra):
 out=within(out);require(not out.exists(),'Existing/partial output refused')
 require(len(identity)==len(pred)>0,'Prediction count mismatch')
 require([x['test_index'] for x in identity]==list(range(len(identity))),'Order mismatch')
 require(len({(x['test_index'],x['material_id']) for x in identity})==len(identity),'Duplicate row identity')
 y=np.asarray([x['normalized_target'] for x in identity],dtype=float);p=np.asarray(pred,dtype=float)
 require(np.isfinite(p).all() and np.isfinite(y).all(),'Nonfinite output')
 m=metric_arrays(y,p,norm['std']);out.mkdir(parents=True)
 records=[]
 for x,pn,yn in zip(identity,p,y):
  records.append(dict(**x,normalized_prediction=float(pn),y_true_log10_GPa=float(yn*norm['std']+norm['mean']),y_pred_log10_GPa=float(pn*norm['std']+norm['mean']),absolute_error=float(abs(yn-pn)*norm['std']),squared_error=float((yn-pn)**2*norm['std']**2),arm=binding['arm'],seed=binding['seed'],checkpoint=binding['checkpoint'],checkpoint_SHA256=binding['checkpoint_SHA256']))
 with (out/'predictions.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 m.update(**binding,normalization=norm,selection='FINAL_EPOCH500')
 m['raw_label_MAE_aux']=float(np.mean([abs(x['raw_label_log10_GPa']-x['y_pred_log10_GPa']) for x in records]))
 write(out/'metrics.json',m)
 write(out/'TEST_MANIFEST.json',dict(**extra,model=binding,selection='FINAL_EPOCH500',identity_SHA256=stable(identity),count=len(identity),shuffle=False,drop_last=False,unit='log10(GPa)',primary_target='Frozen float32 normalized evaluator target, inverse-transformed; original raw64 target separately retained'))
 hashes={q.name:sha(q) for q in out.iterdir()}
 write(out/'TEST_COMPLETE.json',dict(status='TEST_COMPLETE',files=hashes,metrics=m))
 with (out/'SHA256SUMS').open('x') as f:
  for q in sorted(out.iterdir()):
   if q.name!='SHA256SUMS':f.write(sha(q)+'  '+q.name+'\n')
 return records,m

def validate_export(out,binding,identity,norm):
 done=read(out/'TEST_COMPLETE.json')
 for name,h in done['files'].items():require(sha(out/name)==h,'Changed export '+name)
 with (out/'predictions.csv').open() as f:rows=list(csv.DictReader(f))
 require(len(rows)==len(identity)==393,'Export count mismatch')
 for row,x in zip(rows,identity):
  for n in ['normalized_target','normalized_prediction','raw_label_log10_GPa','y_true_log10_GPa','y_pred_log10_GPa','absolute_error','squared_error']:row[n]=float(row[n])
  row['test_index']=int(row['test_index']);row['seed']=int(row['seed'])
  require(row['test_index']==x['test_index'] and row['material_id']==x['material_id'] and row['structure_SHA256']==x['structure_SHA256'],'Export identity differs')
  require(row['normalized_target']==x['normalized_target'] and row['raw_label_log10_GPa']==x['raw_label_log10_GPa'],'Export labels differ')
  require(row['arm']==binding['arm'] and row['seed']==binding['seed'] and row['checkpoint_SHA256']==binding['checkpoint_SHA256'] and row['checkpoint']==binding['checkpoint'],'Export model binding differs')
  ae=abs(row['normalized_prediction']-row['normalized_target'])*norm['std']
  require(math.isfinite(ae) and abs(ae-row['absolute_error'])<1e-12 and abs(ae*ae-row['squared_error'])<1e-12,'Stored errors differ')
 mae=math.fsum(x['absolute_error'] for x in rows)/393
 rmse=math.sqrt(math.fsum(x['squared_error'] for x in rows)/393)
 require(abs(mae-done['metrics']['MAE'])<1e-12 and abs(rmse-done['metrics']['RMSE'])<1e-12,'Independent CSV metrics differ')
 require(done['metrics']['checkpoint_SHA256']==binding['checkpoint_SHA256'] and done['metrics']['count']==393,'Metrics identity differs')
 return rows,done['metrics']
