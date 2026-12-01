"""Only missing structure/positional-split details; no candidate split generation."""
from pathlib import Path
import sys,json,zipfile,random,hashlib,math,collections
O=Path(sys.argv[1]);R=O.parent
J=Path(__import__('matformer_public.paths', fromlist=['location']).location('lab', 'matformer_env/lib/python3.10/site-packages/jarvis/db/jdft_3d-8-18-2021.json.zip'))
with zipfile.ZipFile(J)as z:a=json.loads(z.read(z.namelist()[0]))
order=list(range(len(a)));random.Random(123).shuffle(order)
fold={'train':order[:44578],'validation':order[-11144:-5572],'test':order[-5572:]}
def valid(x):return isinstance(x,(int,float))and math.isfinite(x)
out={}
for task,key in [('MBJ','mbj_bandgap'),('Ehull','ehull'),('TotalEnergy','optb88vdw_total_energy')]:
 indices=[i for i,x in enumerate(a)if valid(x.get(key))];counts=collections.Counter(a[i]['jid']for i in indices)
 out[task]=dict(target=key,finite_rows=len(indices),unique_JIDs=len(counts),duplicated_JIDs={k:v for k,v in counts.items()if v>1},atom_counts_min=min(len(a[i]['atoms']['elements'])for i in indices),atom_counts_max=max(len(a[i]['atoms']['elements'])for i in indices),nonempty_structures=sum(len(a[i]['atoms']['elements'])>0 for i in indices),actual_frozen_FE_fold_intersections={k:sum(valid(a[i].get(key))for i in ix)for k,ix in fold.items()},hypothetical_80_10_10_floor_counts=[int(.8*len(indices)),int(.1*len(indices)),int(.1*len(indices))],interpretation='Arithmetic feasibility only, no new membership IDs/split/task created. MBJ may use an independent labeled-subset benchmark; OPT normalization/model not reusable as MBJ.')
result=dict(archive_rows=len(a),archive_unique_JIDs=len(set(x['jid']for x in a)),existing_FE_selection_rule='ppaic_s1_full/original_protocol/data.py::selection; Random(123),train[:44578],val[-11144:-5572],test[-5572:]',existing_FE_unused_raw_position=order[44578],why_55722_coverage='Floor counts leave1 of55723 archive rows unused; not an assumed missing target',candidates=out,identity='raw_pos+JID+structure; JID alone is not globally unique',license='No complete local redistribution license binding found for all archive/model derivatives; original code MIT is not a data license',new_split_created=False)
with(O/'MULTITASK_LABEL_STRUCTURE_SUPPLEMENT.json').open('x',encoding='utf-8')as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps(result),flush=True)
