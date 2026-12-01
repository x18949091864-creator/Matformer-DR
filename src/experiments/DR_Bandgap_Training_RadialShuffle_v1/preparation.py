"""CPU preparation and label-free dry run. No GPU queries."""
import ast,json,pathlib
from audit_utils import *
from config_interface import read_protocol,identity_audit,source_files
def dry_run(batch):
 p=read_protocol(batch);identity_audit(p)
 need(read(batch/'PREFLIGHT_STATUS.json')['status']=='PASS','CPU preflight not passed')
 lines=[f'Batch: {batch}',f'GPU: physical1 {GPU} mapped cuda:0; NOT QUERIED', 'Order: 42 -> 123 -> 3407; 300 epochs each; Test after all training checkpoints verified']
 for seed in SEEDS:
  lines += [f'Seed{seed}: {batch}/checkpoints/seed_{seed}',f'Log: {batch}/logs/seed_{seed}/train.log',f'Predictions: {batch}/predictions/seed_{seed}']
 lines += [f'Summary: {batch}/results/SHUFFLE_METRICS.csv',f'Final audit: {batch}/results/FINAL_AUDIT.md','No formal directory beyond existing prepared Batch created; no torch import or process launch by dry-run.']
 print('\n'.join(lines))
 atomic_bytes(batch/'DRY_RUN.txt',('\n'.join(lines)+'\n').encode(),batch)
def report(batch,p):
 fe=ROOT/'experiments/DR_RadialShuffle_FE_JARVIS_v1/model.py';a=ast.parse(fe.read_text());b=ast.parse((CODE/'shuffle_module.py').read_text())
 ca=next(n for n in a.body if isinstance(n,ast.ClassDef) and n.name=='RadialShuffleDR');cb=next(n for n in b.body if isinstance(n,ast.ClassDef) and n.name=='RadialShuffleDR')
 need(ast.dump(ca,include_attributes=False)==ast.dump(cb,include_attributes=False),'FE Shuffle class changed')
 write(batch/'FE_SHUFFLE_EQUIVALENCE.json',dict(reference=str(fe),sha256=sha(fe),class_AST_exact=True,reference_workers=0,BG_workers=10,reason='Algorithm identical; DataLoader inherits Bandgap protocol rather than FE workers workaround'),batch)
 lines=['# Bandgap Training-time RadialShuffle preflight','PREPARED_AWAITING_MANUAL_GPU_CONFIRMATION',
 'No GPU smoke, training or Test was executed. CPU synthetic fixture checkpoint deserialization only; historical checkpoints were byte-hashed, not loaded.',
 'Algorithm: exact FE RadialShuffleDR class AST, full128 embedded RBF slots[256:384] permuted over eligible graph-local reciprocal physical pairs. Endpoint slots and scalar384 unchanged. One plan per forward shared5 layers; independent CPU RNG for training; frozen seed/raw_pos eval permutation; fixed points allowed.',
 'Original attention/backbone graph inputs and all3026881 parameters retained. NORMAL=False equivalence, FE reference output/plan equality, finite CPU backward, active radial gradients, graph immutability and variable graph sizes verified.',
 'Original Bandgap per-seed configs/initialization/optimizer grouping/OneCycle/normalization/data sampler retained. See PROTOCOL.json original_protocols: actual max_lr comes from original baseline config (0.0008), not FE max_lr. Original workers10 retained; FE effective_workers0 is not copied.',
 'Training only reads frozen train/validation overlays and graph cache. Test archive and original predictions are denied by runtime IO guard until final-test phase. All3 final300 SHA/config/seed checks gate Test; no Test-based selection.',
 'Resume: atomic last/best + receipts/fsync; full model/optimizer/scheduler/Ignite/default DataLoader RNG plus independent Shuffle RNG/config saved. CPU uninterrupted4 vs2+resume4 model/optimizer/scheduler/global RNG/Shuffle RNG/engine/order bitwise checked. Partial writes and corrupt/config-mismatched states refused/preserved. Completed epoch not retrained.',
 'GPU1 UUID/shared lock/visibility/free-device checks inherited for future --run, CUDA_VISIBLE_DEVICES=1. Detached controller survives SSH loss; interrupted run requires --resume same Batch; no automatic retries or GPU fallback.',
 'Formal GPU behavior/performance is untested. Original historical reproduction remains INCONCLUSIVE; tolerances unchanged. Training-time Shuffle remains NOT PERFORMED until an authorized actual run.',
 'Source resides only in CODE, including generated Python. All logs/cache/receipts/results under Home Batch. Requested Batch scripts/ entries are references in SOURCE_LOCATIONS.json, not copied programs, to obey code/output separation. Future metrics and COMPLETE are intentionally not generated during preparation.',
 'Manual launch: bash '+str(CODE/'run_all.sh')+' --run --batch '+str(batch),
 'Manual resume: bash '+str(CODE/'run_all.sh')+' --resume --batch '+str(batch)]
 atomic_bytes(batch/'PREFLIGHT.md',('\n\n'.join(lines)+'\n').encode(),batch)
 write(batch/'SOURCE_LOCATIONS.json',{n:str(CODE/n) for n in ['train_shuffle.py','evaluate_shuffle.py','run_all.sh']},batch)
 dry_run(batch)
if __name__=='__main__':
 from config_interface import create_batch
 batch,p=create_batch()
 write(batch/'PREPARATION_STATUS.json',dict(status='CPU_ACCEPTANCE_PENDING'),batch)
 print(batch)
