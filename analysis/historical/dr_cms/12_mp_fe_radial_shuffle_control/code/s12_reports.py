"""Stage12 CPU-only report builder; no torch import, no task creation."""
from pathlib import Path
import csv,datetime,hashlib,json,statistics,shutil
O=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1/12_mp_fe_radial_shuffle_control'));R=O.parent
C=Path(__import__('matformer_public.paths', fromlist=['location']).location('src', 'experiments/MP_FE_FiveTask_Batch32_v1'))
BASE=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'mp_fe_five_task_batch32_v1_runs/batch_20261105_182955_857701'))
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def text(name,body):
 with (O/name).open('x',encoding='utf-8')as f:f.write(body.strip()+'\n')
def js(name,obj):text(name,json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
def table(name,rows):
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with (O/name).open('x',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
P=read(O/'TRAINING_PROTOCOL_FREEZE.json');A=read(O/'CPU_PREFLIGHT_ACCEPTANCE.json');H=read(O/'HISTORICAL_PAIRABILITY.json');L=read(O/'CANDIDATE_LABEL_AVAILABILITY.json');S=read(O/'MULTITASK_LABEL_STRUCTURE_SUPPLEMENT.json');G=read(O/'GRAPH_CACHE_REUSE_AUDIT.json');T=read(O/'HISTORICAL_GPU_TIMING_EVIDENCE.json')
assert A['status']=='MP_FE_RADIAL_SHUFFLE_CPU_PREFLIGHT_PASS'
text('CONTROL_PRE_REGISTRATION.md',r'''
# MP FE training-time radial correspondence control — preregistration v1

Registered before any new formal training or Test in Stage12. Decision **B: six new runs**; seeds123,42,2025, each NORMAL and TRAIN_SHUFFLE. This is a new experiment, not a replacement for existing performance or Seed3407 failure evidence. This document, code, input manifests and full protocol are SHA256 sealed. No result-driven alteration or seed replacement.

## Scientific contrast and fixed execution

Both arms use the same A2-Dense-Radial-Control,3,026,881 parameters, five layers/four heads,385→32→512 branch MLP, original physical-edge mask and message addition. Only the direct128-dimensional RBF block entering each extra branch is re-indexed. The normal arm executes the same wrapper with identity indexing. Original backbone geometry and attention receive their original inputs. Later endpoint hidden states may change as a consequence of previous-layer interventions.

Fixed MP FE60000/5000/4239 identity; original Train-only mean−1.652391764517285,std1.0732135634599607; physical/effective batch32,accumulation1,500epochs,1875 AdamW updates/epoch,937500total,lr.001,wd1e-5,MSE,OneCycle pct_start.3,AMPFalse,workers8. No added clipping. Training drop_lastTrue consumes60000; Validation drop_lastTrue consumes4992 of the frozen5000, in original order. Test later uses all4239 without deletion. Original BatchNorm modes remain unchanged. FINAL_EPOCH500 only; best_val may be saved by frozen code but is not the formal test selection.

## Frozen intervention

1. Eligible set: exactly gate>0 physical directed edges from frozen provenance. No neighbor cutoff, graph change or hand-selected bonds. Nonphysical lattice/auxiliary edges retain identity. Unexpected zero-image self-loops stop for investigation; periodic self-image edges with nonzero shift are eligible when the frozen mask says so.
2. Never cross crystal boundaries. Infer integer images from the original graph vectors and source atoms; verify Cartesian reconstruction before use. Canonical key min((i,j,n),(j,i,−n)) plus stable duplicate ordinal pairs inverse edges. Require reciprocal multiplicity agreement.
3. For each crystal, draw one uniform permutation of reciprocal edge pairs; move each pair's RBF together in the correct orientation. Repeated distances, equivalent edges and fixed points are retained. No derangement, rejection redraw, noise, distance sorting, outcome-dependent selection or skipping of awkward crystals.
4. All five layers reuse the same per-crystal mapping in a forward. No additional permutation per head or layer. Local NumPy PCG64 keyed by SHA256(policy,training_seed,phase,epoch_train_only,raw_pos,splitSHA); never consume Python, NumPy global or Torch training RNG.
5. Policy MP_FE_RECIPROCAL_LOCAL_PCG64_V1. Train map changes by epoch and is reproducible within epoch. Validation and future Test use one fixed map per crystal/seed/phase from the identical uniform law, not a searched replicate. Original every20epoch Train evaluation uses its own fixed periodic_train_evaluation phase. Train and evaluation use the same intervention mechanism; the evaluation map is frozen while Train resamples by epoch. NORMAL always applies identity in every phase.
6. Unshufflable one-pair/all-equal-distance crystals, random identity maps and equal-distance swaps remain in the dataset. Report index-change and distance-change separately. Log denominators, no-effective-change count and ordered plan digest every epoch/phase; raw plans reconstruct exactly from registered key. Do not redraw until a desired change fraction occurs.
7. Do not call a change of indices an effective distance change. CPU fixed sample fractions below are diagnostic only; no estimate for all60000 or Test is claimed. Full branch interventions may change optimization and task difficulty; this design does not establish unique causal necessity or remove all confounding.

## Paired initialization and order

Each seed gets one NEW CPU INITIALIZATION.pt containing model parameters/buffers and post-constructor Python/NumPy/Torch RNG. Both arms strictly load it before training. Save SHA256, model config, initial CUDA RNG and software versions. Same source/protocol and RandomSampler/worker settings; intervention uses no global RNG, so intended sample order is identical. Audit order_sha256 every epoch across arms and stop the comparison if unmatched. CPU recovery is bitwise checked; GPU bitwise identity is not promised by warn-only determinism.

The preregistered manual order is123NORMAL→123TRAIN_SHUFFLE→42NORMAL→42TRAIN_SHUFFLE→2025NORMAL→2025TRAIN_SHUFFLE. No automatic queue. Each invocation starts/resumes exactly one arm. Historical last.pt is never an initialization or recovery input for these new runs.

## Outcomes, stopping and future Test

Primary outcome seed-mean ΔMAE=MAE_SHUFFLE−MAE_NORMAL in eV/atom. Secondary ΔRMSE, sample errors and seed consistency. All six runs must finish500epochs with valid receipts before a separately authorized Test phase. No Test implementation is in this entry and no Test labels are used to choose intervention or training settings. See STATISTICAL_ANALYSIS_PLAN.md.

OOM, CUDA/device loss, NaN/Inf, bad shape, nonzero exit, identity/cache/receipt or write error stops the current invocation; no retry, skip, GPU switch, seed change or result-based early stopping. Signal/STOP requests wait for an atomic epoch commit. Hard failures resume only after separate validation from the latest valid committed epoch, discarding uncommitted updates. All failed attempts remain. Two arms can have legitimate stochastic numeric divergence; record it rather than tuning one arm.
''')
rows=['|Seed|Epoch / global step|Checkpoint SHA256|Authenticated initial state|','|---|---|---|---|']
for x in H['historical']:rows.append(f"|{x['seed']}|{x['epoch']} / {x['global_step']}|`{x['checkpoint_sha256']}`|Not found in audited formal namespaces|")
text('HISTORICAL_DR_PAIRABILITY_AUDIT.md','''# Historical DR pairability

All three historical DR final commits remain valid performance evidence. Sources, completion markers, config and receipt bindings were read, not rewritten. This is not a new full500epoch audit of historical models; it uses their validated evidence and rechecks their endpoint identities.

'''+ '\n'.join(rows)+'''

Paths, search namespaces and5/1/2 archived runtime records are in HISTORICAL_PAIRABILITY.json. No contemporaneous full initialization snapshot plus post-initialization RNG binding was found within the corresponding formal checkpoint/task/attempt namespaces. CPU reconstruction with the same integer seed cannot certify what an old process actually loaded or its exact execution trajectory. No claim of global nonexistence is made.

Original versions match at package level (Torch2.2.1+cu121,PyG2.5.2,torch-scatter2.1.2+pt22cu121,Ignite.4.13). Pre-engine environment records differ in output paths, not the frozen mathematical configuration. Exact paired initialization, RNG and order against a new run are NOT_PROVEN.

MP Standard3407 Epoch177 collapse remains FAILED and is not used as a valid baseline or silently replaced. DR3407 is additional descriptive evidence, not a substitute seed in the123/42/2025 paired design. DR2025's safe restart from the committed Epoch7 is historical evidence, not a reusable starting point for these new arms.

Decision: B. Historical DR can be shown in a separate reference column; it is not the strict paired NORMAL arm of the new shuffle experiment.
''')
text('THREE_VS_SIX_RUN_DECISION.md','''# Decision B — six fresh matched runs

A would cost3new Shuffle trainings but requires authenticated historical initial states and sufficient execution pairing. That gate is not met. B creates3new NORMAL and3new TRAIN_SHUFFLE runs with shared per-seed initialization snapshots, unchanged frozen core and explicit RNG/order checks. BLOCKED would apply if model semantics, source identity, CPU recovery or input mapping could not be established; those bounded CPU gates passed.

Six runs×500epochs×1875updates=5,625,000 optimizer updates and180,000,000 training crystal occurrences. They are six model fits, not six independent seeds: there are only three seed pairs. No GPU run or formal Batch has been created in this stage. CPU fixtures and their checkpoints are TEST EVIDENCE ONLY.

Same seed numbers alone were not accepted as strict matching. Initialization snapshots are created only by a future explicitly invoked --prepare-pair; all runs start at Epoch1,global_step0. The original DR final checkpoints stay read-only and never seed a new formal arm.
''')
text('SHUFFLE_TENSOR_SEMANTICS.md',f'''
# Actual tensor intervention

Frozen source `{C.parent.parent}/ppaic_s1_pilot/model.py`: GeometryConv constructor lines13–21, GeometryConv.message lines32–49, Pilot gate selection lines85–87. Actual code concatenates `x[dst],x[src],z[selected],geo[selected]` at line45; MLP and reshape line46, gate multiplication line47, message addition `result.index_add(0,selected,residual)` line49. It does not permute node IDs or the main graph.

For layer l and eligible directed edge e, original extra correction is

`Δm_l,e = g_e reshape_{{4,128}}(W2_l SiLU(W1_l [h_l,dst ; h_l,src ; z_e ; a_e]+b1_l)+b2_l)`.

`z_e∈R^128` is the actual branch RBF embedding of frozen edge_attr distance; `a_e∈R^1` is the zero geo channel for Dense DR; each endpoint is128dim, giving385 total. W1 is32×385,W2 is512×32. The branch adds29,248parameters/layer,146,240total. Under control, only `z_e→z_π(e)` at the Sequential pre-hook. Final effective residual is after gate, before addition to the same-shaped base message. Both tensors are edge×head×128 there. This is NOT masking the backbone RBF, changing attention, or moving edges between crystals.

NORMAL uses an identity plan in the same wrapper. Source tensors x/edge_index/edge_attr/mask and main RBF are preserved. Once lower-layer corrections differ, deeper hidden endpoints and base messages can legitimately diverge; preserving input geometry does not imply all downstream messages are equal.

The final residual Linear is zero-initialized in the frozen constructor. Therefore freshly initialized NORMAL and SHUFFLE predictions are exactly equal even though the128dim branch inputs differ. CPU tests confirm distinct first-step branch-head gradients. Zero initial prediction difference is expected and is not evidence of a broken intervention.

Images are reconstructed by `n=round(v A^−1−(f_dst−f_src))` using original JARVIS Atoms lattice convention, then checked with `(f_dst+n−f_src)A`. Tolerance fixed before testing: max(1e−5Å,16*float32_eps*max_distance). CPU integer shifts agree exactly with frozen trace_graph pilot_image. Reciprocal matching includes nonzero self-images and duplicate ordinals; failed multiplicity or unexpected zero-image physical self-loop raises, never silently filters.

Policy and hook are in `code/s12_shuffle.py`; runtime adapter `code/s12_adapter.py` changes neither frozen class definitions nor optimizer/backward/update loop. All five layers are intercepted at the real385dim MLP input; original train.run is reused. The extra input distribution and optimization problem do change, so a future difference supports correct-correspondence usefulness under this registered control, not a complete causal proof or removal of all capacity explanations.
''')
sample_rows=['|Train material / raw_pos|Atoms|All directed edges|Eligible physical edges|Max reconstruction error Å|','|---|---|---|---|---|']
for x in A['sample']:sample_rows.append(f"|{x['id']} / {x['raw_pos']}|{x['nodes']}|{x['edges']}|{x['physical']}|{x['cartesian_max_error']:.4g}|")
fractions=[]
for x in A['initializations']:
 n=sum(t['physical_edges']for t in x['distance_plan']);changed=sum(t['distance_changed_edges']for t in x['distance_plan']);idx=sum(t['index_changed_edges']for t in x['distance_plan']);fractions.append(f"Seed{x['seed']}: changed distance {changed}/{n}={changed/n:.4%}; changed index {idx}/{n}; all five layers use identical mapping; identity-hook prediction max difference0.")
text('CPU_PREFLIGHT_REPORT.md','''# MP_FE_RADIAL_SHUFFLE_CPU_PREFLIGHT_PASS

Scope: CPU only; CUDA not initialized or queried, no formal GPU training/Test/Validation. Four real frozen Train structures selected by position and≤32atoms before new forward, not by prediction outcome. For physical32 tests these4 are repeated8times. Recovery fixture has128occurrences/four batches×four bounded epochs; its evaluator uses Train fixtures, not formal Validation or Test. Do not describe it as a completed formal epoch or500epoch training.

'''+ '\n'.join(sample_rows)+'\n\n'+ '\n\n'.join(fractions)+'''

Checks passed: exact original edge/mask/image agreement; finite actual five-layer branch tensors; same3,026,881parameters for both arms; matching parameter/buffer initialization and post-constructor RNG for all3seeds; main x,edge_index,edge_attr and physical mask unchanged; local shuffle RNG leaves global Python/NumPy/Torch states untouched; reciprocal periodic/duplicate and one-pair synthetic cases; eval identity-hook prediction invariance; distinct branch inputs with finite physical32 single-step backward and AdamW/OneCycle updates. NORMAL/SHUFFLE initial loss both1.4655482769012451 due to zero branch output initialization; finite gradient norms .0970009863/.0966180786 and different head-gradient hashes. Scheduler test uses original total937500steps, advances once for one optimizer step; no accumulation.

Strict recovery used the real frozen train.run/checkpoint/engine functions and8workers. Continuous4epochs/16updates versus pause afterEpoch2/8updates and resumeEpoch3 to4/16: model,AdamW,OneCycle,Python/NumPy/Torch RNG,DataLoader generator and engine_seed bitwise equal; all four order SHA256 values equal. Checkpoint bytes need not hash equal because serialization/commit metadata differ; tensor and state contents were compared directly and each file has a valid original receipt. See successful CPU_RESULT.json bound by CPU_ATTEMPT_BINDING_v3.json and CPU_PREFLIGHT_ACCEPTANCE.json.

Failed attempts are retained. Attempt1 stopped on a NumPy-array equality helper bug before training. Attempt2 exposed an actual adapter defect: a proxy iterable was not isinstance(DataLoader), causing Ignite DeterministicEngine recovery to use a fallback sampler seed and repeat Epoch1 order at resumedEpoch3. The frozen core was NOT edited. The active adapter now subclasses DataLoader, preserving constructor arguments, RandomSampler, ReproducibleBatchSampler and original settings. Attempt3 reran actual recovery and passed. Archived proxy and both STOP_REPORTs remain. This is why the acceptance binds code hashes rather than copying a historical PASS.

Limitations: four small structures and bounded CPU recovery do not establish all60000graphs, GPU memory, speed, CUDA recovery bitwise identity or successful500epoch execution. Future GPU start still checks target UUID/lock/environment. No smoke/performance test was performed or silently authorized.
''')
text('STATISTICAL_ANALYSIS_PLAN.md',r'''
# Preregistered statistics

Primary comparison is fresh TRAIN_SHUFFLE versus its own fresh NORMAL within each training seed. Historical DR and Standard results are reference evidence, never mixed into this paired denominator. Frozen final checkpoint only, no validation-selected substitute. Test requires later separate authorization after all six successful500epoch commits.

For crystal i,seed s: d_si=|y_i−ŷ_shuffle,si|−|y_i−ŷ_normal,si|. Positive means shuffle worse. Primary effect = equal-seed mean ΔMAE, secondary equal-seed ΔRMSE; report each arm/seed MAE,RMSE,eV/atom,absolute and relative changes, sample SD(ddof1),range and3seed direction count. Relative denominator is matching NORMAL metric, not historical DR. Report per-material win/tie/loss with exact float64 tie; numerical near-ties may additionally be disclosed at a fixed1e−12eV/atom threshold, never replacing exact classification or changing prediction tolerances.

Material bootstrap: first verify4239frozen identities/structure mapping and common targets/order. Cluster by exact structure SHA256 (grouping duplicate materials if found), retain every seed/arm record of a sampled cluster. Resample clusters with replacement10,000times, PCG64 seed12012026, percentile95%intervals. Use the original material-weighted metric within each replicate; do not convert to equal-cluster weighting without labeling it a sensitivity analysis. Recompute MAE and RMSE from full sampled rows, not bootstrap precomputed seed means for RMSE. Aggregate seeds equally. The CI is conditional on these trained models/material population; it is not three-seed population significance or a claim that12717rows are independent materials. No seed-level precise p-value is warranted from3seeds.

Keep known3Train/Test exact overlap structures in the official fixed4239benchmark and disclose. Predefined sensitivity excludes those3by frozen Stage0 identity, without changing the primary benchmark. Also report mean-effect contribution and effects after removing top1%materials ranked by absolute paired error difference; label postmetric influence analysis descriptive, not an alternative performance headline. All subsets chosen by fixed rules, no outcome-guided threshold search.

All six terminal states, failures and no-improvement/mixed-direction results are retained. No seed replacement, additional replicates until significance, best-of-many shuffle evaluation or result-driven stopping. Report collapsed/failed arm as failure; do not replace with its best checkpoint and call Final500. If arms' per-epoch order hashes, initialization or protocol fail matching, primary strict inference is INCONCLUSIVE until independently resolved.

Correct-correspondence benefit, if observed, concerns this within-crystal reciprocal-pair intervention. Train-time optimization difficulty, repeated/equivalent distances and backbone geometry remain interpretive limits. No intervention effect does not prove geometry irrelevant. Mechanism collection is neither automatic nor a prerequisite to honestly reporting a negative training control.
''')
text('GPU_RESOURCE_AND_STOP_RULES.md',f'''
# Future resource and stopping rules — GPU NOT RUN

Target only UUID `{P['GPU_UUID']}` mapped to cuda:0. Shared flock `{P['shared_lock']}`. Future entry performs UUID-only device/process boundary before and after ONE arm. No global periodic nvidia-smi, no GPU0 requirement, automatic queue, retry, switch or batch reduction. No formal directories or background tasks created here. GPU behavior of this new entry remains untested in this CPU-only stage.

Original pre-engine settings: matmul TF32False,cudnn TF32True,benchmarkFalse,cudnn enabledTrue,deterministicFalse,deterministic algorithms initiallyFalse,CUBLAS_WORKSPACE_CONFIG unset. Frozen Ignite DeterministicEngine enables deterministic_algorithms(True,warn_only=True) at GPU STARTED. This is retained, not silently changed to strict determinism or a promise of bitwise GPU repeatability. Verify initial CUDA RNG and package versions across paired arms before model execution.

Observed current free space: {G['free_bytes_now']:,}bytes={G['free_bytes_now']/2**30:.2f}GiB at cache audit. Measured CPU complete checkpoint{G['checkpoint_last_bytes']:,}bytes and paired init{G['paired_initial_state_bytes']:,}bytes; actual historical DR finals about35.9MB. Per seed initialization+2arm setup currently copies Train/Validation overlays and registry/index into three separate new directories. Across3seeds nine copies of measured Train/Val bytes{G['data_train_val_bytes']:,} give about{9*G['data_train_val_bytes']/2**30:.2f}GiB, plus source registry/index,3init states and12last/best projections roughly.4GiB, logs/receipts/audit summaries. Conservative retained working allocation3GiB plus2GiB reserve is a planning budget, not a measured full-run bound; recheck actual directory sizes before future authorization. No arbitrary60GiB gate. Automatic preparation checks actual input/checkpoint reserve; no training permitted if free storage is inadequate.

Immutable graph caches: all60000Train and consumed4992Validation graphs exist; only the exact validation tail indices4992–4999 lack cache, consistent with frozen drop_lastTrue. They are not silently omitted by a new policy. ENTRY --check revalidates consumed graph existence. Frozen loader verifies graph source/record payload SHA on read; no cache tensors are edited. Metadata additions exist in process memory. No duplicate full65000graph cache is planned. A missing/changed consumed graph blocks, rather than silently requiring a large rebuild.

At each epoch, original fsync atomic checkpoint receipt then last.pt projection and optional best_val.pt projection; full model,AdamW,OneCycle,RNG,engine,DataLoader and history stored. This is NOT retention of500full weight files: receipts/history persist, last/best move only within the new arm output. IO written over500epochs exceeds retained disk footprint.

Manual SIGTERM/SIGINT or armBatch/STOP requests checkpoint-boundary termination, after atomic commit; do not kill during writes. Hard CUDA/OOM/nonfinite/shape/process/write failure produces nonzero exit and STOP_REPORT if writable, no automatic restart. Keep all attempt logs and latest valid commit; uncommitted partial-epoch updates are discarded on explicitly authorized --resume. No formal Test or next-task execution exists in this entry.
''')
text('MP_EP_NECESSITY_REVIEW.md',r'''
# MP_EP_NECESSITY_REVIEW_COMPLETE

Recommendation **OPTIONAL, not a prerequisite to this paper's restricted claim**. The highest-value MP addition is the registered matched six-run same-architecture shuffle control, not another allocated-parameter EP comparison.

JARVIS EP,Mask,training Shuffle and paired inference Shuffle are useful complementary evidence. EP tests an endpoint-product alternative with equal allocated parameter count; it does not establish equal active capacity or expressive power. Mask removes direct branch RBF but retains the residual MLP and geometry-bearing backbone, so compensation is possible. Train Shuffle changes learned correspondence; inference Shuffle diagnoses reliance under distribution shift and is not a retrained control. These answer different questions, not interchangeable confirmations.

FE EP/Mask comparisons use Best Validation selected independently per model; the new Standard/DR headline uses Final500. Those rows cannot be pooled as one uniformly Final500 ablation. FE train Shuffle is Final500 but actual workers0 versus original10, with historical initialization/RNG matching not established. BG Final300 saved-result control pairings remain usable with stated scientific limits, while the Standard BG headline retains CONDITIONAL original checkpoint-to-export provenance. Stage08 repairs new FE baseline evidence only, not every historical ablation.

The new MP control holds architecture, allocated parameters, extra path, initialization, input identity, mask, addition point and training rules fixed, directly testing correct local radial correspondence conditional on its permutation law. It is the most direct proposed test of that information. Training difficulty, input correlations and optimization changes remain, so it does not remove every causal confound or prove extra capacity irrelevant in all architectures.

No identified confound can presently be eliminated ONLY by an MP EP model. MP EP would instead test transfer of this particular endpoint-product alternative and broaden architectural triangulation. It would add at least3new500epoch fits and likely a matched-normal design if stronger pairing is demanded, not a free proof. Add it if a precise endpoint-only superiority claim becomes central or reviewers request it, and preregister source/init/test selection; do not assert JARVIS alone settles MP capacity.

Permitted wording after a positive matched MP result: “Within the registered equal-architecture DR control, replacing edge-corresponding radial branch inputs with reciprocal within-crystal permutations changed Final500 performance; JARVIS controls provide complementary, protocol-qualified evidence.” Do not claim unique causal origin, universal necessity, complete removal of capacity confounding or SOTA. If no difference or mixed seeds occurs, report that this control did not consistently establish the proposed reliance and revise the mechanistic claim.
''')
csv.field_size_limit(100000000)
master=list(csv.DictReader((R/'11_cms_paper_draft_and_gap_review/CMS_EVIDENCE_MASTER_TABLE.csv').open()))
matrix=[]
for r in master:
 m=r['model'];db=r['database'];task=r['task']
 if db=='MP':workers='8; frozen actual true-batch32 loader';rng='Historical initialization not authenticated to new training; source/runtime evidence verified'
 elif task=='FE'and m=='TRAIN_SHUFFLE':workers='ACTUAL_SHUFFLE0 vs original_DR10; original_config.num_workers10 is NOT actual worker proof';rng='Historical init not paired; worker mismatch disclosed'
 elif m.startswith('INFER_'):workers='Same-process per-seed paired NORMAL; source-bound adapter; execution details in prior audit';rng='5perturbations per training seed, not15independent model seeds'
 else:workers='Original frozen config/loader10; per-result explicit fields in JARVIS_RUN_CONDITION_BINDINGS; unbound actual overrides UNKNOWN';rng='No certified cross-model initial-state or full RNG matching assumed'
 controls={'Matformer':'Standard architecture reference; differs in allocated capacity/path','DR':'Added direct gated radial branch','DR_BEST':'Best-selected DR only for matching Best controls','EP':'Allocated-parameter endpoint-product alternative','MASK':'Direct branch radial input zeroed; residual path retained','TRAIN_SHUFFLE':'Retrained branch correspondence mismatch','INFER_NORMAL':'Same-checkpoint contemporaneous NORMAL reference','INFER_SHUFFLE':'Test-time reliance under distribution shift'}
 cannot='Not equal active expressivity, unique causality or cross-task ranking'
 if task=='FE'and m in ['EP','MASK','DR_BEST']:cannot+='; not a Final500 ablation baseline'
 if db=='JARVIS'and task=='BG'and m=='Matformer':cannot+='; original export binding remains CONDITIONAL'
 matrix.append(dict(database=db,task=task,model=m,seeds=r['seeds'],parameters=r['parameters'],selection=r['checkpoint_selection'],epochs=r['epochs'],train=r['train'],validation_partition=r['validation_split'],validation_evaluated=r['validation_evaluated'],test=r['test_count'],target=r['target'],normalization=r['normalization'],ordered_identity=r['test_identity'],workers=workers,RNG=rng,predictions='YES source-bound arrays',can_control=controls.get(m,'See source'),cannot_control=cannot,status=r['evidence_grade'],MAE_mean=r['MAE_mean'],RMSE_mean=r['RMSE_mean'],source_paths=r['source_paths'],source_SHA256=r['source_SHA256']))
for m in ['EP','MASK','TRAIN_SHUFFLE','INFER_SHUFFLE']:
 matrix.append(dict(database='MP',task='FE',model=m,seeds='123,42,2025'if m=='TRAIN_SHUFFLE'else'NONE_VERIFIED',parameters=3026881 if m=='TRAIN_SHUFFLE'else'UNKNOWN',selection='FINAL_EPOCH500 planned'if m=='TRAIN_SHUFFLE'else'NOT_ESTABLISHED',epochs=500 if m=='TRAIN_SHUFFLE'else'',test=4239 if m=='TRAIN_SHUFFLE'else'',workers='8 planned'if m=='TRAIN_SHUFFLE'else'UNKNOWN',RNG='paired fresh init planned and CPU tested'if m=='TRAIN_SHUFFLE'else'UNKNOWN',predictions='NO new formal predictions',can_control='Stage12 preregistered proposal only'if m=='TRAIN_SHUFFLE'else'Not currently verified as formal MP control',cannot_control='Cannot cite CPU preparation as a result',status='CPU_PREFLIGHT_PASS_NOT_TRAINED'if m=='TRAIN_SHUFFLE'else'NOT_VERIFIED_IN_AUDITED_SCOPE'))
table('CROSS_DATASET_ABLATION_EVIDENCE_MATRIX.csv',matrix)
ready=[]
for d in L:
 db=d['database'];task=d['task'];existing=(db=='MP'and task=='FE')or(db=='JARVIS'and task in ['FE','BG OPT'])
 if task=='Bandgap':reuse='Exact MP FE structures/IDs/frozen60000/5000/4239graphs; target independent';priority='SHOULD after key control';config='Historical target-bound protocol/config exists; all6BG jobs NOT_STARTED; tests excluded'
 elif task in ['Bulk Modulus','Shear Modulus']:reuse='Generic official MP property runner; only7505finite labels, nonpositive/outliers need protocol';priority='OPTIONAL alternative after label audit';config='No verified target-trained pair; transform/split/license must be frozen'
 elif task=='BG MBJ':reuse='18172labeled raw structures; partial existing folds, not OPT5572Test';priority='OPTIONAL second added task';config='Generic target support; no authenticated target-trained pair'
 elif task=='Ehull':reuse='55371finite labels; derived stability scientific question required';priority='OPTIONAL sixth only if justified';config='Generic target support; no authenticated target-trained pair'
 elif task=='Total Energy':reuse='55723labels/structures; composition offsets and unit binding unresolved';priority='NOT_RECOMMENDED now';config='Generic target support; no authenticated target-trained pair'
 else:reuse='Existing frozen official evidence';priority='EXISTING';config='Validated existing protocol'
 ready.append(dict(database=db,task=task,target=d['target_column'],archive=d['archive'],archive_SHA256=d['archive_SHA256'],archive_rows=d['archive_rows'],finite_labels=d['finite_labels'],missing_labels=d['missing_labels'],nonpositive_labels=d['nonpositive'],range_min=d['minimum'],range_max=d['maximum'],fold_coverage=json.dumps(d['fold_coverage'],sort_keys=True),label_identity_SHA256=d['valid_ID_position_label_SHA256'],source_code=str(C/'official_snapshot/matformer/scripts/mp/train_mp.py')if db=='MP'else str(C/'official_snapshot/matformer/config.py'),historical_config=config,checkpoint_readiness='EXISTING_VERIFIED'if existing else'NO_VERIFIED_TARGET_TRAINED_STANDARD_DR_PAIR_IN_SEARCH_SCOPE',formal_predictions='EXISTING; BG Standard conditional provenance'if db=='JARVIS'and task=='BG OPT'else'EXISTING'if existing else'NONE_VERIFIED_IN_SCOPE',reuse=reuse,normalizer='Existing task-specific Train-only'if existing else'Independent target Train-only required; FE scalar forbidden',license='Local complete dataset/derivative redistribution binding UNKNOWN; code MIT does not license dataset',new_training_count=0 if existing else 6,priority=priority,notes='Do not count EC_STABLE_LN FE as Standard/BG; tests checkpoints never formal assets'))
table('MULTITASK_ASSET_READINESS.csv',ready)
text('FIVE_VS_SIX_TASKS_DECISION.md',r'''
# MULTITASK_EXPANSION_FEASIBILITY_COMPLETE

## Recommendation and priority

**MUST:** preserve honest failure/negative results, resolve or explicitly downgrade JARVIS BG Standard provenance, keep Best/Final selection separate, and restrict causal claims. **SHOULD:** execute the preregistered MP FE six-run control after separate GPU authorization; it most directly addresses the main explanatory gap. **OPTIONAL:** then add MP Bandgap, followed by JARVIS MBJ for a five-task paper if resources and target protocol permit. **NOT_RECOMMENDED now:** six tasks merely to increase count, automatic MP EP, or Total Energy as an easy substitute without independent scientific motivation.

|Plan|New target fits|Including key MP control|Scientific value / decision|
|---|---:|---:|---|
|A Current MP FE,JARVIS FE,JARVIS OPT + source/control repairs|0|6|Recommended first. Directly strengthens principal evidence without creating breadth claims.|
|B Five tasks: A + MP BG + JARVIS MBJ|12|18|More reasonable than six if breadth is desired. MP creates2datasets×2properties; MBJ adds electronic functional coverage but is selected subset, not independent physics.|
|C Six tasks: B + Ehull|18|24|Optional only with stability-transfer hypothesis. Higher protocol/missing-label and manuscript burden.|
|C alternative B + Total Energy|18|24|Not recommended now: composition/reference-energy redundancy and unresolved units outweigh convenience.|
|D replace MBJ by Ehull|12|18|Potentially greater property diversity, but changes question from gap functional robustness to phase stability; not inherently superior.|
|D add/replace with MP Bulk or Shear|6per property|Depends on chosen total|Mechanical response is complementary but only7505finite labels and serious nonpositive/outlier preprocessing issues; no current fair benchmark ready.|

No verified formal target-trained Standard+DR pair for the newly proposed tasks was found in the scoped233568file/config audit. Therefore budget2models×3seeds=6fits per added target, not “reuse an existing model” based on names/configs. Tests/cpu checkpoints and EC_STABLE_LN FE models are excluded. Search exclusions are explicit in SEARCH_SCOPE.json; this does not prove absence everywhere.

## Actual labels and identities

MP archive69239rows: BG all69239finite, frozen FE folds60000/5000/4239complete and identical structures/graphs. Raw Train BG mean1.3542044566666667,std1.6241712832723252(ddof0) were computed for feasibility, not installed as a new task. Separate target,normalizer,LR/epoch/selection freeze remains necessary. Bulk/Shear each7505finite; existing FE fold intersections6534/524/447. Bulk30nonpositive including−21843; Shear236nonpositive including−3476.43. Do not log, clip, filter or pretend these use the FE60000samples without a scientifically justified preregistration.

JARVIS archive55723rows,55712uniqueJIDs. Existing FE split44578/5572/5572 leaves raw_pos11497 unassigned by floor slicing, not a missing label. Raw positions,IDs and structures all needed for identity. MBJ18172finite/37551missing,18167uniqueJIDs,all structures nonempty(1–64atoms); duplicateJVASP-96735 has6records. Existing FE fold intersections14554/1794/1823, so a new MBJ test is NOT automatically5572. Typical18171 benchmark size may reflect floor allocation, but no historical MBJ split was authenticated here. Hypothetical80/10/10 arithmetic14537/1817/1817 is NOT a created split or membership manifest.

Ehull55371finite/352missing,55360uniqueJIDs; existing fold intersections44307/5535/5528. Total Energy55723finite,55712uniqueJIDs; existing folds44578/5572/5572. Both1–140atoms. RepeatedJIDs and exact structure relations require leakage auditing before a new split; no global deduplication or new task has been performed. MBJ zero gaps are valid, not missing. OPT normalization and weights cannot be renamed MBJ.

Ehull tests relative phase stability, partly related to formation energetics and competing references; it is complementary, not fully independent. Absolute Total Energy contains compositional offsets and may have more target redundancy. Archive values alone do not certify per-atom units; local unit/license binding must be closed before any new target is advertised as ready.

## Interpretation and reporting

Task count is not an acceptance requirement or evidence of CMS suitability. Broader tasks require2models,identical target-specific split/normalization/budget and complete saved predictions, with all failures and worse DR results retained. A negative task remains publishable evidence and narrows generality; do not replace a task/seed until DR wins. Mechanism analysis may remain informative on negative cases, but it must answer a registered question rather than serve as a new search for support. More tasks add multiple comparisons, protocol tables, sources and body complexity; place breadth in supplement when it does not advance the core claim.

First future formal experiment: new paired MP FE NORMAL seed123, then its registered TRAIN_SHUFFLE arm, manually authorized one at a time. Source-only BG closure can proceed on CPU separately; any new Test needs its own authorization. No new prediction-task configs/splits, GPU job or background queue were created here.
''')
drhours=[x['sum_seconds']/3600 for x in T if '_DR_'in x['job']];shours=[x['sum_seconds']/3600 for x in T if '_Matformer_'in x['job']];control=6*statistics.mean(drhours);bg=3*(statistics.mean(drhours)+statistics.mean(shours))
text('MULTITASK_GPU_COST_ESTIMATE.md',f'''
# Cost estimate with explicit evidence limits

Historical committed MP DR500epoch times from all500 JSON rows (not wall-clock launch spans): {', '.join(f'{x:.2f}h'for x in drhours)} for seeds123,42,2025. Standard42/2025: {', '.join(f'{x:.2f}h'for x in shours)}. Median DR epoch242.21–244.96s, Standard231.04–233.87s. `train.py` seconds includes Train+Validation and every20epoch periodic Train evaluation, and excludes post-history checkpoint save/initial setup, failed/discarded work and reboot downtime. It is a measured baseline, not guaranteed new throughput. Full paths/hashes are in HISTORICAL_GPU_TIMING_EVIDENCE.json and source manifest. No new GPU benchmark was run.

|Candidate|New500epoch fits|Updates / basis|GPU cost|
|---|---:|---|---|
|Registered MP FE B control|6DR|5,625,000updates|Historical compute floor scenario≈{control:.1f}GPU-h ({control/24:.2f}serial days), PLUS new mapping/hook CPU overhead, initialization, IO/failures; not an upper bound|
|Rejected A only3shuffle|3DR|2,812,500updates|≈{control/2:.1f}GPU-h baseline scenario, pairing gate failed|
|MP Bandgap Standard+DR|6|If separately frozen500×1875 then5,625,000updates|Same-graph historical FE scenario≈{bg:.1f}GPU-h plus target/overhead difference; target protocol not yet frozen|
|JARVIS MBJ|6|Depends on labeled subset split,batch,epochs|GPU-hours UNKNOWN; local asset audit did not authenticate a target-matched timing; fewer labels do not alone determine graph cost|
|JARVIS Ehull|6|Depends on new target protocol|GPU-hours UNKNOWN; existing FE intersections not a training authorization|
|JARVIS Total Energy|6|Depends on new target protocol|GPU-hours UNKNOWN; units/scientific gate unresolved|
|MP Bulk|6|Depends on7505label subset/transform/split|GPU-hours UNKNOWN; no usable target pair/timing verified|
|MP Shear|6|As above|GPU-hours UNKNOWN|
|Optional MP EP|At least3; matched normal may add3|500epoch MP scenario if approved|Approximately3DR-like baseline fits, but not mandatory and not implemented|

Five-task plan B=12new target fits, plus6key controls=18total. Known MP-based scenario≈{control+bg:.1f}GPU-h PLUS six MBJ trainings and overhead. Six-task C=18new target fits plus6controls=24; add six Ehull or TE trainings with unknown hours. Giving a single precise total would fabricate missing target throughput. Scheduling remains one GPU/one process; GPU0 cannot silently replace GPU1. No parallelism speedup assumed.

Read-only reusable graph caches reduce setup/disk cost; only consumption-verified graphs are used. Label availability is not proof target task checkpoint reuse. Raw data source licenses and derivative redistribution conditions require documented review before public release; MIT source alone is insufficient. The task budget assumes training new models, not Test-only or transferring OPT weights to MBJ.
''')
entry=O/'code/run_control.sh';pair='mpfe_radial_control_v1';cmds=[]
for seed in [123,42,2025]:
 cmds += [f'## Seed{seed}',f'CPU preparation only after separate future authorization:\n\n```bash\nbash {entry} --prepare-pair --pair-id {pair} --seed {seed}\n```']
 for arm in ['NORMAL','TRAIN_SHUFFLE']:
  d=O/'formal_runs'/f'{pair}_seed{seed}_{arm}'
  cmds += [f'{arm}: one independent future invocation, NOT an automatic queue. Log filename is new each launch.\n\n```bash\nnohup bash {entry} --start --pair-id {pair} --seed {seed} --arm {arm} </dev/null >{d}/manual_launch_$(date +%Y%m%d_%H%M%S_%N).log 2>&1 &\n```',f'Resume only after verifying the last commit; replace --start with --resume in the same command. STOP: `touch {d}/STOP`; remove/handle that request only after manual recovery review. Do not use historical checkpoint paths.']
text('MANUAL_TRAINING_COMMANDS.md',f'''# Prepared only — no formal mode executed

All commands below require future user authorization. Current allowed stdlib-only check:

```bash
bash {entry} --check
```

No Test or next-task queue is exposed. Parent arm output directories are created by the explicit prepare-pair step, never by --check. Full output base `{O}/formal_runs/`; this directory does not exist at Stage12 acceptance.

'''+ '\n\n'.join(cmds))
text('README.md',f'''# DR-CMS Stage12

CPU audit and preregistration only. Statuses:
- MP_FE_RADIAL_SHUFFLE_CPU_PREFLIGHT_PASS
- MP_EP_NECESSITY_REVIEW_COMPLETE
- MULTITASK_EXPANSION_FEASIBILITY_COMPLETE

Decision B,6fresh500epoch DR fits,3seed pairs. New same-path control before breadth expansion; MP EP optional; first reinforce current3tasks,5task plan preferred over6if expansion is pursued. See CONTROL_PRE_REGISTRATION,THREE_VS_SIX_RUN_DECISION,FIVE_VS_SIX_TASKS_DECISION and measured-timing cost report. Entry `{entry}` is prepared, NOT GPU validated or launched. --check imports no PyTorch and queries no GPU. No new target tasks,formal Batch,Windows backup or ZIP.

SOURCE_SHA256_MANIFEST indexes original and prior-audit evidence; ARTIFACT_INDEX/SHA256SUMS cover new derived outputs and preserved CPU attempts. CPU fixture checkpoints never count as formal trained models. INPUT source hashes rechecked after work; no original checkpoint/source/Test was edited. Existing MP/JARVIS conclusions remain in original files.
''')
print(json.dumps({'reports_created':len(list(O.glob('*.md'))),'B_control_historical_baseline_GPU_h':control,'MP_BG_scenario_GPU_h':bg,'new_formal_runs_exists':(O/'formal_runs').exists(),'GPU_used':False}))
