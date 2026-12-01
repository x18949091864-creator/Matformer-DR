"""Independent metric/provenance/bootstrap validation; writes only the new Media batch."""
from pathlib import Path
import sys,os,json,csv,hashlib,math,statistics
os.environ['CUDA_VISIBLE_DEVICES']='-1';sys.dont_write_bytecode=True
import numpy as np
O=Path(__file__).resolve().parent.parent;R=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1'));S13=R/'13_jarvis_final_checkpoint_ablation_audit_v1/final_audit_20261119T103212Z'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def rows(p):return list(csv.DictReader(Path(p).open()))
def dump(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
source=json.loads((O/'SOURCE_HASH_MANIFEST.json').read_text())
old=rows(S13/'JARVIS_FINAL_ONLY_RESULTS.csv');per=rows(O/'JARVIS_FE_FINAL500_PER_SEED_RESULTS.csv');M=['Standard Matformer','DR','EP','Mask','TRAIN_SHUFFLE'];seeds=[123,42,3407];arrays={}
for x in per:
 rr=rows(x['predictions']);yy=np.array([float(r['target'])for r in rr]);pp=np.array([float(r['prediction'])for r in rr]);err=pp-yy
 assert abs(float(np.abs(err).mean())-float(x['MAE']))<1e-12
 assert abs(float(np.sqrt(np.square(err).mean()))-float(x['RMSE']))<1e-12
 if x['model']in ['Standard Matformer','DR','TRAIN_SHUFFLE']:
  method={'Standard Matformer':'FE_A0_NEW','DR':'FE_DR_FINAL500','TRAIN_SHUFFLE':'FE_TRAIN_SHUFFLE'}[x['model']]
  original=next(a for a in old if a['method']==method and a['seed']==x['seed'])
  assert sha(x['predictions'])==original['prediction_SHA256']and sha(x['checkpoint'])==original['checkpoint_SHA256']
 arrays[x['model'],int(x['seed'])]=err
# Independently reproduce pooled MAE bootstrap by direct indexed contrasts,
# avoiding the main script's count-matrix/summed-cluster implementation.
assert json.loads((O/'BOOTSTRAP_PRE_SPECIFICATION.json').read_text())['clusters']==5572
rng=np.random.default_rng(150202611);pooled={}
for model in M:
 if model!='DR':pooled[model]=np.mean([np.abs(arrays[model,s])-np.abs(arrays['DR',s])for s in seeds],axis=0)
values={m:[]for m in pooled}
for first in range(0,10000,100):
 sample=rng.integers(0,5572,size=(100,5572))
 for m,d in pooled.items():values[m].extend(d[sample].mean(axis=1).tolist())
boot=rows(O/'JARVIS_FE_FINAL500_MATERIAL_BOOTSTRAP.csv');verified=[]
for model,v in values.items():
 lo,hi=np.quantile(v,[.025,.975]);q=next(x for x in boot if x['control']==model and x['metric']=='MAE'and x['seed']=='THREE_SEED_MEAN')
 assert abs(lo-float(q['CI95_low']))<1e-12 and abs(hi-float(q['CI95_high']))<1e-12
 verified.append(dict(control=model,independent_CI_low=float(lo),independent_CI_high=float(hi),agreement_tolerance=1e-12))
stability=[]
for model in ['EP','Mask']:
 d=np.array([np.abs(arrays[model,s]).mean()-np.abs(arrays['DR',s]).mean()for s in seeds]);stability.append(dict(control=model,MAE_difference_mean=float(d.mean()),sample_SD_ddof1=float(d.std(ddof=1)),minimum=float(d.min()),maximum=float(d.max()),range=float(d.max()-d.min()),interpretation='Positive directions in3seeds,unequal magnitudes;not a precision estimate for seed population'))
with(O/'EFFECT_MAGNITUDE_STABILITY.csv').open('x',newline='')as f:w=csv.DictWriter(f,fieldnames=list(stability[0]));w.writeheader();w.writerows(stability)
expected=json.loads((R/'11_cms_paper_draft_and_gap_review/SOURCE_INPUTS.json').read_text())['sources']
mech=[]
for x in expected:
 p=Path(x['path'])
 if '/09_jarvis_fe_mechanism/'in str(p)and any(n in p.name for n in ['FINAL_ACCEPTANCE','REPLICATION_MATRIX','GLOBAL_ERROR_ASSOCIATION']):
  assert sha(p)==x['sha256'];p.read_text();mech.append(str(p));source['sources'][str(p)]={'SHA256':sha(p),'bytes':p.stat().st_size}
# Some mechanism tables are referenced by Stage11 evidence copies, not direct roots.
base=R/'09_jarvis_fe_mechanism/analysis_20261118T081225Z_1794989545155300695'
for name in ['MP_JARVIS_MECHANISM_REPLICATION_MATRIX.csv','MP_JARVIS_GLOBAL_ERROR_ASSOCIATION.csv']:
 p=base/name;p.read_text();source['sources'][str(p)]={'SHA256':sha(p),'bytes':p.stat().st_size};mech.append(str(p))
source['sources'][str(S13/'JARVIS_FINAL_ONLY_RESULTS.csv')]={'SHA256':sha(S13/'JARVIS_FINAL_ONLY_RESULTS.csv'),'bytes':(S13/'JARVIS_FINAL_ONLY_RESULTS.csv').stat().st_size}
dump(O/'SOURCE_HASH_MANIFEST.json',source)
# Add exact requested judgments, preserving the original generated report.
with(O/'CMS_NOVELTY_EVIDENCE_AFTER_FINAL500_ABLATIONS.md').open('a',encoding='utf-8')as f:f.write("""
\n\n## 对五个指定问题的直接判断\n\n1. **额外预测价值：SUPPORTED，限于本冻结数据、三个固定Seed及MAE结果。** 未证明所有指标、所有训练随机性或所有任务都改善；超出该范围的因果解释为CONDITIONAL。\n2. **优于所测试参数匹配分支：SUPPORTED，限于这一个端点乘积EP设计的MAE。** 三Seed方向一致且条件材料均值区间为正；并非所有RMSE方向一致，也不等于相同活跃表达能力或胜过所有普通MLP。\n3. **唯一必要方案：NOT_SUPPORTED。** Standard与其他路径仍保留径向信息，其他并行分支和加宽基线未穷尽。\n4. **谨慎CMS创新性主张：SUPPORTED。** 贡献可围绕可复核的径向条件路径、限定的预测收益和跨数据库描述性响应，不保证期刊接受，也不宣称算子首创或物理因果证明。\n5. **新增训练是否必要：CONDITIONAL。** 当前建议不立即新增；如坚持更强信息因果主张，未来再预注册同初始化、同workers/采样器的NORMAL与训练Shuffle匹配实验。\n\n**效果量稳定性不能由3/3方向代替。** EP三个Seed的MAE改善约0.00119104、0.00125673、0.00055546eV/atom；Mask约0.00086488、0.00116730、0.00001491。Mask3407近零，且DR在Seed3407的RMSE均差于EP、Mask；对EP/Mask的平均RMSE材料区间也都跨零。其余负方向和无明确区间优势均保留。\n\n**机制关联边界。** Stage09汇总显示短距离增强及Layer2−Layer4正差异得到复现，但完整五层峰值排序仅部分复现、Layer2−Layer0符号异质性未完全复现；CrystalNN比较受MP全量与JARVIS368个预先分层样本的群体差异限制。JARVIS全局残差幅度与改善的Spearman相关约0.0116，区间跨零。它们支持表征响应研究，不允许由内部残差强度推导预测收益的因果中介。没有重新进行机制计算。\n""")
with(O/'JARVIS_FE_ABLATION_COMPARABILITY_FINAL.md').open('a',encoding='utf-8')as f:f.write("\n\n独立验收补充：历史Standard、DR与TRAIN_SHUFFLE预测及checkpoint的当前SHA已再次对照Stage13已核实的Final表逐一核验。另用直接材料索引重采样复算四个对照的均值MAE区间，与主脚本的聚类计数矩阵算法在1e−12内一致。\n")
dump(O/'INDEPENDENT_VALIDATION.json',dict(status='PASS',metrics_independently_recomputed=15,new_Test_completion_records=6,historical_output_hashes_rechecked_against_Stage13=True,independent_pooled_MAE_bootstrap_checks=verified,mechanism_sources_read_only=mech,write_root=str(O),GPU_used=False,Torch_imported=False,source_code_citation_loop_revision='Handle Stage11 list-format source entries; no numerical statistics algorithm changed'))
a=json.loads((O/'STAGE15_FINAL_ACCEPTANCE.json').read_text());a['independent_validation']='PASS';a['measurement_provenance_acceptance']='PASS_6_NEW_TESTS_AND_15_FINAL_RESULTS';a['overall_conditional_scope']='Known Shuffle execution and causal/capacity interpretation limitations; not a missing-result or numeric-validation failure';dump(O/'STAGE15_FINAL_ACCEPTANCE.json',a)
# Full source rehash after analysis; no cached hashes used for this independent check.
for p,h in source['sources'].items():assert sha(p)==h['SHA256'],p
assert 'torch'not in sys.modules
artifact=dict(root=str(O),files=[dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,SHA256=sha(p))for p in sorted(O.rglob('*'))if p.is_file()and p.name not in ['ARTIFACT_INDEX.json','SHA256SUMS']],no_original_assets_modified=True)
dump(O/'ARTIFACT_INDEX.json',artifact)
with(O/'SHA256SUMS').open('w')as f:
 for p in sorted(O.rglob('*')):
  if p.is_file()and p.name!='SHA256SUMS':f.write(sha(p)+'  '+str(p.relative_to(O))+'\n')
print('INDEPENDENT_VALIDATION_PASS',len(artifact['files'])+1,flush=True)
