"""Finish paper reports from accepted statistics; preserve negative results and source assets."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
import json,csv,hashlib,datetime,zipfile,importlib.metadata as md
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
R=Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'DR_CMS_Mechanism_Analysis_v1'));O=Path(sys.argv[1])
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(n,x):
 with(O/n).open('x')as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def text(n,s):
 with(O/n).open('x')as f:f.write(s)
def csvfile(n,df):df.to_csv(O/n,index=False,mode='x')
def select(df,**kw):
 for k,v in kw.items():df=df[df[k]==v]
 assert len(df)==1,(kw,len(df));return df.iloc[0].to_dict()
def f(v):return f'{v:.8g}'
def table(df,cols):
 out='| '+' | '.join(cols)+' |\n|'+ '|'.join(['---']*len(cols))+'|\n'
 for row in df[cols].to_dict('records'):
  out+='| '+' | '.join(f(v)if isinstance(v,(float,np.floating))else str(v)for v in row.values())+' |\n'
 return out
def fig(n):return f'\n![{n}](figures/{n}.png)\n'
def main():
 assert read(O/'INDEPENDENT_STATISTICS_VALIDATION.json')['status']=='JARVIS_FE_INDEPENDENT_STATISTICAL_VALIDATION_PASS'
 audit=read(O/'JARVIS_FE_COLLECTION_FINAL_AUDIT.json');cross=read(O/'CROSS_DATASET_REVIEW_ACCEPTANCE.json');environment=read(O/'ENVIRONMENT_EXTRACTION_ACCEPTANCE.json')
 assert audit['status']=='JARVIS_FE_COLLECTION_FINAL_AUDIT_PASS'and cross['status']=='MP_JARVIS_CROSS_DATASET_REVIEW_PASS'and environment['complete_crystals']==368
 idx=read(O/'FIGURE_SOURCE_INDEX.json');assert len(idx['figures'])==9
 for q in idx['figures']:
  for n,h in q['source_files'].items():assert sha(O/n)==h
  image=Image.open(q['PNG']);assert image.width>=1500 and min(image.info.get('dpi',(0,0)))>=299 and Path(q['PDF']).stat().st_size>10000
 visual=dict(status='PAPER_FIGURES_VISUAL_ACCEPTANCE_PASS',figures=9,PNG_PDF_pairs=9,
   review='All9 actual PDF pages rendered with system Poppler, inspected as contact sheet and all9 individual rendered pages. Labels, units, seeds, counts, uncertainty scope and source tables read back. No observed clipping/overlap; no interval/p-value claims from count/heatmap panels.',
   fonts='Embedded DejaVu Sans TrueType',figures_data_source_hashes_verified=True,model_forward_executed=False,
   source_index_sha256=sha(O/'FIGURE_SOURCE_INDEX.json'))
 dump('PAPER_FIGURE_VALIDATION.json',visual)
 p=read(R/'09_jarvis_fe_mechanism/00_source_audit/INPUT_BINDINGS.json')
 # Remaining original-plan structure/composition coverage summaries, not new inference or coordination.
 with zipfile.ZipFile(p['archive'])as z:raw=json.loads(z.read(p['archive_member']))
 ident=pd.read_csv(p['test_identity']);structures=[];jcomp=[]
 with(O/'JARVIS_TEST_STRUCTURES.jsonl').open('x')as stream:
  for v in ident.to_dict('records'):
   a=raw[int(v['raw_pos'])]['atoms'];row=dict(test_index=int(v['test_row_id']),material_id=v['jid'],raw_pos=int(v['raw_pos']),structure_sha256=v['structure_sha256'],atoms=a)
   stream.write(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n');structures.append(row)
   elements=a['elements'];jcomp.append(dict(atom_count=len(elements),has_H='H'in elements,has_O='O'in elements,element_count=len(set(elements))))
 mp_env=pd.read_csv(R/'03_local_environment/CRYSTAL_ENVIRONMENT_FEATURES.csv');mcomp=[]
 for v in mp_env.to_dict('records'):
  e=json.loads(v['elements']);mcomp.append(dict(atom_count=v['atom_count'],has_H='H'in e,has_O='O'in e,element_count=v['element_count']))
 cov=[]
 for name,rows in [('MP',mcomp),('JARVIS FE',jcomp)]:
  df=pd.DataFrame(rows);cov.append(dict(dataset=name,test_crystals=len(df),total_atoms=int(df.atom_count.sum()),mean_atoms=float(df.atom_count.mean()),median_atoms=float(df.atom_count.median()),
   maximum_atoms=int(df.atom_count.max()),H_containing_crystal_fraction=float(df.has_H.mean()),O_containing_crystal_fraction=float(df.has_O.mean()),mean_element_count=float(df.element_count.mean())))
 csvfile('MP_JARVIS_STRUCTURE_COVERAGE.csv',pd.DataFrame(cov))
 radial=pd.read_csv(O/'JARVIS_FE_RADIAL_DISTANCE_BINS.csv');paired=pd.read_csv(O/'JARVIS_FE_DISTANCE_PAIRED_COMPARISONS.csv');layers=pd.read_csv(O/'JARVIS_FE_LAYER_PAIRED_COMPARISONS.csv')
 error=pd.read_csv(O/'JARVIS_FE_ERROR_ASSOCIATION.csv');env=pd.read_csv(O/'ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION_v2.csv');matrix=pd.read_csv(O/'MP_JARVIS_MECHANISM_REPLICATION_MATRIX.csv')
 short=select(radial,scope='all_materials',bin_id=0,response='delta_mean',seed='three_seed_mean');shortnorm=select(radial,scope='all_materials',bin_id=0,response='delta_within_crystal_normalized',seed='three_seed_mean')
 matched=select(paired,scope='all_materials',layer_id=-1,bin_a=0,bin_b=3,response='delta_within_crystal_normalized',seed='three_seed_mean')
 L24=select(layers,scope='all_materials',layer_a=2,layer_b=4,response='layer_norm_share',seed='three_seed_mean');L20=select(layers,scope='all_materials',layer_a=2,layer_b=0,response='layer_norm_share',seed='three_seed_mean')
 rho=select(error,scope='all_materials',category='radial',bin_id=-1,feature='delta_mean',method='spearman',adjustment='unadjusted',seed='three_seed_mean')
 rhoc=select(error,scope='all_materials',category='radial',bin_id=-1,feature='delta_mean',method='spearman',adjustment='controlled',seed='three_seed_mean')
 rhos=select(error,scope='exclude24_train_overlap',category='radial',bin_id=-1,feature='delta_mean',method='spearman',adjustment='unadjusted',seed='three_seed_mean')
 L24s=select(layers,scope='exclude24_train_overlap',layer_a=2,layer_b=4,response='layer_norm_share',seed='three_seed_mean')
 cnd=select(env,feature='cn_mean',target='delta_mean',method='spearman',adjustment='controlled',seed='three_seed_mean');cnl=select(env,feature='cn_mean',target='layer_contrast',method='spearman',adjustment='controlled',seed='three_seed_mean');cv=select(env,feature='bond_cv',target='delta_mean',method='spearman',adjustment='controlled',seed='three_seed_mean')
 perf=pd.read_csv(R/'08_jarvis_fe_final500_pair_audit/A0_DR_SEED_PAIRED_METRICS.csv');pag=read(R/'08_jarvis_fe_final500_pair_audit/AGGREGATE_STATISTICS.json');pci=read(R/'08_jarvis_fe_final500_pair_audit/A0_DR_CLUSTER_BOOTSTRAP.json')
 mpperf=pd.read_csv(R/'00_frozen_evidence/EXPERIMENT_SUMMARY.csv');mpperf=mpperf[mpperf.paired_eligible==True]
 performance='| Dataset | Seed | Matformer MAE | DR MAE | Unit / precision |\n|---|---|---|---|---|\n'
 for seed in [123,42,2025]:
  v=mpperf[mpperf.seed==seed];performance+=f"| MP | {seed} | {f(v[v.model=='Matformer'].mae.iloc[0])} | {f(v[v.model=='DR'].mae.iloc[0])} | eV/atom, frozen formal |\n"
 for v in perf.to_dict('records'):performance+=f"| JARVIS FE | {v['seed']} | {f(v['A0_MAE'])} | {f(v['DR_MAE'])} | eV/atom, common raw64 |\n"
 grades=table(matrix,['question','replication_grade','limitation'])
 sources='''\n## 来源与复现索引\n\n[1] JARVIS_FE_COLLECTION_FINAL_AUDIT.json：全记录验收与完成标记绑定。\n[2] JARVIS_FE_RADIAL_DISTANCE_BINS.csv、JARVIS_FE_DISTANCE_PAIRED_COMPARISONS.csv：全部固定箱、覆盖、加权及同晶体比较。\n[3] JARVIS_FE_LAYER_RESPONSE_SUMMARY.csv、JARVIS_FE_LAYER_PAIRED_COMPARISONS.csv、JARVIS_FE_HEAD_RESPONSE_SUMMARY.csv：层级及头统计。\n[4] JARVIS_FE_ERROR_ASSOCIATION.csv：4416个完整探索性输出，含24重复结构排除；ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION_v2.csv是完整分层补充表，旧v1保留。\n[5] ENVIRONMENT_SAMPLE_FREEZE.json、ENVIRONMENT_EXTRACTION_ACCEPTANCE.json、JARVIS_FE_ENVIRONMENT_FEATURES.csv：368固定样本与完整成功率。\n[6] INDEPENDENT_RAW_REDUCTION.json、INDEPENDENT_STATISTICS_VALIDATION.json：全量均值/分箱/逐头复算与独立OLS、Bootstrap核验。\n[7] MP_JARVIS_MECHANISM_REPLICATION_MATRIX.csv、各MP_JARVIS_*.csv：新跨库衍生比较，不修改MP正式结果。\n[8] 第08阶段正式配对审计、MP Stage0 EXPERIMENT_SUMMARY.csv：性能；差异精度口径不混用。\n\n准确Ubuntu源路径、哈希和交付副本路径见资料包00_README/SOURCE_INDEX.csv与08_Integrity/SOURCE_TRACEABILITY.csv。图的源表哈希见FIGURE_SOURCE_INDEX.json。原始训练checkpoint、数据及MP Stage0–3、第07/08阶段和原始GPU采集保持只读。\n'''
 zh=f'''# MP/JARVIS Formation Energy：DR径向残差机制复现综合总结

**技术验收：JARVIS_FE_MECHANISM_FINAL_PASS。科学结论并非“全部假设复现”。** 短距离增强、Layer2高于Layer4与弱性能关联得到跨库描述性支持；Layer2−Layer0的种子符号异质性没有在JARVIS复现，精确层峰也不同。局部环境人口范围不同，不能宣布总体复现。以下严格区分SUPPORTED、EXPLORATORY、UNSUPPORTED。

## 1. 研究动机
预测误差的平均变化不能说明径向分支实际做了什么。本研究利用已经训练并冻结的DR模型，追踪真实生效的消息修正，检查距离、网络深度及局部环境中的模式，并用第二数据库测试模式是否稳健，而不重新训练或借Test调参。

## 2. DR径向残差的真实定义
冻结 `GeometryConv.message` 先得到同一DR层主干消息m；在选中边上，把 `[x_dst128,x_src128,z128,0]` 输入385→32→512的SiLU分支，reshape成4头×128并乘物理门控，得到Δm。`index_add`先把Δm加入边消息，再进行目标节点聚合。gate只在origin1上为1；辅助origin2和混合origin3不施加DR修正。Δm不是RBF编码或注意力权重。主干与Δm处于同一消息空间，但都不是能量单位。分支额外146240个参数；DR总3026881，标准基线2880641，性能差不能单独排除容量因素。

## 3. 数据来源及材料身份
MP为冻结Formation Energy划分，Test4239；JARVIS为jdft_3d-8-18-2021的formation_energy_peratom，Test5572。每行以JID/Material ID、原始位置、Test Index及完整原始结构SHA匹配。两库Test内部按精确原始结构SHA均唯一；这不等于排除晶体学等价或近重复。下表是结构层面的真实覆盖，不是JARVIS全量CrystalNN：

{table(pd.DataFrame(cov),['dataset','test_crystals','mean_atoms','median_atoms','maximum_atoms','H_containing_crystal_fraction','O_containing_crystal_fraction'])}

## 4. 两数据库冻结协议不同
两者均固定Final500，不用Best Validation。MP物理Batch32、每轮1875步、总937500步，Train60000/Validation5000/Test4239；JARVIS历史Batch64、每轮696步、总348000步，Train44578/Validation5572/Test5572，正式Test保留尾批。图都使用冻结kNN12、cutoff8 Å、lattice=True、angle=False及原始周期有向边。模型共享核心定义，不意味着相同训练优化预算。MP有效Seed123/42/2025，JARVIS为123/42/3407。同整数Seed不等于同一训练轨迹。MP标准Matformer3407在Epoch177的失败仍保留，2025明确是补充实验，未伪装成3407。

## 5. 正式性能证据
{performance}

JARVIS三Seed共同raw64平均MAE：Matformer {f(pag['A0_MAE']['mean'])}，DR {f(pag['DR_MAE']['mean'])} eV/atom，平均改善0.0005641167（约1.736%）。材料Bootstrap95%区间[{f(pci['three_seed_mean_MAE_improvement']['CI95_percentile'][0])},{f(pci['three_seed_mean_MAE_improvement']['CI95_percentile'][1])}]包含零，不能宣称统计显著。MAE三Seed方向一致，RMSE仅2/3改善，Seed3407变差。JARVIS标准基线是NEW_FINAL500_EVALUATION，旧仅表头CSV未被覆盖，也不是恢复历史导出。Seed123历史float32正式指标与共同raw64分开；MP性能表保留Stage0正式精度，关联使用其冻结配对improvement，二者不强行压成一个精度来源。DR123历史原生manifest/SHA缺项及JARVIS123原训练git versionNA等已披露缺项继续保留。

## 6. JARVIS采集完整性
指定run_20261118T075050Z_1794988250082650230独立验收通过：三Seed各5572晶体、每晶体五层，共83580个覆盖单元；几何1412636行，门控物理边734636行/Seed/层，残差11019540行。全记录检查schema、顺序、重复/缺失、结构、镜像、距离、四头与全向量范数关系、比例阈值、有限值及源码/checkpoint SHA。无无效分母记录，零移自环为0；辅助/混合边仍留在几何表。完整采集预测相对原正式DR最大差约1.29e-6 eV/atom，未改变历史复现容差或重跑Test。模型摘要与原正式Test一致，CPU hook前后差为0。本次恢复只复核哈希和已有验证，不重做GPU或全量审计。

## 7. 径向距离响应：SUPPORTED
沿用十个MP固定箱，主单位是晶体，不是边。[0,1.5) Å覆盖431/5572晶体（7.735%）及8490条有向物理边。五层平均Δm范数的晶体等权均值{f(short['mean'])}内部消息单位，95%材料区间[{f(short['ci95_low'])},{f(short['ci95_high'])}]；边加权均值{f(short['edge_weighted_mean'])}另列。晶体内归一化均值{f(shortnorm['mean'])}，三Seed都以最短箱最高。不能将较多边、较大范数直接称为能量重要性或预测因果贡献。8 Å以上仅17晶体，不作稳定远距机制判断。
{fig('FIG_JARVIS_RADIAL_RESPONSE')}{fig('FIG_JARVIS_RADIAL_COVERAGE')}

## 8. 排除距离箱晶体组成差异
同晶体共同覆盖的[0,1.5)与[2.5,3)对照，420晶体，归一化响应差{f(matched['mean'])}，95%区间[{f(matched['ci95_low'])},{f(matched['ci95_high'])}]，为正材料比例100%。与[3,3.5)比较也为正，覆盖389晶体。五层均保留同晶体对照结果。这支持观察到的短距响应增强不只是不同距离箱材料组成不同；但同一晶体不同边的化学类型仍可能共同变化，不是距离干预实验。

## 9. 层级响应：SUPPORTED与未复现并存
Layer2−Layer4的晶体内范数份额差，三Seed均为正，三Seed平均{f(L24['mean'])}，95%区间[{f(L24['ci95_low'])},{f(L24['ci95_high'])}]。Layer2−Layer0平均{f(L20['mean'])}，JARVIS三Seed全部为正，**没有复现MP Seed123为负、其余为正的符号异质性**。JARVIS Seed123/42最大平均份额为Layer1，3407为Layer3；MP为Layer0/Layer2/Layer2，不能宣称Layer2是普适峰层。四头能量份额接近四分之一但有层别差异，头编号仅对应架构位置，不等于跨Seed相同功能。
{fig('FIG_JARVIS_LAYER_RESPONSE')}{fig('FIG_JARVIS_LAYER_DISTANCE_HEATMAP')}

## 10. 精简局部配位：368晶体，不是5572
抽样名单在读取正式残差和误差改善前冻结，SHA为`21c2c2a8ede6e5650197fbdb2e4d58909aa6e6adb223fc807f608e79f345fa3b`。原子数三分位4/10与有无<1.5 Å物理边交叉六层，每层最多64，不回填小层，所以实际368。CrystalNN2024.11.13与MP相同参数、原始site次序和晶格，368/368晶体、4276/4276原子成功；周期邻居与接收原子模型边按(dst,src,-image)核验。保留零CN、半径回退警告及每晶体分片。短接触晶体在样本中176/368，明显高于总体431/5572；不加权的样本关联不能直接推广总体。N_h/n_h仅用于明确标记的设计加权描述。没有为获得有利结果换样本或调CrystalNN。
{fig('FIG_JARVIS_LOCAL_ENVIRONMENT')}

## 11. 环境关联：EXPLORATORY
在368固定样本中，控制原子数、物理边数、密度、平均Z、元素数、H比例后的Spearman：CN均值与整体残差{f(cnd['value'])}，区间[{f(cnd['ci95_low'])},{f(cnd['ci95_high'])}]；CN与Layer2−Layer4份额{f(cnl['value'])}，区间[{f(cnl['ci95_low'])},{f(cnl['ci95_high'])}]；键长CV与整体残差{f(cv['value'])}，区间[{f(cv['ci95_low'])},{f(cv['ci95_high'])}]。这些是分层材料Bootstrap的点对点探索性区间，未作多重比较校正。不能把CN或CV相关说成径向分支提升预测的因果途径。完整版补充表v2补齐原方案的ratio_mean目标；旧96行保留，仅新增遗漏32行，没有重算CrystalNN。

## 12. 与预测改善的关系：关键弱相关
improvement=AE_Matformer−AE_DR，正表示DR更准，完全来自Stage08冻结配对。JARVIS整体残差与改善的三Seed平均Spearman {f(rho['value'])}，95%区间[{f(rho['ci95_low'])},{f(rho['ci95_high'])}]；控制原子数/边数后{f(rhoc['value'])}，区间仍跨零。MP对应新跨库衍生值约0.00294，亦弱。**较大残差不等于更大预测收益**。完整4416条主关联及896条环境关联保留，包括负值、空区间和低覆盖；没有根据子群显著性删去其他比较。
{fig('FIG_JARVIS_ERROR_ASSOCIATION')}

## 13. 24个重复结构敏感性
JARVIS原Test全部5572保留。排除24个Train/Test精确结构重叠后，辅助样本5548；整体Spearman {f(rhos['value'])}，区间[{f(rhos['ci95_low'])},{f(rhos['ci95_high'])}]；Layer2−Layer4份额差{f(L24s['mean'])}，主要方向稳定。不能因此称原划分无泄漏；精确哈希也不能排除近重复/等价结构。MP另有3个已知Train/Test重复，历史披露不变。

## 14. 跨数据库证据矩阵
{grades}

REPLICATED表示所列观察性模式得到支持，不是因果认证或所有细节一致；NOT_COMPARABLE明确阻止把MP全4239与JARVIS分层368环境系数作总体复现。归一化比较优先趋势、层份额和同晶体对照，未对两数据库原始L2大小作直接物理比较。
{fig('FIG_MP_JARVIS_RADIAL_COMPARISON')}{fig('FIG_MP_JARVIS_LAYER_COMPARISON')}

## 15. 物理解释和统计局限
图边是原始kNN周期有向消息行，不等于化学键。短距离可以与化学类型、节点隐状态和学习到的编码同时变化；主干也随层变化。消息单位、输出归一化及训练更新预算不同，不能按目标std把内部L2直接转换成eV/atom。999次材料Bootstrap保持同晶体三Seed整组，不把16716行当独立材料；环境补充区间保持六层n_h。只有三训练Seed，无法精确推断训练Seed总体；逐项CI未经多重比较控制。局部环境只覆盖固定样本，半径回退和方法适用性限制仍在。

## 16. CMS创新贡献可以如何表述
SUPPORTED：从实际门控算子证明Δm的计算位置与边归属；在两个独立训练数据库中观察到短距响应增强及晚层相对衰减；通过层峰、种子异质性和误差弱相关等负结果约束解释。可贡献的是“结构明确的径向条件消息修正及可追溯机制证据”，不是简单堆叠特征或仅报平均MAE。是否具备独立架构新颖性仍需文献与严格受控消融支持，本报告不宣称首次或保证期刊接收。

## 17. 现有结果不能证明什么：UNSUPPORTED
不能证明短距大残差就是性能提升原因；不能证明CN/CV是中介机制；不能证明Layer2普适最重要；不能证明所有晶体上DR更准、性能差显著或所有消融均严格可比。EP/Mask历史Best与Final500不能混合，训练Shuffle的worker差异、推理Shuffle自己的paired NORMAL仍按旧审计边界处理。模型参数额外增加约5.08%，当前主性能对照无法单独分离容量和径向条件信息。

## 18. 正文与补充材料建议
正文优先：MP/JARVIS归一化径向比较、归一化层级比较、JARVIS误差关联，配以简洁模型路径示意及受控性能表。短距覆盖图、五层绝对/相对响应、层距离热图和种子一致性作为补充；368环境图明确EXPLORATORY。不要把全部正向相关堆成因果故事，必须在正文保留Layer2−Layer0未复现及残差—性能弱相关。

## 19. 是否值得开展Bandgap OPT及最小后续
值得作为属性依赖的下一项独立检验：当前层峰的数据库差异意味着可能存在任务依赖，而短距响应可能更普遍。优先复用同原始结构、同site顺序和这份固定368名单的结构描述；先核验BG Final300模型/张量/正式样本身份，单独CPU小样本，通过后另行授权一次仅采集。不能复用FE残差、归一化或性能指标，本轮没有启动BG。若要做因果归因，应先对齐同checkpoint选择及相同样本的已有干预证据，不能盲目新增训练或把Best/Final混在一起。

## 20. 最终结论和交付范围
JARVIS FE机制分析技术链完成，结论有支持、部分复现、未复现及不可比四类。最稳妥的信息是：径向分支确实在物理边消息空间中产生距离依赖修正，短距离增强和Layer2高于Layer4可跨库观察到；精确深度排序不是普适规律；简单幅度与性能改善近乎不相关。环境关联是固定子样本的探索证据。所有图、统计、代码和原始两Parquet随FULL包交付；LITE不含两大型原始Parquet。科学验收、Ubuntu打包、Windows复制三个状态独立，最终复制事实只以外部Windows校验凭据为准。现有报告、来源与负结果均不覆盖删除。
'''+sources
 text('MP_JARVIS_CROSS_DATASET_MECHANISM_SUMMARY_ZH.md',zh)
 english=f'''# MP/JARVIS formation-energy replication of radial residual response

**Technical status: JARVIS_FE_MECHANISM_FINAL_PASS. This does not mean that every scientific hypothesis replicated.** Short-distance enhancement and a positive Layer2-minus-Layer4 contrast were reproduced descriptively. The MP sign heterogeneity of Layer2-minus-Layer0 was not reproduced. Environment coefficients are not population-comparable across a full MP test set and a stratified JARVIS subset.

## 1. Motivation
Prediction accuracy alone does not identify what a radial branch computes. We examine frozen, already trained models and existing collected messages; no model was retrained or re-evaluated on the formal Test set during this analysis.

## 2. Actual residual definition
GeometryConv.message concatenates destination/source hidden states, the shared radial embedding and an extra scalar fixed at zero. A385-32-512 SiLU branch is reshaped to4 by128 and multiplied by the origin1 physical gate. Its actual source operand is added to the same-layer backbone edge message by index_add, before node aggregation. We analyze that gated operand, not attention, RBF features or parameter norms. Ratios use the matched DR backbone message, with a fixed0.001-median positive-denominator exclusion rule.

## 3. Frozen datasets
MP has4239 test crystals and seeds123/42/2025. JARVIS FE has5572 and seeds123/42/3407. Materials are bound through ordered IDs, raw archive positions and exact original structure hashes. Exact serialization identity does not rule out crystallographic equivalence or near duplication.

## 4. Protocol differences
Both use Final500, but MP uses batch32 and937500 optimizer steps; JARVIS uses historical batch64 and348000 steps. Train-only means/stds, training data and learned hidden scales differ. The common core contains five layers and four128-channel heads. Equal integer seeds are not paired training trajectories across databases. MP Seed2025 is explicitly supplemental; the original Matformer3407 collapse remains a failed case.

## 5. Performance evidence
{performance}

JARVIS common-raw64 mean MAE is{f(pag['A0_MAE']['mean'])} for Standard Matformer and{f(pag['DR_MAE']['mean'])} for DR, an observed1.736% reduction. Its material-bootstrap interval for the mean gain includes zero. All3 MAEs improve; Seed3407 RMSE worsens. New baseline exports are explicitly NEW_FINAL500_EVALUATION. Legacy float32 metrics and provenance gaps remain disclosed; no historical exports were fabricated.

## 6. Collection acceptance
The unique nominated collection contains1412636 geometry rows,734636 eligible directed physical edges,11019540 residual rows and exactly83580 seed-crystal-layer units. All records were checked for schema, ordering, unique grid coverage, finite values, head/whole norm consistency, ratio eligibility and periodic geometry. Checkpoint/code hashes and unchanged model-state evidence were verified. This continuation reused that accepted audit and rechecked hashes rather than repeating model inference.

## 7. Radial response: SUPPORTED
The[0,1.5) A bin covers431 crystals and8490 directed physical edges. Its crystal-weighted mean residual norm is{f(short['mean'])} internal message units, with95% material interval[{f(short['ci95_low'])},{f(short['ci95_high'])}]. The within-crystal normalized mean is{f(shortnorm['mean'])}. All3 seeds show the highest average response in the shortest bin. The8+A bin has only17 crystals and is not used for stable long-range conclusions.

## 8. Common-crystal control
Among420 crystals covering both short and[2.5,3) A bins, the mean normalized short-minus-mid contrast is{f(matched['mean'])}, CI[{f(matched['ci95_low'])},{f(matched['ci95_high'])}]. This removes between-bin crystal composition as the sole explanation; it does not identify a causal effect of changing distance while holding chemistry and hidden states fixed.

## 9. Layer response: replication and disagreement
The JARVIS Layer2-minus-Layer4 norm-share contrast is positive in all3 seeds, pooled{f(L24['mean'])}, CI[{f(L24['ci95_low'])},{f(L24['ci95_high'])}]. Layer2-minus-Layer0 is positive for all JARVIS seeds, unlike MP Seed123. JARVIS peak layers are1/1/3, versus MP0/2/2. A universal Layer2 maximum is therefore unsupported. Head positions are not identifiable functions across separately trained seeds.

## 10. Prespecified environment sample
The geometry-only six-stratum rule selected368 crystals: min(64,N_h) per atom-count/short-contact stratum, without backfilling. The list was SHA-frozen before residual or improvement values were read. CrystalNN2024.11.13 uses exactly the MP parameters and isolated existing dependencies. All368 crystals and4276 atoms succeeded. No full5572-crystal CrystalNN analysis was performed.

## 11. Environment associations: EXPLORATORY
After six structural/compositional controls, sample-conditional Spearman correlations are CN versus global residual{f(cnd['value'])}, CN versus Layer2-minus-Layer4 share{f(cnl['value'])}, and bond-length CV versus global residual{f(cv['value'])}. Within-stratum material-bootstrap intervals are retained. Multiple exploratory comparisons were not multiplicity-adjusted. Sampling strongly enriches short-contact materials; unweighted associations cannot be generalized to the full test population. Design weights only support clearly labeled descriptive summaries.

## 12. Error improvement remains weakly related
Improvement is frozen AE_Matformer minus AE_DR. The mean-seed JARVIS Spearman correlation with global residual magnitude is{f(rho['value'])}, CI[{f(rho['ci95_low'])},{f(rho['ci95_high'])}]; count adjustment does not materially change it. MP is approximately0.00294. Large corrections are not synonymous with larger accuracy gains. A zero-crossing interval does not prove exact absence of association.

## 13. Duplicate-structure sensitivity
All5572 official test members are retained. Excluding24 known exact Train/Test overlaps only in sensitivity analyses leaves5548; the global correlation becomes{f(rhos['value'])} and the Layer2-minus-Layer4 share contrast{f(L24s['mean'])}. Main directions remain stable. This does not make the original split leakage-free, and exact hashes do not exhaust near-equivalence checks.

## 14. Replication matrix
{grades}

Population environment replication is NOT_COMPARABLE because sampling differs. All negative, partial and non-comparable findings are retained rather than relabeled as successes.

## 15. Statistical limits
Material resampling retains the same crystal's three seeds, layers and paired predictions. The16716 rows are not independent materials. Intervals condition on three fitted models and do not provide a precise training-seed population test. Internal message units, chemistry, graph coverage and optimization budgets differ; cross-dataset figures therefore compare trends and within-crystal normalization rather than absolute residual scales.

## 16. Contribution suitable for CMS
SUPPORTED contributions include a source-grounded definition of the effective residual, a verified periodic-edge mapping, cross-dataset descriptive distance/depth patterns and explicit negative evidence constraining interpretation. Architectural novelty still requires literature and properly controlled ablations; no first-in-literature or publication guarantee is claimed.

## 17. Unsupported claims
The analysis does not establish causal mediation, a universal peak layer, significant accuracy superiority, or complete fairness of every historical ablation. DR has146240 extra parameters; capacity and conditional radial information are not separated by the main baseline comparison. Best-Validation and Final500 ablations cannot be silently merged.

## 18. Main-text and supplement recommendations
Prioritize normalized cross-dataset radial/layer figures and the error-association figure in the main text. Put exact coverage, full layer-distance/head statistics, seed consistency and the368-crystal environment analysis in the supplement. Retain the non-replication of Layer2-minus-Layer0 sign heterogeneity in the main narrative.

## 19. Bandgap and minimal follow-up
An independently authorized Bandgap study is worthwhile to distinguish generic geometric trends from property-dependent depth allocation. Reuse raw-structure coordination descriptors and the same frozen sample when identities match; do not reuse FE residuals or normalizers. First check the BG Final300 identity and CPU tensor/edge semantics. No BG analysis or GPU task was started here.

## 20. Conclusion and delivery
The technical analysis chain is complete, including adverse evidence. The strongest supported interpretation is distance-dependent learned message correction with robust short-range enhancement, a reproducible Layer2-over-Layer4 tendency, non-universal exact layer ranking and weak global accuracy association. Environmental relations remain conditional, exploratory sample findings. LITE contains reports, statistics, figures, audits and code; FULL additionally contains the two original collection Parquets. Scientific, Ubuntu-package and Windows-transfer acceptance are separate facts. The external final delivery receipt records actual Windows transfer verification.
'''
 text('MP_JARVIS_CROSS_DATASET_MECHANISM_SUMMARY_EN.md',english)
 mainreport=f'''# JARVIS FE机制分析正式报告

**JARVIS_FE_MECHANISM_FINAL_PASS**：技术完成，含未复现和不可比结论，不等于所有假设获支持。

原run完整：5572晶体×3Seed×5层=83580单元；几何1412636行、物理边734636行、残差11019540行。模型与数据保持只读。本次恢复保留原analysis目录，直接复用既有全量统计、独立复算和368晶体CrystalNN，没有重新抽样或模型forward。

短距[0,1.5)覆盖431晶体，其晶体等权范数{f(short['mean'])}、归一化响应{f(shortnorm['mean'])}；同420晶体对照[2.5,3)的归一化差{f(matched['mean'])}，区间为正。五层均保持短距增强。Layer2−Layer4份额差{f(L24['mean'])}，三Seed同方向；Layer2−Layer0在JARVIS全正，与MP Seed123负值不一致。峰层1/1/3不复现MP的0/2/2。

整体残差与误差改善Spearman{f(rho['value'])}，CI跨零；排除24重叠后{f(rhos['value'])}。较大修正不表示更大性能收益。环境样本368/368、4276原子全部成功，但短接触材料明显过采样，不能宣称全5572配位分析。CN与层差的负关联及键长CV与幅度的正关联仅为控制协变量后的探索结果。

{fig('FIG_JARVIS_RADIAL_RESPONSE')}{fig('FIG_JARVIS_LAYER_RESPONSE')}{fig('FIG_JARVIS_ERROR_ASSOCIATION')}

完整方法、二十项综合讨论、性能表、限制与正文/补充建议见同目录中文与英文跨库总结。所有4416个性能关联、896个环境主关联、128个完整分层补充关联、负结果及敏感性均保留。

技术状态：JARVIS_FE_COLLECTION_FINAL_AUDIT_PASS；JARVIS_FE_RADIAL_ANALYSIS_PASS；JARVIS_FE_LAYER_ANALYSIS_PASS；JARVIS_FE_ENVIRONMENT_ANALYSIS_PASS；MP_JARVIS_CROSS_DATASET_REVIEW_PASS。Ubuntu打包和Windows复制另以终态交付凭据记录，不能用技术状态替代复制验证。
'''+sources
 text('JARVIS_FE_MECHANISM_FINAL_REPORT.md',mainreport)
 text('JARVIS_FE_RADIAL_REPORT.md',mainreport.split('完整方法')[0]+'\n全部距离箱、晶体等权/边加权、覆盖和共同材料比较见径向两CSV，远距低覆盖不作稳定机制判断。\n')
 text('JARVIS_FE_LAYER_REPORT.md',f'# JARVIS FE层级响应\n\nJARVIS_FE_LAYER_ANALYSIS_PASS\n\nLayer2−Layer4份额差{f(L24["mean"])}，三Seed均正。Layer2−Layer0三Seed均正，未复现MP的符号异质性；最大层1/1/3。\n'+fig('FIG_JARVIS_LAYER_RESPONSE')+fig('FIG_JARVIS_LAYER_DISTANCE_HEATMAP'))
 text('JARVIS_FE_ENVIRONMENT_REPORT.md',f'# JARVIS FE精简局部环境\n\nJARVIS_FE_ENVIRONMENT_ANALYSIS_PASS\n\n预定义368晶体、4276原子全部成功。六分层名单SHA保持不变；不是5572全量CrystalNN。控制六变量后CN—层差ρ={f(cnl["value"])}，键长CV—幅度ρ={f(cv["value"])}；均为样本探索关联，不作因果或总体复现。完整分层补充表采用v2，原表保留。\n'+fig('FIG_JARVIS_LOCAL_ENVIRONMENT'))
 dictionary='''# 数据字典与统计口径

原始DIRECTED_EDGE_GEOMETRY.parquet主键(test_index,edge_row)，1,412,636行；EDGE_LAYER_RESIDUALS.parquet主键(seed,test_index,layer_id,edge_row)，11,019,540行。83580是覆盖单元数，不是Parquet边行数。几何每晶体只保存一次，residual含3Seed×5层。physical_analysis=origin1、正距离、非零移自环；人工/混合边保留几何而不进入主响应。

r_archive_angstrom=原未舍入晶格距离，r_angstrom=实际图舍入晶格的独立float64复算距离，r_model_fp32=实际RBF输入。src_atom/dst_atom与shift_a/b/c绑定原子次序和目标镜像，所有有向重数保留。距离Å；delta_norm/base_norm是同一DR层512维消息L2，内部单位；ratio为其比值。分母须严格大于同晶体同层正范数中位数的0.001倍，其他null且ratio_valid=false，不加epsilon。四头保留delta_l2/base_l2、signed mean、maxabs，不保存方向，因此不能恢复向量抵消。

PER_CRYSTAL_LAYER_FEATURES.parquet 83,580行；LAYER_DISTANCE 835,800行；HEAD_FEATURES 334,320行；RADIAL_FEATURES 183,876行（含bin_id=-1全距离及十箱）。层-1表示先同边五层范数平均再按箱聚合，不是先对五层向量求平均。head_id=-1为整层。delta_*与ratio_*为晶体内边分布均值/中位数/样本SD/分位数；base_mean为匹配主干。layer_norm_share为同晶体该层均值占五层均值之和；delta_within_crystal_normalized为箱均值/该晶体全距离均值（层级时同层，径向时五层平均）。

JARVIS_FE_*SUMMARY/RESPONSE表主统计晶体等权；edge_weighted_mean为独立敏感性。seed=three_seed_mean先同材料三Seed平均；相关表则是各Seed系数的均值，不把三Seed行拼成独立材料。scope=all_materials保留5572；exclude24_train_overlap仅辅助5548。所有正式性能仍用原5572。CI为999次材料级重采样，固定现有模型；不是训练Seed总体显著性。距离箱[0,1.5),[1.5,2),[2,2.5),[2.5,3),[3,3.5),[3.5,4),[4,5),[5,6),[6,8),[8,+∞)。<20覆盖材料不报稳定CI或关联，保留描述。

improvement=AE_A0−AE_DR，正值DR更准，eV/atom。JARVIS取Stage08共同raw64；MP取冻结Stage0配对。所有探索性系数及空/负值保留，未做多重比较校正。环境关联分层样本368，inclusion_weight=N_h/n_h仅用于明确设计加权描述；v2补充分层Bootstrap保持各层n_h与同材料三Seed，旧经验混合Bootstrap结果也保留。NOT_COMPARABLE不等于计算失败，表示该总体复现说法证据不足。

MP引用Seed123/42/2025，JARVIS123/42/3407。跨库只比较可追溯趋势、份额和归一化响应；内部原始L2不直接跨库当物理量比较。SOURCE_INDEX与SHA清单给出每个原始、衍生及交付文件的来源。
'''
 text('DATA_DICTIONARY.md',dictionary)
 # Source hashes for authoritative original files, including MP tables newly read for comparison.
 original={str(q):sha(q)for q in [R/'08_jarvis_fe_final500_pair_audit/A0_DR_SEED_PAIRED_METRICS.csv',R/'00_frozen_evidence/EXPERIMENT_SUMMARY.csv',
  R/'02_layer_response/PER_CRYSTAL_LAYER_FEATURES.parquet',R/'02_layer_response/PER_CRYSTAL_LAYER_DISTANCE.parquet',R/'03_local_environment/CRYSTAL_ENVIRONMENT_FEATURES.csv']}
 for n,h in read(Path(audit['source_run'])/'COLLECTION_COMPLETE.json')['files'].items():assert sha(Path(audit['source_run'])/n)==h
 versions={n:md.version(n)for n in ['numpy','pandas','scipy','pyarrow','matplotlib']};versions['pymatgen_isolated']='2024.11.13'
 dump('CPU_DEPENDENCY_VERSIONS.json',versions)
 acceptance=dict(status='JARVIS_FE_MECHANISM_FINAL_PASS',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  collection='JARVIS_FE_COLLECTION_FINAL_AUDIT_PASS',radial='JARVIS_FE_RADIAL_ANALYSIS_PASS',layer='JARVIS_FE_LAYER_ANALYSIS_PASS',environment='JARVIS_FE_ENVIRONMENT_ANALYSIS_PASS',
  cross_dataset='MP_JARVIS_CROSS_DATASET_REVIEW_PASS',independent_validation='JARVIS_FE_INDEPENDENT_STATISTICAL_VALIDATION_PASS',paper_figures='PAPER_FIGURES_VISUAL_ACCEPTANCE_PASS',
  seeds=[123,42,3407],crystals=5572,seed_crystal_layer_units=83580,raw_geometry_rows=1412636,raw_residual_rows=11019540,
  environment_selected_and_complete=368,environment_atoms=4276,sample_sha256=sha(O/'ENVIRONMENT_SAMPLE_FROZEN.csv'),figures_PNG_PDF=9,
  technical_pass_does_not_mean_all_hypotheses_replicated=True,replication_grade_counts=cross['grade_counts'],
  negative_results=['Layer2-Layer0 sign heterogeneity NOT_REPLICATED','Exact peak/order PARTIALLY_REPLICATED','Global response/performance correlation weak with zero-crossingCI',
   'JARVIS Seed3407 performance RMSE worse','Sample environment vs fullMP population NOT_COMPARABLE'],
  bootstrap_cluster='unique material with all3seed/layer records kept together; environment supplement stratified',overlap_sensitivity_excluded=24,original_test_rows_removed=0,
  GPU_used_in_this_CPU_analysis=False,new_model_forward=False,original_frozen_assets_modified=False,original_source_files=original,
  Ubuntu_package_and_Windows_delivery='Separate acceptance facts; see external final delivery receipt',next_experiment_started=False)
 dump('JARVIS_FE_MECHANISM_FINAL_ACCEPTANCE.json',acceptance)
 # Seal all scientific outputs, excluding caches, rendering intermediates and mutable delivery receipts.
 files=[q for q in sorted(O.rglob('*'))if q.is_file()and not any(part in ['runtime_plot_config','visual_qa','__pycache__']for part in q.relative_to(O).parts)and q.name not in ['ARTIFACT_INDEX.json','SHA256SUMS']]
 index={str(q.relative_to(O)):{'path':str(q),'bytes':q.stat().st_size,'sha256':sha(q)}for q in files}
 dump('ARTIFACT_INDEX.json',dict(root=str(O),status=acceptance['status'],files=index,exclusions='Plot cache, PDF-rendering QA PNG intermediates, index self and checksum self; final PNG/PDF included.'))
 files.append(O/'ARTIFACT_INDEX.json')
 text('SHA256SUMS',''.join(sha(q)+'  '+str(q.relative_to(O))+'\n'for q in sorted(files)))
 print('JARVIS_FE_MECHANISM_FINAL_PASS','scientific_files_sealed',len(files),'figures',9,flush=True)
if __name__=='__main__':main()
