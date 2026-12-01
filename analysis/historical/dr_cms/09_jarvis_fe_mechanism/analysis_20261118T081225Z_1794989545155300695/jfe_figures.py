"""Paper figures from completed CPU statistics only. No recomputation of models."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg');sys.dont_write_bytecode=True
from pathlib import Path
O=Path(sys.argv[1]);os.environ['MPLCONFIGDIR']=str(O/'runtime_plot_config')
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
 'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'grid.linewidth':.4})
F=O/'figures';F.mkdir(exist_ok=False);records=[]
COLORS={'123':'#0072B2','42':'#D55E00','3407':'#009E73','three_seed_mean':'#222222'}
DATA_COLORS={'MP':'#0072B2','JARVIS FE':'#CC79A7'}
LABELS=['0-1.5','1.5-2','2-2.5','2.5-3','3-3.5','3.5-4','4-5','5-6','6-8','8+']
def read(n):return pd.read_csv(O/n)
def footer(fig,text):fig.text(.08,.025,text,fontsize=6.6,ha='left',va='bottom',linespacing=1.4)
def finish(fig,name,sources,description):
 for ext in ['png','pdf']:
  p=F/(name+'.'+ext);assert not p.exists();fig.savefig(p,bbox_inches='tight',facecolor='white')
 records.append(dict(figure=name,description=description,source_files={n:hashlib.sha256((O/n).read_bytes()).hexdigest()for n in sources},
   PNG=str(F/(name+'.png')),PDF=str(F/(name+'.pdf')),statistical_unit='Unique crystal; same material all3 seeds clustered',
   uncertainty='999 material bootstrap percentile95% unless explicitly stated no interval',source_collection='Frozen JARVIS FE run20261118T075050Z'))
 plt.close(fig)
def lines(ax,d,xcol='bin_id',ylabel='',seeds=None):
 seeds=seeds or ['123','42','3407','three_seed_mean']
 for seed in seeds:
  q=d[d.seed.astype(str)==seed].sort_values(xcol);x=q[xcol].to_numpy();y=q['mean'].to_numpy()
  ax.plot(x,y,'o-',ms=3,lw=1.5 if seed=='three_seed_mean' else 1,label='3-seed mean'if seed=='three_seed_mean'else'Seed '+seed,color=COLORS[seed])
  if seed=='three_seed_mean':ax.fill_between(x,q.ci95_low.to_numpy(dtype=float),q.ci95_high.to_numpy(dtype=float),color=COLORS[seed],alpha=.12)
 ax.set_ylabel(ylabel)
def main():
 radial=read('JARVIS_FE_RADIAL_DISTANCE_BINS.csv');radial=radial[(radial.scope=='all_materials')&(radial.bin_id>=0)]
 layer=read('JARVIS_FE_LAYER_RESPONSE_SUMMARY.csv');layer=layer[layer.scope=='all_materials']
 ld=read('JARVIS_FE_LAYER_DISTANCE_RESPONSE.csv');ld=ld[ld.scope=='all_materials']
 common='Crystal weighted;3 fitted seeds (123,42,3407). Shading/bars:95% material bootstrap,999 draws; not seed-population inference.'
 fig,ax=plt.subplots(2,1,figsize=(7.1,6.1),sharex=True);fig.subplots_adjust(bottom=.17,hspace=.28)
 lines(ax[0],radial[radial.response=='delta_mean'],ylabel=r'Mean $\|\Delta m\|_2$ (message units)')
 lines(ax[1],radial[radial.response=='ratio_mean'],ylabel=r'Mean $\|\Delta m\|_2/\|m\|_2$')
 ax[0].set_title('JARVIS FE: distance-dependent gated residuals');ax[0].legend(ncol=4,frameon=False)
 ax[1].set_xticks(range(10),LABELS);ax[1].set_xlabel('Physical model-edge distance bin (A; left inclusive)')
 footer(fig,common+'\nBin crystal counts differ; all10 bins shown. Coverage in companion figure. Source: JARVIS_FE_RADIAL_DISTANCE_BINS.csv.')
 finish(fig,'FIG_JARVIS_RADIAL_RESPONSE',['JARVIS_FE_RADIAL_DISTANCE_BINS.csv'],'Actual gated correction and matched backbone ratio, all bins')
 q=radial[(radial.response=='delta_mean')&(radial.seed=='three_seed_mean')].sort_values('bin_id')
 fig,ax=plt.subplots(2,1,figsize=(7.1,5.8),sharex=True);fig.subplots_adjust(bottom=.19,hspace=.35)
 ax[0].bar(q.bin_id,q.crystals,color='#0072B2');ax[0].set_ylabel('Covered crystals');ax[0].set_title('JARVIS FE: physical-edge coverage,5572 crystals')
 for x,y in zip(q.bin_id,q.crystals):ax[0].text(x,y+65,str(y),ha='center',fontsize=7)
 ax[0].set_ylim(0,6300)
 edges=q.physical_edges_per_seed.to_numpy();ax[1].bar(q.bin_id,edges,color='#009E73');ax[1].set_yscale('log');ax[1].set_ylabel('Directed physical edges (log)')
 for x,y in zip(q.bin_id,edges):
  if y>0:ax[1].text(x,y*1.12,f'{int(y):,}',ha='center',fontsize=6.5,rotation=25)
 ax[1].set_ylim(1,max(edges)*3);ax[1].set_xticks(range(10),LABELS);ax[1].set_xlabel('Distance bin (A)')
 footer(fig,'Counts refer to common geometry, not3 independent copies. Total physical edges734,636; all directed rows retained.\nNo uncertainty band for exact coverage counts. Source: JARVIS_FE_RADIAL_DISTANCE_BINS.csv.')
 finish(fig,'FIG_JARVIS_RADIAL_COVERAGE',['JARVIS_FE_RADIAL_DISTANCE_BINS.csv'],'Exact crystal and directed-edge coverage; no statistical independence assigned to edges')
 fig,ax=plt.subplots(2,2,figsize=(7.1,6.3));fig.subplots_adjust(bottom=.18,wspace=.4,hspace=.45)
 for a,feature,label in [(ax[0,0],'delta_mean',r'Mean $\|\Delta m\|_2$ (message units)'),(ax[0,1],'ratio_mean','Mean residual/backbone ratio'),(ax[1,0],'layer_norm_share','Within-crystal layer share')]:
  lines(a,layer[layer.response==feature],xcol='layer_id',ylabel=label);a.set_xticks(range(5));a.set_xlabel('Layer ID (zero based)')
 ax[0,0].set_title('A  Absolute correction');ax[0,1].set_title('B  Relative correction');ax[1,0].set_title('C  Scale-normalized layer allocation')
 h=read('JARVIS_FE_HEAD_RESPONSE_SUMMARY.csv');h=h[(h.response=='head_energy_share')&(h.seed=='three_seed_mean')].pivot(index='layer_id',columns='head_id',values='mean')
 im=ax[1,1].imshow(h.to_numpy(),vmin=0,vmax=1,cmap='viridis',aspect='auto');ax[1,1].set_xticks(range(4));ax[1,1].set_yticks(range(5));ax[1,1].set_xlabel('Head position');ax[1,1].set_ylabel('Layer ID');ax[1,1].set_title('D  Mean head energy share')
 for i in range(5):
  for j in range(4):ax[1,1].text(j,i,f'{h.iloc[i,j]:.2f}',ha='center',va='center',color='white'if h.iloc[i,j]<.5 else'black',fontsize=7)
 fig.colorbar(im,ax=ax[1,1],fraction=.04);ax[0,0].legend(fontsize=6,ncol=2,frameon=False)
 footer(fig,common+'\nN=5572 per layer. PanelD is descriptive, no interval; head IDs are positions, not identified functions across seeds.\nSources: layer/head response summary CSV; raw absolute magnitudes are not cross-dataset physical units.')
 finish(fig,'FIG_JARVIS_LAYER_RESPONSE',['JARVIS_FE_LAYER_RESPONSE_SUMMARY.csv','JARVIS_FE_HEAD_RESPONSE_SUMMARY.csv'],'Five-layer absolute/relative responses and head allocation')
 q=ld[(ld.response=='delta_within_crystal_normalized')&(ld.seed=='three_seed_mean')];pivot=q.pivot(index='layer_id',columns='bin_id',values='mean').reindex(columns=range(10))
 fig,ax=plt.subplots(figsize=(7.1,4.3));fig.subplots_adjust(bottom=.26);im=ax.imshow(pivot.to_numpy(),aspect='auto',cmap='magma',vmin=0)
 for i in range(5):
  for j in range(10):
   v=pivot.iloc[i,j];nn=int(q[(q.layer_id==i)&(q.bin_id==j)].crystals.iloc[0]);ax.text(j,i,(f'{v:.2f}'if np.isfinite(v)else'NA')+('*'if nn<20 else''),ha='center',va='center',fontsize=6.8,color='white'if v<2.4 else'black')
 ax.set_xticks(range(10),LABELS,rotation=25);ax.set_yticks(range(5),['Layer'+str(i)for i in range(5)]);ax.set_xlabel('Distance bin (A)');ax.set_title('JARVIS FE: within-crystal normalized layer-distance response')
 cb=fig.colorbar(im,ax=ax,pad=.02);cb.set_label('Bin mean / same-layer all-distance mean')
 footer(fig,'Crystal-weighted mean of within-crystal ratios;3 seeds. * fewer than20 covered crystals; descriptive only.\nHeatmap shows means;95% material-bootstrap intervals and exact coverage in source CSV, not an edge-level CI.\nSource: JARVIS_FE_LAYER_DISTANCE_RESPONSE.csv. All five layer IDs are zero based.')
 finish(fig,'FIG_JARVIS_LAYER_DISTANCE_HEATMAP',['JARVIS_FE_LAYER_DISTANCE_RESPONSE.csv'],'Dimensionless distance response within each layer, sparse bins flagged')
 cons=read('JARVIS_FE_SEED_CONSISTENCY.csv');cons=cons[cons.feature=='delta_mean'];pairs=[(123,42),(123,3407),(42,3407)]
 fig,ax=plt.subplots(1,2,figsize=(7.1,3.9));fig.subplots_adjust(bottom=.29,wspace=.4)
 matrices=[]
 for a,b in pairs:
  q=cons[(cons.category=='radial')&(cons.seed_a==a)&(cons.seed_b==b)].set_index('bin_id');matrices.append([q.loc[i,'spearman_rho']for i in range(10)])
 image=ax[0].imshow(np.array(matrices),vmin=-1,vmax=1,cmap='coolwarm',aspect='auto');ax[0].set_xticks(range(10),LABELS,rotation=60);ax[0].set_yticks(range(3),[f'{a}/{b}'for a,b in pairs]);ax[0].set_title('A  Crystal ranking by distance');ax[0].set_ylabel('Training-seed pair')
 matrix=[]
 for a,b in pairs:
  q=cons[(cons.category=='layer')&(cons.bin_id==-1)&(cons.seed_a==a)&(cons.seed_b==b)].set_index('layer_id');matrix.append([q.loc[i,'spearman_rho']for i in range(5)])
 image=ax[1].imshow(matrix,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto');ax[1].set_xticks(range(5));ax[1].set_yticks(range(3),[f'{a}/{b}'for a,b in pairs]);ax[1].set_xlabel('Layer ID');ax[1].set_title('B  All-distance crystal ranking')
 fig.colorbar(image,ax=ax[1],fraction=.06,label='Spearman rho')
 footer(fig,'Descriptive rank correlations, not3-seed population inference; no CI shown. Grey/missing cells: <20 materials.\nLayerN=5572; distance-specificN varies (coverage figure). Source: JARVIS_FE_SEED_CONSISTENCY.csv.')
 finish(fig,'FIG_JARVIS_SEED_CONSISTENCY',['JARVIS_FE_SEED_CONSISTENCY.csv'],'Cross-seed crystal-rank agreement, no unsupported uncertainty bands')
 assoc=read('JARVIS_FE_ERROR_ASSOCIATION.csv');assoc=assoc[(assoc.scope=='all_materials')&(assoc.method=='spearman')&(assoc.seed=='three_seed_mean')]
 specs=[('radial',-1,'delta_mean','Overall L2'),('radial',-1,'ratio_mean','Overall ratio')]+[('layer',i,'delta_mean',f'Layer{i} L2')for i in range(5)]+[('layer_contrast',2,'layer_norm_share','Layer2-4 share')]
 fig,axes=plt.subplots(1,2,figsize=(7.1,4.8),sharey=True);fig.subplots_adjust(bottom=.25,wspace=.13)
 for ax,adj,title in zip(axes,['unadjusted','controlled'],['Unadjusted','Atom/edge-count controlled']):
  bound=.12
  for y,(category,li,feature,label)in enumerate(specs):
   q=assoc[(assoc.category==category)&(assoc.feature==feature)]
   if category=='radial':q=q[q.bin_id==-1]
   else:q=q[q.layer_id==li]
   if category=='layer':q=q[q.bin_id==-1]
   if category=='layer_contrast':q=q[q.other_layer_id==4]
   q=q[q.adjustment==adj].iloc[0];bound=max(bound,1.1*abs(q.ci95_low),1.1*abs(q.ci95_high));ax.errorbar(q.value,y,xerr=[[q.value-q.ci95_low],[q.ci95_high-q.value]],fmt='o',color='#0072B2',capsize=2,ms=4)
  ax.axvline(0,color='black',lw=.8);ax.axvspan(-.1,.1,color='grey',alpha=.06);ax.set_xlim(-bound,bound);ax.set_xlabel('Spearman rho with AE_A0 - AE_DR');ax.set_title(title)
 axes[0].set_yticks(range(len(specs)),[x[3]for x in specs]);axes[0].invert_yaxis();axes[0].set_ylabel('Prespecified response feature')
 footer(fig,'N=5572 unique crystals,3 fitted seeds; point=mean seed coefficient, bars=95% material-cluster bootstrap(999).\nPositive improvement means DR better. Grey region |rho|<0.1 is descriptive, not an equivalence test.\nAll4416 exploratory results, including negative/null and24-overlap sensitivity, remain in JARVIS_FE_ERROR_ASSOCIATION.csv.')
 finish(fig,'FIG_JARVIS_ERROR_ASSOCIATION',['JARVIS_FE_ERROR_ASSOCIATION.csv'],'Prespecified response/performance association; all other comparisons retained in CSV')
 cross=read('MP_JARVIS_NORMALIZED_RADIAL.csv');cross=cross[cross.seed=='three_seed_mean'];fig,ax=plt.subplots(figsize=(7.1,4.5));fig.subplots_adjust(bottom=.26)
 for dataset,color in DATA_COLORS.items():
  q=cross[cross.dataset==dataset].sort_values('bin_id');ax.plot(q.bin_id,q['mean'],'o-',label=dataset,color=color);ax.fill_between(q.bin_id.to_numpy(),q.ci95_low.to_numpy(),q.ci95_high.to_numpy(),alpha=.15,color=color)
 ax.axhline(1,color='grey',ls=':',lw=1);ax.set_xticks(range(10),LABELS);ax.set_xlabel('Physical model-edge distance bin (A)');ax.set_ylabel('Bin L2 / same-crystal all-distance L2');ax.set_title('MP/JARVIS FE: distance trend replication');ax.legend(frameon=False)
 footer(fig,'Crystal weighted; MP4239 (seeds123,42,2025), JARVIS5572 (123,42,3407); bin coverage varies.\nDimensionless within-crystal normalization; absolute internal L2 is not directly compared.\n95% material-cluster bootstrap(999), fixed models. Source: MP_JARVIS_NORMALIZED_RADIAL.csv.')
 finish(fig,'FIG_MP_JARVIS_RADIAL_COMPARISON',['MP_JARVIS_NORMALIZED_RADIAL.csv'],'Cross-dataset normalized radial response only')
 cross=read('MP_JARVIS_NORMALIZED_LAYER.csv');cross=cross[cross.seed=='three_seed_mean'];contr=read('MP_JARVIS_LAYER_CONTRASTS.csv');fig,ax=plt.subplots(1,2,figsize=(7.1,4.6));fig.subplots_adjust(bottom=.28,wspace=.38)
 for dataset,color in DATA_COLORS.items():
  q=cross[cross.dataset==dataset].sort_values('layer_id');ax[0].plot(q.layer_id,q['mean'],'o-',label=dataset,color=color);ax[0].fill_between(q.layer_id.to_numpy(),q.ci95_low.to_numpy(),q.ci95_high.to_numpy(),alpha=.15,color=color)
  q=contr[(contr.dataset==dataset)&(contr.seed=='three_seed_mean')].set_index('layer_b')
  shift=-.08 if dataset=='MP'else .08
  for k,b in enumerate([4,0]):
   v=q.loc[b];ax[1].errorbar(k+shift,v['mean'],yerr=[[v['mean']-v.ci95_low],[v.ci95_high-v['mean']]],fmt='o',color=color,capsize=3,label=dataset if k==0 else None)
 ax[0].set_xlabel('Layer ID (zero based)');ax[0].set_ylabel('Within-crystal layer norm share');ax[0].set_title('A  Layer allocation');ax[0].set_xticks(range(5));ax[0].legend(frameon=False)
 ax[1].axhline(0,color='grey',lw=.8);ax[1].set_xticks([0,1],['Layer2 - Layer4','Layer2 - Layer0'],rotation=15);ax[1].set_ylabel('Difference in layer norm share');ax[1].set_title('B  Same-crystal paired contrast')
 footer(fig,'MP4239/JARVIS5572 crystals; each database keeps its own3 seeds.95% material-cluster bootstrap(999).\nPooled Layer2-0 positivity does not reproduce MP seed-sign heterogeneity; per-seed results retained in CSV.\nSources: MP_JARVIS_NORMALIZED_LAYER.csv, MP_JARVIS_LAYER_CONTRASTS.csv; no raw-L2 scale equivalence claimed.')
 finish(fig,'FIG_MP_JARVIS_LAYER_COMPARISON',['MP_JARVIS_NORMALIZED_LAYER.csv','MP_JARVIS_LAYER_CONTRASTS.csv'],'Normalized layer allocation with explicit seed-heterogeneity limitation')
 env=read('JARVIS_FE_ENVIRONMENT_FEATURES.csv');rad=pd.read_parquet(O/'PER_CRYSTAL_RADIAL_FEATURES.parquet');rad=rad[rad.bin_id==-1].groupby('test_index').delta_mean.mean()
 f=pd.read_parquet(O/'PER_CRYSTAL_LAYER_FEATURES.parquet');share=f.pivot(index='test_index',columns=['seed','layer_id'],values='layer_norm_share');delta=np.mean([share[s,2]-share[s,4]for s in [123,42,3407]],axis=0)
 dd=pd.Series(delta,index=share.index);env['mean_delta']=env.test_index.map(rad);env['contrast_share']=env.test_index.map(dd)
 fig,ax=plt.subplots(2,2,figsize=(7.1,6.4));fig.subplots_adjust(bottom=.19,wspace=.42,hspace=.43)
 bins=[0,2,4,6,8,12,50];centers=np.arange(6)
 raw=np.histogram(env.cn_mean,bins=bins)[0];weighted=np.histogram(env.cn_mean,bins=bins,weights=env.inclusion_weight)[0]
 ax[0,0].bar(centers-.18,raw/raw.sum(),.36,color='#0072B2',label='Sample');ax[0,0].bar(centers+.18,weighted/weighted.sum(),.36,color='#CC79A7',label='Design weighted')
 ax[0,0].set_xticks(centers,['0-2','2-4','4-6','6-8','8-12','12+'],rotation=30);ax[0,0].set_xlabel('Mean CN bin');ax[0,0].set_ylabel('Fraction');ax[0,0].set_title('A  Sampling composition');ax[0,0].legend(frameon=False,fontsize=7)
 for a,col,yl,title in [(ax[0,1],'mean_delta','Mean residual L2 (message units)','B  CN and response'),(ax[1,0],'contrast_share','Layer2 - Layer4 norm share','C  CN and layer allocation')]:
  for short,color in [(False,'#0072B2'),(True,'#D55E00')]:
   q=env[env.has_short==short];a.scatter(q.cn_mean,q[col],s=10,alpha=.55,color=color,label='<1.5 A contact'if short else'No <1.5 A contact',linewidths=0)
  a.set_xlabel('Mean CrystalNN coordination number');a.set_ylabel(yl);a.set_title(title)
 ax[0,1].legend(fontsize=6,frameon=False)
 corr=read('ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION.csv');corr=corr[(corr.seed=='three_seed_mean')&(corr.method=='spearman')&(corr.adjustment=='controlled')]
 specs=[('cn_mean','delta_mean','CN / L2'),('bond_cv','delta_mean','Bond CV / L2'),('cn_mean','layer_contrast','CN / L2-L4 share'),('bond_cv','improvement','Bond CV / improvement')]
 for y,(feature,target,label)in enumerate(specs):
  q=corr[(corr.feature==feature)&(corr.target==target)].iloc[0];ax[1,1].errorbar(q.value,y,xerr=[[q.value-q.ci95_low],[q.ci95_high-q.value]],fmt='o',color='#009E73',capsize=2)
 ax[1,1].set_yticks(range(4),[s[2]for s in specs],fontsize=7);ax[1,1].axvline(0,color='black',lw=.8);ax[1,1].set_xlabel('Controlled Spearman rho');ax[1,1].set_title('D  Sample-conditional associations');ax[1,1].invert_yaxis()
 footer(fig,'368 prespecified crystals,4276 sites; NOT full5572 CrystalNN. No failed structures. Sample selection is outcome independent.\nA uses frozen stratumN_h/n_h weights for population descriptive points (no CI); B/C are crystal scatter, no fitted causal line.\nD:95% within-stratum material-bootstrap CI(999), six controls, all3 seeds retained. Exploratory; not full-population replication.')
 finish(fig,'FIG_JARVIS_LOCAL_ENVIRONMENT',['JARVIS_FE_ENVIRONMENT_FEATURES.csv','ENVIRONMENT_STRATIFIED_BOOTSTRAP_ASSOCIATION.csv'],'Fixed sample environment descriptors and stratified conditional associations')
 (O/'FIGURE_SOURCE_INDEX.json').write_text(json.dumps(dict(figures=records,figure_count=len(records),PNG_PDF_pairs=9,fonts='DejaVu Sans, embedded TrueType PDF',model_forward=False),indent=2)+'\n')
 print('FIGURE_EXPORT_COMPLETE',len(records),flush=True)
if __name__=='__main__':main()
