"""CPU publication plots and objective, true-coordinate crystal case displays."""
import environment_analysis as a
from environment_analysis import HERE,S1,S2,ac,e
import numpy as np
import pandas as pd
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEEDS=('123','42','2025')
COLORS=('#236297','#198174','#a04446')
MARKERS=('o','s','^')
NAMES={'delta_mean':'Residual L2 (message units)','ratio_mean':'Residual L2 / backbone L2'}


def load(name):
    f=pd.read_csv(HERE/(name+'.csv'))
    if 'seed' in f:f.seed=f.seed.astype(str)
    return f


def save(name,fig):
    fig.savefig(HERE/(name+'.png'),dpi=300,facecolor='white')
    fig.savefig(HERE/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def heading(fig,title,second):
    fig.text(.10,.965,title,va='top',fontsize=15,weight='bold')
    fig.text(.10,.905,second,fontsize=9)


def cases():
    frame,p,layer,whole=a.joined()
    improvement=p.improvement.unstack('seed').reindex(columns=a.SEEDS).mean(axis=1)
    selected=[];used=set()
    def pick(kind,eligible,score):
        eligible=np.array([i for i in eligible if i not in used],dtype=int)
        ac.need(len(eligible)>0,'No unique representative for '+kind)
        i=min(eligible,key=lambda i:(float(score(i)),int(i)))
        selected.append((kind,int(i)));used.add(int(i))
    positive=improvement[improvement>0];negative=improvement[improvement<0]
    pick('typical_improvement',positive.index,lambda i:abs(improvement[i]-positive.median()))
    pick('near_zero',improvement.index,lambda i:abs(improvement[i]))
    pick('typical_degradation',negative.index,lambda i:abs(improvement[i]-negative.median()))
    bins=pd.read_csv(S1/'CRYSTAL_RADIAL_FEATURES.csv',usecols=['test_index','seed','layer_id','bin_id','delta_mean'])
    short=bins[bins.layer_id.eq(-1)&bins.bin_id.eq(0)].groupby('test_index').delta_mean.mean().dropna()
    high=short[short>=short.quantile(.90)]
    pick('short_high_response',high.index,lambda i:abs(short[i]-high.median()))
    stable=frame.groupby('cn_group').filter(lambda b:len(b)>=20)
    labels=[label for label in a.CN_LABELS if (stable.cn_group==label).any()]
    for kind,label in (('low_coordination',labels[0]),('high_coordination',labels[-1])):
        group=stable[stable.cn_group==label]
        pick(kind,group.index,lambda i:abs(frame.loc[i,'cn_mean']-group.cn_mean.median()))
    results=[];neighbors=[];selection=[]
    for kind,i in selected:
        v=ac.read_json(HERE/'structure_shards'/f'{i:04d}.json');atom=pd.DataFrame(v['atoms'])
        center=int(atom.nearest_distance_angstrom.idxmin()) if kind=='short_high_response' else int((atom.cn_integer-frame.loc[i,'cn_mean']).abs().idxmin())
        # DataFrame row indices equal frozen site indices by extraction audit.
        center=int(atom.loc[center,'atom_index'])
        selection.append(dict(case=kind,test_index=i,material_id=frame.loc[i,'material_id'],central_atom=center))
        for seed in a.SEEDS:
            metric=p.loc[seed,i];bylayer=layer[(layer.seed==seed)&layer.test_index.eq(i)].set_index('layer_id')
            results.append(dict(case=kind,test_index=i,material_id=frame.loc[i,'material_id'],formula=frame.loc[i,'formula'],
                atom_count=int(frame.loc[i,'atom_count']),cn_mean=float(frame.loc[i,'cn_mean']),central_atom=center,
                center_element=str(atom.loc[atom.atom_index.eq(center),'element'].item()),
                central_cn=int(atom.loc[atom.atom_index.eq(center),'cn_integer'].item()),
                nearest_distance=float(frame.loc[i,'nearest_min']),short_residual=float(short[i]) if i in short else None,
                seed=seed,layer0=float(bylayer.loc[0,'delta_mean']),layer2=float(bylayer.loc[2,'delta_mean']),layer4=float(bylayer.loc[4,'delta_mean']),
                matformer_ae=float(metric.ae_matformer),dr_ae=float(metric.ae_dr),improvement=float(metric.improvement)))
        for bond in v['neighbors']:
            if bond['center_atom']==center and bond['selected']:neighbors.append(dict(case=kind,**bond))
    a.csv('REPRESENTATIVE_CASES.csv',results);a.csv('CASE_COORDINATION_NEIGHBORS.csv',neighbors)
    e.write('CASE_SELECTION.json',dict(cases=selection,rules={
        'typical_improvement':'closest to median strictly positive three-seed mean improvement',
        'near_zero':'smallest absolute three-seed mean improvement',
        'typical_degradation':'closest to median strictly negative three-seed mean improvement',
        'short_high_response':'closest to median of the top decile of short-bin three-seed response',
        'low_coordination':'median CN within the lowest prespecified crystal-CN group with at least 20 materials',
        'high_coordination':'median CN within the highest prespecified crystal-CN group with at least 20 materials'},
        exclusions='Choose unused materials; ties resolved by frozen test_index',cases_support_population_inference=False))


def distributions():
    atoms=pd.read_parquet(HERE/'ATOM_ENVIRONMENT_FEATURES.parquet');crystals=load('CRYSTAL_ENVIRONMENT_FEATURES')
    atomic=atoms.cn_integer.value_counts(dropna=False).sort_index()
    records=[dict(cn=int(k) if pd.notna(k) else None,atoms=int(v)) for k,v in atomic.items()]
    a.csv('COORDINATION_DISTRIBUTION.csv',records)
    fig,axes=plt.subplots(1,2,figsize=(10,4.8));fig.subplots_adjust(left=.10,right=.98,top=.76,bottom=.16,wspace=.30)
    heading(fig,'Structure-derived coordination distributions',f'CrystalNN 2024.11.13 · {len(atoms):,} atomic sites, {len(crystals):,} crystals')
    x=np.array([r['cn'] for r in records if r['cn'] is not None]);y=np.array([r['atoms'] for r in records if r['cn'] is not None])
    axes[0].bar(x,y,color='#527da6');axes[0].set(xlabel='Atomic CN (maximum-probability integer)',ylabel='Atomic sites')
    axes[1].hist(crystals.cn_mean.dropna(),bins=[0,2,4,6,8,12,max(16,float(crystals.cn_mean.max())+1)],color='#468c7f',edgecolor='white')
    axes[1].set(xlabel='Crystal mean CN',ylabel='Crystals')
    for ax in axes:ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
    save('FIG_COORDINATION_DISTRIBUTION',fig)


def short_chemistry():
    chem=load('SHORT_DISTANCE_CHEMISTRY').head(12)
    fig,axes=plt.subplots(1,2,figsize=(10.8,5.6));fig.subplots_adjust(left=.10,right=.98,top=.75,bottom=.22,wspace=.30)
    heading(fig,'Chemistry of short model-graph contacts','31,356 directed pure-kNN rows below 1.5 Å · 738 crystals; periodic images retained')
    x=np.arange(len(chem));axes[0].bar(x,chem.directed_model_edges,color='#527da6')
    axes[0].set(ylabel='Directed model edges',title='Most frequent element pairs',xticks=x,xticklabels=chem.element_pair)
    axes[1].bar(x,100*chem.selected_destination_share,color='#468c7f')
    axes[1].set(ylabel='CrystalNN selected at recipient (%)',ylim=(0,105),xticks=x,xticklabels=chem.element_pair,
                title='Physical-neighbor overlap by periodic identity')
    for ax in axes:ax.tick_params(axis='x',labelrotation=45);ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
    fig.text(.10,.04,'Pairs are descriptive frequency groups. CrystalNN selection is evaluated separately from model graph membership.',fontsize=8)
    save('FIG_SHORT_DISTANCE_CHEMISTRY',fig)


def coordination_response():
    data=load('ENVIRONMENT_RESIDUAL_ASSOCIATION');data=data[data.analysis=='nested_atom_environment_response_all_layers']
    fig,axes=plt.subplots(1,2,figsize=(10,4.8));fig.subplots_adjust(left=.10,right=.98,top=.75,bottom=.22,wspace=.25)
    heading(fig,'Residual response within atomic coordination groups','Atoms averaged within crystal, then equal-weight crystals · fixed three seeds · all five layers')
    for ax,response in zip(axes,('delta_mean','ratio_mean')):
        for seed,color,marker,offset in zip((*SEEDS,'three_seed_mean'),(*COLORS,'#152238'),(*MARKERS,'D'),(-.17,0,.17,.28)):
            block=data[data.seed.eq(seed)&data.response.eq(response)].set_index('cn_group').reindex(a.CN_LABELS)
            x=np.arange(6)+offset;ax.plot(x,block.value,marker=marker,color=color,lw=.7,ms=4,label=f'Seed {seed}' if seed in SEEDS else 'Three-seed mean')
            ax.vlines(x,block.ci95_low,block.ci95_high,color=color,lw=1)
        ns=data[data.seed.eq('three_seed_mean')&data.response.eq(response)].set_index('cn_group').reindex(a.CN_LABELS).crystals
        ax.set(ylabel=NAMES[response],xlabel='Recipient atomic CN group',xticks=range(6),
               xticklabels=[f'{label}\nn={int(n)}' if pd.notna(n) else f'{label}\nn=0' for label,n in zip(a.CN_LABELS,ns)],ylim=(0,None))
        ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.53,.04),fontsize=8)
    fig.text(.10,.005,'95% whole-material bootstrap. A crystal may contribute to several atomic CN groups.',fontsize=8)
    save('FIG_COORDINATION_RESIDUAL_RESPONSE',fig)


def layer_response():
    data=load('ENVIRONMENT_LAYER_ASSOCIATION');data=data[data.analysis=='nested_atom_environment_response']
    palette=('#245683','#328a87','#d39a32','#9b4d75','#66778a')
    fig,axes=plt.subplots(2,3,figsize=(11,7),sharex=True,sharey='row');fig.subplots_adjust(left=.08,right=.98,top=.79,bottom=.20,wspace=.14,hspace=.24)
    heading(fig,'Layer response within recipient environments','Equal-weight crystals after within-environment atom means · 95% whole-material bootstrap')
    for col,seed in enumerate(SEEDS):
        for row,response in enumerate(('delta_mean','ratio_mean')):
            ax=axes[row,col]
            for l,color in enumerate(palette):
                block=data[data.seed.eq(seed)&data.response.eq(response)&data.layer_id.eq(l)].set_index('cn_group').reindex(a.CN_LABELS)
                x=np.arange(6);ax.plot(x,block.value,color=color,marker='o',ms=3,lw=.8,label=f'Layer {l}')
                ax.fill_between(x,block.ci95_low.to_numpy(dtype=float),block.ci95_high.to_numpy(dtype=float),color=color,alpha=.12)
            if row==0:ax.set_title(f'Seed {seed}',weight='bold',fontsize=10)
            if col==0:ax.set_ylabel(NAMES[response])
            if row==1:
                ns=data[data.seed.eq(seed)&data.response.eq(response)&data.layer_id.eq(0)].set_index('cn_group').reindex(a.CN_LABELS).crystals
                ax.set(xticks=range(6),xticklabels=[f'{label}\nn={int(n)}' if pd.notna(n) else f'{label}\nn=0' for label,n in zip(a.CN_LABELS,ns)],xlabel='Atomic CN group')
                ax.tick_params(axis='x',labelrotation=25,labelsize=7)
            ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.53,.04),fontsize=8)
    save('FIG_ENVIRONMENT_LAYER_RESPONSE',fig)


def error_improvement():
    data=load('ENVIRONMENT_ERROR_ASSOCIATION');data=data[data.analysis=='paired_group_performance']
    fig,axes=plt.subplots(1,2,figsize=(10,5.6));fig.subplots_adjust(left=.10,right=.98,top=.76,bottom=.23,wspace=.28)
    heading(fig,'Paired error improvement by structure environment','AE(Matformer) − AE(DR), eV/atom · equal crystals · 95% whole-material bootstrap')
    for ax,kind,labels in ((axes[0],'crystal_mean_CN',a.CN_LABELS),(axes[1],'model_short_contact',('short_absent','short_present'))):
        for seed,color,marker,offset in zip((*SEEDS,'three_seed_mean'),(*COLORS,'#152238'),(*MARKERS,'D'),(-.17,0,.17,.28)):
            block=data[data.seed.eq(seed)&data.group_kind.eq(kind)].set_index('group').reindex(labels)
            x=np.arange(len(labels))+offset;ax.plot(x,block.value,color=color,marker=marker,lw=.6,ms=4,label=f'Seed {seed}' if seed in SEEDS else 'Three-seed mean')
            ax.vlines(x,block.ci95_low,block.ci95_high,color=color,lw=1)
        ns=data[data.seed.eq('three_seed_mean')&data.group_kind.eq(kind)].set_index('group').reindex(labels).crystals
        ax.set(xticks=range(len(labels)),xticklabels=[f'{label}\nn={int(n)}' for label,n in zip(labels,ns)],ylabel='Paired MAE improvement (eV/atom)')
        ax.axhline(0,color='#9aa8b5',lw=.8);ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
        ax.set_xlabel('Crystal mean CN group' if kind=='crystal_mean_CN' else 'Any model physical contact below 1.5 Å')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.53,.035),fontsize=8)
    save('FIG_ENVIRONMENT_ERROR_IMPROVEMENT',fig)


def crystal_plot():
    selected=ac.read_json(HERE/'CASE_SELECTION.json')['cases'];_,records,_,_=e.parse_inputs()
    fig=plt.figure(figsize=(12,8));fig.subplots_adjust(left=.02,right=.98,top=.82,bottom=.11,wspace=.04,hspace=.28)
    heading(fig,'Representative periodic coordination environments','Objective case rules retain positive, near-zero and negative prediction outcomes')
    kinds={'typical_improvement':'Median positive improvement','near_zero':'Near-zero improvement','typical_degradation':'Median negative improvement',
           'short_high_response':'Short-contact high response','low_coordination':'Low-CN representative','high_coordination':'High-CN representative'}
    colors=plt.get_cmap('tab20')
    for k,case in enumerate(selected,1):
        i=case['test_index'];center=case['central_atom'];v=ac.read_json(HERE/'structure_shards'/f'{i:04d}.json')
        s=e.structure(records[i]);symbol=s[center].specie.symbol
        bonds=[b for b in v['neighbors'] if b['center_atom']==center and b['selected']]
        ax=fig.add_subplot(2,3,k,projection='3d');ax.view_init(elev=22,azim=35)
        ax.scatter([0],[0],[0],s=90,c=[colors(s[center].specie.Z%20)],edgecolor='black',linewidth=.9,depthshade=False)
        ax.text(0,0,.15,symbol,fontsize=8)
        vectors=[]
        for b in bonds:
            offset=np.array([b['shift_a'],b['shift_b'],b['shift_c']]);j=b['neighbor_atom']
            xyz=(s[j].frac_coords+offset-s[center].frac_coords)@s.lattice.matrix;vectors.append(xyz)
            periodic=bool(np.any(offset));color=colors(s[j].specie.Z%20)
            ax.plot([0,xyz[0]],[0,xyz[1]],[0,xyz[2]],color='#b34d4b' if b['distance_angstrom']<1.5 else '#99a4b0',lw=.9)
            ax.scatter([xyz[0]],[xyz[1]],[xyz[2]],s=45,facecolors='none' if periodic else [color],edgecolors=[color],linewidths=1.2,depthshade=False)
            ax.text(*xyz,s[j].specie.symbol,fontsize=6)
        limit=max(1.,float(np.max(np.abs(vectors)))*1.15) if vectors else 1.
        ax.set(xlim=(-limit,limit),ylim=(-limit,limit),zlim=(-limit,limit),xlabel='x (Å)',ylabel='y (Å)',zlabel='z (Å)')
        ax.set_box_aspect((1,1,1));ax.tick_params(labelsize=6,pad=0)
        ax.set_title(f"{case['material_id']} · {v['crystal']['formula']}\n{kinds[case['case']]} · site {center}, CN={len(bonds)}",fontsize=8.5,pad=2)
    fig.text(.10,.025,'Local Cartesian coordinates. Open markers are selected periodic images; red contacts are shorter than 1.5 Å.',fontsize=8)
    fig.text(.10,.005,'CrystalNN-selected contacts are displayed. Exact atom indices, image offsets, distances and case metrics are archived.',fontsize=8)
    save('FIG_REPRESENTATIVE_CRYSTALS',fig)


def figures():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                        'text.color':'#14223a','figure.facecolor':'white','axes.facecolor':'white'})
    cases();distributions();short_chemistry();coordination_response();layer_response();error_improvement();crystal_plot()
    print('ENVIRONMENT_PAPER_FIGURES_COMPLETE',flush=True)


if __name__=='__main__':figures()
