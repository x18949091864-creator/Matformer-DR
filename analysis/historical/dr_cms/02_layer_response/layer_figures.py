"""Static paper figures from the independently audited layer tables."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEEDS=('123','42','2025')
COLORS=('#236297','#198174','#a04446')
MARKERS=('o','s','^')
LAYER_COLORS=('#245683','#328a87','#d39a32','#9b4d75','#66778a')
FILTER='Positive-distance pure-kNN directed edges; periodic images retained'
UNIT='Equal-weight crystals; five frozen model layers (zero-based)'
UNCERTAINTY='95% material-cluster bootstrap; all three seed records retained'


def save(out,name,fig):
    fig.savefig(out/(name+'.png'),dpi=300,facecolor='white')
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def load(out,name):
    data=pd.read_csv(out/(name+'.csv'))
    if 'seed' in data:data['seed']=data.seed.astype(str)
    return data


def top(fig,title,note,third=True):
    fig.text(.09,.97,title,fontsize=15,weight='bold',va='top')
    fig.text(.09,.913,note,fontsize=8.5)
    if third:fig.text(.09,.876,FILTER,fontsize=8,color='#405067')


def points(ax,data,response,layer_key='layer_id',ci=True):
    for seed,color,marker,offset in zip((*SEEDS,'three_seed_mean'),(*COLORS,'#111d30'),(*MARKERS,'D'),(-.17,0,.17,.28)):
        part=data[(data.seed==seed)&(data.response==response)].sort_values(layer_key)
        x=part[layer_key].to_numpy()+offset;y=part['mean'].to_numpy()
        ax.plot(x,y,color=color,marker=marker,ms=4,lw=.7,label='Three-seed mean' if seed=='three_seed_mean' else f'Seed {seed}')
        if ci:ax.vlines(x,part.ci95_low,part.ci95_high,color=color,lw=1)
    ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)


def layer_response(out,summary):
    fig,axes=plt.subplots(1,2,figsize=(10,4.7));fig.subplots_adjust(left=.09,right=.98,bottom=.16,top=.77,wspace=.28)
    top(fig,'Radial residuals across the five layers','4,239 paired crystals per seed · '+UNCERTAINTY)
    for ax,r,label in zip(axes,('delta_mean','ratio_mean'),('Gated residual L2 (message units)','Residual L2 / backbone L2')):
        points(ax,summary,r)
        ax.set(xticks=range(5),xlabel='Layer ID',ylabel=label,ylim=(0,None))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.51,.025),fontsize=8)
    save(out,'FIG_LAYER_RESPONSE',fig)


def distance_heatmap(out,distance):
    fig,axes=plt.subplots(2,1,figsize=(10,6.7));fig.subplots_adjust(left=.09,right=.89,top=.79,bottom=.14,hspace=.30)
    top(fig,'Layer and distance response','Equal-weight covered crystals · Seeds 123 / 42 / 2025 averaged · five layers')
    coverage=distance[(distance.seed=='three_seed_mean')&distance.response.eq('delta_mean')&distance.layer_id.eq(0)].sort_values('bin_id')
    ticks=[f'{str(v).replace("inf","∞")}\nn={int(n):,}' for v,n in zip(coverage.bin_id.map(lambda i:bin_label(i)),coverage.crystals)]
    for ax,r,title in zip(axes,('delta_mean','ratio_mean'),('Residual L2 (message units)','Residual L2 / backbone L2')):
        matrix=distance[(distance.seed=='three_seed_mean')&distance.response.eq(r)].pivot(index='layer_id',columns='bin_id',values='mean')
        v=matrix.to_numpy();masked=np.ma.masked_invalid(v)
        cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#f1f3f6')
        image=ax.imshow(masked,aspect='auto',vmin=0,cmap=cmap)
        for (i,j),value in np.ndenumerate(v):
            if np.isfinite(value):ax.text(j,i,f'{value:.0f}' if r=='delta_mean' else f'{value:.2f}',ha='center',va='center',fontsize=8,color='white' if value<np.nanmax(v)*.6 else '#101722')
            else:ax.text(j,i,'—',ha='center',va='center',fontsize=9,color='#687080')
        ax.set(yticks=range(5),yticklabels=[f'L{i}' for i in range(5)],ylabel='Layer ID',xticks=range(10),xticklabels=ticks)
        ax.set_title(title,loc='left',fontsize=10,weight='bold');ax.tick_params(axis='x',labelsize=8)
        fig.colorbar(image,ax=ax,fraction=.025,pad=.02)
    axes[0].tick_params(axis='x',labelbottom=False)
    axes[-1].set_xlabel('Physical edge distance (Å); n is the number of covered crystals')
    fig.text(.09,.035,'Descriptive means. Material-bootstrap intervals and robust summaries are provided in LAYER_DISTANCE_RESPONSE.csv.',fontsize=8)
    save(out,'FIG_LAYER_DISTANCE_HEATMAP',fig)


def bin_label(i):
    bounds=[0,1.5,2,2.5,3,3.5,4,5,6,8,float('inf')]
    return f'[{bounds[int(i)]:g}, {bounds[int(i)+1]:g})'


def distance_curves(out,distance):
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey='row')
    fig.subplots_adjust(left=.08,right=.98,top=.80,bottom=.20,hspace=.20,wspace=.13)
    top(fig,'Layer distance curves within each seed','Equal-weight covered crystals · '+UNCERTAINTY)
    for c,s in enumerate(SEEDS):
        for row,r in enumerate(('delta_mean','ratio_mean')):
            ax=axes[row,c]
            for l,color in enumerate(LAYER_COLORS):
                d=distance[(distance.seed==s)&distance.layer_id.eq(l)&distance.response.eq(r)].sort_values('bin_id')
                x=d.bin_id.to_numpy();y=d['mean'].to_numpy()
                ax.plot(x,y,marker='o',ms=2.5,lw=.8,color=color,label=f'Layer {l}')
                ax.fill_between(x,d.ci95_low.to_numpy(),d.ci95_high.to_numpy(),color=color,alpha=.10,lw=0)
            if row==0:ax.set_title(f'Seed {s}',fontsize=10,weight='bold')
            ax.set_ylim(bottom=0);ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
            if c==0:ax.set_ylabel('Residual L2 (message units)' if row==0 else 'Residual L2 / backbone L2')
            if row==1:
                counts=distance[(distance.seed==s)&distance.layer_id.eq(0)&distance.response.eq(r)].sort_values('bin_id').crystals.to_numpy()
                ax.set(xticks=range(10),xticklabels=[f'{bin_label(i)}\nn={int(n):,}' for i,n in enumerate(counts)],xlabel='Distance (Å)')
                ax.tick_params(axis='x',labelrotation=55,labelsize=6.5)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=5,loc='lower center',bbox_to_anchor=(.51,.025),frameon=False,fontsize=8)
    save(out,'FIG_LAYER_DISTANCE_BY_SEED',fig)


def seed_consistency(out,consistency):
    fig,axes=plt.subplots(1,2,figsize=(10,4.7));fig.subplots_adjust(left=.09,right=.98,bottom=.17,top=.77,wspace=.22)
    top(fig,'Cross-seed crystal ranking within each layer','4,239 common crystals · descriptive Spearman rank agreement')
    subset=consistency[consistency.bin_id==-1]
    for ax,r,title in zip(axes,('delta_mean','ratio_mean'),('Absolute response','Relative response')):
        for (a,b),color,marker in zip(((123,42),(123,2025),(42,2025)),COLORS,MARKERS):
            d=subset[subset.response.eq(r)&subset.seed_a.eq(a)&subset.seed_b.eq(b)].sort_values('layer_id')
            ax.plot(d.layer_id,d.spearman_rho,color=color,marker=marker,label=f'{a} / {b}')
        ax.set(xticks=range(5),xlabel='Layer ID',ylabel='Spearman ρ',ylim=(-1.05,1.05),title=title)
        ax.axhline(0,color='#9ba8b6',lw=.7);ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.025),frameon=False)
    save(out,'FIG_LAYER_SEED_CONSISTENCY',fig)


def paired(out,pairs):
    fig,axes=plt.subplots(2,2,figsize=(9,6.5),sharex=True)
    fig.subplots_adjust(left=.11,right=.98,top=.79,bottom=.17,hspace=.36,wspace=.28)
    top(fig,'Paired contrasts of layer response','4,239 same-crystal contrasts · '+UNCERTAINTY)
    for c,(a,b) in enumerate(((2,4),(2,0))):
        for row,r in enumerate(('delta_mean','ratio_mean')):
            ax=axes[row,c];block=pairs[(pairs.layer_a==a)&(pairs.layer_b==b)&pairs.response.eq(r)]
            for j,(s,color,m) in enumerate(zip((*SEEDS,'three_seed_mean'),(*COLORS,'#111d30'),(*MARKERS,'D'))):
                d=block[block.seed==s].iloc[0]
                ax.vlines(j,d.ci95_low,d.ci95_high,color=color,lw=1.4)
                ax.scatter(j,d['mean'],color=color,marker=m,s=25)
            ax.set_title(f'Layer {a} − Layer {b}',loc='left',fontsize=11)
            ax.axhline(0,color='#9ba8b6',lw=.7);ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
            ax.set(xticks=range(4),xticklabels=['123','42','2025','Mean'],ylabel='Δ residual L2 (message units)' if row==0 else 'Δ relative ratio')
            if row==1:ax.set_xlabel('Training seed')
    save(out,'FIG_LAYER_PAIRED_COMPARISON',fig)


def error_association(out,error):
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.98,top=.79,bottom=.16,hspace=.25,wspace=.15)
    top(fig,'Layer response and paired error improvement','4,239 crystals · Spearman ρ · '+UNCERTAINTY)
    error=error[(error.scope=='layer')&error.bin_id.eq(-1)&error.analysis.eq('spearman_rank')]
    for c,r in enumerate(('delta_mean','ratio_mean')):
        for row,mode in enumerate(('unadjusted','adjusted_for_atom_and_physical_edge_counts')):
            ax=axes[row,c];block=error[error.feature.eq(r)&error.adjustment.eq(mode)]
            for s,color,m,off in zip((*SEEDS,'mean_of_three_seed_estimates'),(*COLORS,'#111d30'),(*MARKERS,'D'),(-.17,0,.17,.28)):
                d=block[block.seed==s].sort_values('layer_id');x=d.layer_id.to_numpy()+off
                ax.plot(x,d.value,color=color,marker=m,ms=3,lw=.7,label=f'Seed {s}' if s in SEEDS else 'Three-seed mean')
                if s=='mean_of_three_seed_estimates':ax.vlines(x,d.ci95_low,d.ci95_high,color=color,lw=1.2)
            ax.set_title(('Absolute','Relative')[c]+' · '+('raw','count-adjusted')[row],loc='left',fontsize=10,weight='bold')
            ax.set(xticks=range(5),ylabel='Spearman ρ');ax.axhline(0,color='#9ba8b6',lw=.7)
            ax.grid(axis='y',color='#e0e5eb',lw=.6);ax.set_axisbelow(True)
            if row==1:ax.set_xlabel('Layer ID')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.51,.025),fontsize=8)
    save(out,'FIG_LAYER_ERROR_ASSOCIATION',fig)


def head_plot(out,head):
    fig,axes=plt.subplots(2,3,figsize=(10.5,7));fig.subplots_adjust(left=.08,right=.92,top=.79,bottom=.16,hspace=.23,wspace=.30)
    top(fig,'Recorded head blocks within each layer','4 heads × 128 channels · equal-weight crystals, n = 4,239 per seed')
    for row,r in enumerate(('delta_mean','ratio_mean')):
        all_values=head[head.response.eq(r)&head.seed.isin(SEEDS)]['mean'].to_numpy()
        for c,s in enumerate(SEEDS):
            ax=axes[row,c];d=head[head.response.eq(r)&head.seed.eq(s)].pivot(index='layer_id',columns='head_id',values='mean')
            im=ax.imshow(d.to_numpy(),vmin=0,vmax=np.max(all_values),cmap='viridis',aspect='auto')
            for (i,j),v in np.ndenumerate(d.to_numpy()):ax.text(j,i,f'{v:.1f}' if row==0 else f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if v<np.max(all_values)*.6 else '#111d30')
            ax.set(xticks=range(4),yticks=range(5),yticklabels=[f'L{i}' for i in range(5)],xlabel='Head block ID')
            if row==0:ax.set_title(f'Seed {s}',fontsize=10,weight='bold')
            if c==0:ax.set_ylabel('Layer ID')
        bar=fig.colorbar(im,ax=list(axes[row]),fraction=.02,pad=.03)
        bar.set_label('Residual head L2' if row==0 else 'Head residual L2 / head backbone L2',fontsize=8)
    fig.text(.08,.035,'Means shown; 95% material-bootstrap intervals are recorded in LAYER_HEAD_SUMMARY.csv.',fontsize=8)
    fig.text(.08,.015,'Auxiliary head ratios use the fixed 0.001 positive-median denominator rule within each crystal/layer/head.',fontsize=8)
    save(out,'FIG_LAYER_HEAD_RESPONSE',fig)


def figures(out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                        'pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white','text.color':'#14223a'})
    summary=load(out,'LAYER_RESPONSE_SUMMARY');distance=load(out,'LAYER_DISTANCE_RESPONSE')
    layer_response(out,summary);distance_heatmap(out,distance);distance_curves(out,distance)
    seed_consistency(out,load(out,'LAYER_SEED_CONSISTENCY'))
    paired(out,load(out,'LAYER_PAIRED_COMPARISONS'));error_association(out,load(out,'LAYER_ERROR_ASSOCIATION'))
    head_plot(out,load(out,'LAYER_HEAD_SUMMARY'))
