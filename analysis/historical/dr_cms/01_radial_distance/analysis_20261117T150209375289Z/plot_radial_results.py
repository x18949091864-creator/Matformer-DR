"""Publication figures from the audited, crystal-level CPU tables."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

COLORS=('#236297','#198174','#a04446')
MARKERS=('o','s','^')
SEEDS=(123,42,2025)
FILTER='Positive-distance, pure-kNN directed edges; periodic images retained'
LEVEL='Five-layer edge mean, then equal-weight crystals'


def save(out,name,fig):
    fig.savefig(out/f'{name}.png',dpi=300,facecolor='white')
    fig.savefig(out/f'{name}.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def plot_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,
        'axes.spines.right':False,'axes.labelcolor':'#253247','axes.titlecolor':'#14223a',
        'text.color':'#14223a','xtick.color':'#34435a','ytick.color':'#34435a',
        'axes.facecolor':'white','figure.facecolor':'white','grid.color':'#e1e6ee',
        'grid.linewidth':.6,'pdf.fonttype':42})


def labels(rows):
    return [r['interval'].replace('inf','∞').replace('All distances','All') for r in rows]


def series(rows,key):
    return np.array([np.nan if r[key] is None else r[key] for r in rows],dtype=float)


def response_plot(out,distance,response,name,ylabel):
    fig,(ax,coverage)=plt.subplots(2,1,figsize=(8.4,5.6),sharex=True,gridspec_kw={'height_ratios':[4,1]})
    fig.subplots_adjust(top=.80,bottom=.17,left=.13,right=.98,hspace=.25)
    fig.text(.13,.965,'Absolute radial response' if response=='delta' else 'Relative radial response',fontsize=16,weight='bold',va='top')
    fig.text(.13,.900,LEVEL,fontsize=9)
    fig.text(.13,.861,FILTER+'  ·  95% material-bootstrap intervals',fontsize=8,color='#42536a')
    summary=[r for r in distance if r['response']==response and r['seed']=='three_seed_mean' and r['bin_id']>=0]
    x=np.arange(len(summary))
    for s,c,m,offset in zip(SEEDS,COLORS,MARKERS,(-.16,0,.16)):
        rows=[r for r in distance if r['response']==response and r['seed']==s and r['bin_id']>=0]
        y=series(rows,'crystal_mean'); lo=series(rows,'ci95_low'); hi=series(rows,'ci95_high')
        present=np.isfinite(y)
        ax.plot(x+offset,y,linewidth=.85,color=c,marker=m,markersize=4,label=f'Seed {s}')
        ax.vlines((x+offset)[present],lo[present],hi[present],color=c,linewidth=1)
    ns=series(summary,'crystal_count')
    coverage.bar(x,ns,color='#9cb5cc',width=.62)
    for j,n in enumerate(ns):coverage.text(j,n+190,f'{int(n):,}',ha='center',fontsize=7.5)
    coverage.set(ylim=(0,5450),ylabel='Crystals',xticks=x,xticklabels=labels(summary),xlabel='Physical edge distance (Å)')
    coverage.set_yticks([0,4239],['0','4,239'])
    coverage.tick_params(axis='x',labelrotation=27)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y');ax.set_axisbelow(True)
    ax.legend(loc='best',ncol=3,frameon=False)
    save(out,name,fig)


def consistency_plot(out,agreement,design):
    fig,axes=plt.subplots(2,1,figsize=(8.4,6.3),sharex=True)
    fig.subplots_adjust(top=.81,bottom=.20,left=.12,right=.98,hspace=.25)
    fig.text(.12,.965,'Seed-to-seed response agreement',fontsize=16,weight='bold',va='top')
    fig.text(.12,.909,LEVEL+'  ·  paired-crystal ranks',fontsize=9)
    fig.text(.12,.875,FILTER,fontsize=8,color='#42536a')
    for ax,response,title in zip(axes,('delta','ratio'),('Absolute L2 response','Relative response')):
        main=[r for r in design if r['response']==response and r['bin_id']>=0]
        x=np.arange(len(main))
        panel=[r for r in agreement if r['layer_id']==-1 and r['response']==response and r['bin_id']>=0]
        for (s,t),color,marker in zip(((123,42),(123,2025),(42,2025)),COLORS,MARKERS):
            pair=[r for r in panel if r['seed_a']==s and r['seed_b']==t]
            ax.plot(x,series(pair,'spearman_rho'),color=color,marker=marker,label=f'{s} / {t}',lw=1,ms=4)
        ax.set_ylabel('Spearman ρ')
        ax.set_title(title,loc='left',fontsize=10,weight='bold')
        ax.axhline(0,color='#9bacc0',lw=.7)
        ax.set_ylim(-1.05,1.05);ax.grid(axis='y');ax.set_axisbelow(True)
    axes[0].legend(loc='lower right',ncol=3,frameon=False,fontsize=8)
    nn=[f"{label}\nn={r['eligible_materials']:,}" for label,r in zip(labels(main),main)]
    axes[-1].set(xticks=x,xticklabels=nn,xlabel='Physical edge distance (Å)')
    axes[-1].tick_params(axis='x',labelrotation=35,labelsize=8)
    fig.text(.12,.025,'n counts paired crystals. Coefficients are shown for n ≥ 20 with nonconstant response.',fontsize=8,color='#42536a')
    save(out,'FIG_RADIAL_SEED_CONSISTENCY',fig)


def association_plot(out,results,design):
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,sharey=True)
    fig.subplots_adjust(top=.79,bottom=.21,left=.085,right=.98,hspace=.24,wspace=.14)
    fig.text(.085,.975,'Radial response and paired test-error improvement',va='top',fontsize=16,weight='bold')
    fig.text(.085,.922,'Spearman ρ with AE(Matformer) − AE(DR)  ·  '+LEVEL,fontsize=9)
    fig.text(.085,.88,FILTER+'  ·  black intervals: 95% material-cluster bootstrap',fontsize=8,color='#42536a')
    for c,response in enumerate(('delta','ratio')):
        main=[r for r in design if r['response']==response]
        x=np.arange(len(main))
        for j,adj in enumerate(('unadjusted','adjusted_for_atom_and_physical_edge_counts')):
            ax=axes[j,c]
            subset=[r for r in results if r['response']==response and r['analysis']=='spearman_rank' and r['adjustment']==adj]
            for s,color,marker in zip(SEEDS,COLORS,MARKERS):
                val=[r for r in subset if r['seed']==s]
                ax.plot(x,series(val,'value'),marker=marker,ms=3,color=color,lw=.75,alpha=.86,label=f'Seed {s}')
            pool=[r for r in subset if r['seed']=='mean_of_three_seed_estimates']
            y=series(pool,'value'); lo=series(pool,'ci95_low'); hi=series(pool,'ci95_high')
            ax.vlines(x,lo,hi,lw=1.4,color='#121b2b',alpha=.8)
            ax.scatter(x,y,color='#121b2b',s=13,label='Three-seed mean')
            ax.axhline(0,color='#9bacc0',lw=.7);ax.grid(axis='y');ax.set_axisbelow(True)
            title=('Absolute response','Relative response')[c]+' · '+('raw','count-adjusted')[j]
            ax.set_title(title,loc='left',fontsize=10,weight='bold')
            if c==0:ax.set_ylabel('Spearman ρ')
            if j==1:
                ax.set(xticks=x,xticklabels=[f"{label}\nn={r['eligible_materials']:,}" for label,r in zip(labels(main),main)],xlabel='Physical edge distance (Å)')
                ax.tick_params(axis='x',labelrotation=35,labelsize=8)
    handles,labs=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labs,ncol=4,loc='upper left',bbox_to_anchor=(.078,.860),frameon=False,fontsize=8)
    fig.text(.085,.025,'Common material coverage across all three seeds. Adjusted panels control rank-transformed atom and physical-edge counts.',fontsize=8,color='#42536a')
    save(out,'FIG_RADIAL_ERROR_ASSOCIATION',fig)


def coverage_plot(out,distance):
    rows=[r for r in distance if r['response']=='delta' and r['seed']=='three_seed_mean' and r['bin_id']>=0]
    x=np.arange(len(rows));n=series(rows,'crystal_count'); e=series(rows,'physical_edges_per_seed')
    fig,axes=plt.subplots(2,1,figsize=(8.4,6.1),sharex=True)
    fig.subplots_adjust(top=.81,bottom=.17,left=.14,right=.98,hspace=.30)
    fig.text(.14,.965,'Coverage of physical distances',va='top',fontsize=16,weight='bold')
    fig.text(.14,.910,'MP Formation Energy  ·  4,239 crystals, common geometry for Seeds 123 / 42 / 2025 and all five layers',fontsize=9)
    fig.text(.14,.872,FILTER,fontsize=8,color='#42536a')
    for ax,values,subject,color in zip(axes,(n,e),('Crystals','Directed physical edges'),('#487db0','#658f83')):
        ax.bar(x,values,color=color,width=.65)
        upper=max(values)
        for j,value in enumerate(values):ax.text(j,value+upper*.038,f'{int(value):,}',ha='center',fontsize=7.5)
        ax.set(ylim=(0,upper*1.25),ylabel=subject)
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='y');ax.set_axisbelow(True)
    axes[-1].set(xticks=x,xticklabels=labels(rows),xlabel='Physical edge distance (Å)')
    axes[-1].tick_params(axis='x',labelrotation=26)
    save(out,'FIG_RADIAL_DISTANCE_COVERAGE',fig)


def figures(out,distance,agreement,results,design):
    plot_style()
    response_plot(out,distance,'delta','FIG_RADIAL_RESPONSE','Gated residual L2 (message units)')
    response_plot(out,distance,'ratio','FIG_RADIAL_RELATIVE_RESPONSE','Residual L2 / backbone L2')
    consistency_plot(out,agreement,design)
    association_plot(out,results,design)
    coverage_plot(out,distance)
