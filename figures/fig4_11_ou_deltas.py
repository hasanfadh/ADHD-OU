"""Figure 4.11: changes in mean outer-fold AUROC after adding OU features.
Place in the ADHD_OU_final project root and run, or specify --results and --out.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROCEDURES = [('LR','LR'),('SVM','RBF-SVM'),('KNN','KNN'),('JOINT','JOINT')]
COMPARISONS = [('pupil','pupil_ou','Pupil + OU vs. Pupil','#56B4E9'),
               ('traditional','traditional_ou','Traditional + OU vs. Traditional','#E69F00')]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent.parent/'results'/'matched_cv')
    parser.add_argument('--out',type=Path,default=None)
    args=parser.parse_args()
    out=args.out or args.results/'figure_4_11'
    out.mkdir(parents=True,exist_ok=True)
    summary=pd.read_csv(args.results/'classification_summary.csv').set_index(['group','procedure'])
    delta=pd.read_csv(args.results/'descriptive_deltas.csv').set_index(['baseline','comparison','procedure'])
    folds=pd.read_csv(args.results/'outer_fold_results.csv')
    rows=[]
    for baseline,comparison,label,color in COMPARISONS:
        for proc,title in PROCEDURES:
            r=delta.loc[baseline,comparison,proc]
            a,b=summary.loc[baseline,proc],summary.loc[comparison,proc]
            def fold_values(group):
                f=folds[(folds.group==group)&(folds.procedure==proc)].sort_values('outer_fold')
                assert f.outer_fold.tolist()==[1,2,3,4,5]
                return f.auroc.to_numpy(float)

            d=fold_values(comparison)-fold_values(baseline)
            np.testing.assert_allclose(d,[r[f'fold_{i}_delta'] for i in range(1,6)],atol=1e-12)
            np.testing.assert_allclose([a.auroc,b.auroc,b.auroc-a.auroc,d.mean()], [r.baseline_auroc,r.comparison_auroc,r.delta_auroc,r.delta_auroc],atol=1e-12)
            rows.append(dict(comparison=label,procedure=title,baseline_auroc=a.auroc,combined_auroc=b.auroc,delta_auroc=r.delta_auroc))

    data=pd.DataFrame(rows)
    data.to_csv(out/'fig4_11_values.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(8.6,4.5))
    x=np.arange(4)
    width=.31
    for j,(_,_,label,color) in enumerate(COMPARISONS):
        g=data[data.comparison==label].set_index('procedure').loc[[t for _,t in PROCEDURES]]
        bars=ax.bar(x+(j-.5)*width,g.delta_auroc,width=width*.92,label=label,color=color,edgecolor='#333333',linewidth=.5,zorder=3)
        for bar,v in zip(bars,g.delta_auroc):
            ax.text(bar.get_x()+bar.get_width()/2,v+(.008 if v>=0 else -.008),f'{v:+.4f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=9)

    ax.axhline(0,color='#555555',linewidth=1,zorder=4)
    ax.set_xticks(x,[t for _,t in PROCEDURES])
    ax.set_xlabel('Classification procedure',labelpad=8)
    ax.set_ylabel('Change in mean outer-fold AUROC')
    ax.set_ylim(-.105,.31)
    ax.set_yticks(np.arange(-.10,.301,.05))
    ax.set_xlim(-.55,3.55)
    ax.grid(axis='y',color='#dedede',linewidth=.65,zorder=0)
    ax.spines[['top','right']].set_visible(False)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.53,.99),frameon=False)
    fig.subplots_adjust(left=.13,right=.985,top=.87,bottom=.15)
    fig.savefig(out/'fig4_11_ou_deltas.png',dpi=300,bbox_inches='tight',pad_inches=.12)
    fig.savefig(out/'fig4_11_ou_deltas.pdf',bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    print(f'PASS: eight AUROC differences verified against matched CV fold-level results and summaries. Saved to {out}')

if __name__=='__main__':
    main()
