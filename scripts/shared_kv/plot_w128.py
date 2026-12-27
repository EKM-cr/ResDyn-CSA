"""Generate the two vector figures used by the preprint."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

from summarize_w128 import ROOT, SEEDS, pairs, read

mpl.rcParams.update({'pdf.fonttype':42, 'font.family':'DejaVu Sans',
                     'text.color':'#172e42', 'axes.edgecolor':'#b8c5ce',
                     'xtick.color':'#40566a','ytick.color':'#40566a'})
blue, teal, ink = '#38589b', '#00786d', '#172e42'


def layout(path):
    fig, ax = plt.subplots(figsize=(7,1.72))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0, 18), ylim=(0, 4.3))
    ax.axis('off')
    ax.text(4,3.86,'Token-level slots',fontsize=9,weight='bold')
    ax.text(11.55,3.86,'Contents of completed blocks',fontsize=9,weight='bold')
    for name,y,c in [('CSA',2.80,blue),('ResDyn-CSA',1.14,teal)]:
        ax.text(.12,y,name,fontsize=10,weight='bold',color=c,va='center')
        for i in range(10):
            active = i>=8 or c==blue
            a=4+i*.67
            ax.add_patch(FancyBboxPatch((a,y-.33),.56,.66,boxstyle='round,pad=0.01,rounding_size=.06',
                                        facecolor=c if active else '#e8edf1',lw=0))
            if active:
                ax.text(a+.28,y,str(i),color='white',fontsize=9,va='center',ha='center')
        for j,label in enumerate(['0–3','0–7' if c==blue else '4–7']):
            a=11.55+3.14*j
            ax.add_patch(FancyBboxPatch((a,y-.33),2.84,.66,boxstyle='round,pad=0.01,rounding_size=.06',
                                        facecolor='white',edgecolor=c,lw=1.1))
            ax.text(a+1.42,y,label,color=c,fontsize=9,va='center',ha='center',weight='bold')
        ax.text(4,y-.75,'128-token window' if c==blue else 'Current block prefix',fontsize=8)
        ax.text(11.55,y-.75,'Overlapping compression blocks' if c==blue else 'Non-overlapping blocks after shift',fontsize=8)
    fig.savefig(path/'w128_slots.pdf')
    plt.close(fig)


def results(path,runs):
    fig, axes = plt.subplots(1,2,figsize=(7,2.25))
    fig.subplots_adjust(left=.085,right=.975,top=.76,bottom=.21,wspace=.33)
    for ax,metric,title in zip(axes,['all_exact','outside_exact'],['All strings','Lag ≥ 128']):
        ax.set_title(title,loc='left',fontsize=10,weight='bold',pad=4)
        ax.set_xlim(-2,102)
        ax.set_ylim(-.55,4.55)
        ax.set_xticks([0,25,50,75,100])
        ax.set_yticks(range(5), [str(s) for s in reversed(SEEDS)])
        ax.tick_params(labelsize=8,length=0,pad=3)
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='x',lw=.6,c='#dee5eb')
        for i,(a,b) in enumerate(pairs(runs,metric)):
            ax.plot([a,b],[4-i]*2,c='#a8bac7',lw=1.4,zorder=2)
            ax.scatter(a,4-i,marker='o',s=32,c=blue,zorder=3,label='CSA' if i==0 else None)
            ax.scatter(b,4-i,marker='D',s=26,c=teal,zorder=3,label='ResDyn-CSA' if i==0 else None)
    axes[1].legend(loc='lower right',bbox_to_anchor=(1.07,1.12),ncol=2,fontsize=8,
                   frameon=False,columnspacing=.6,handletextpad=.2)
    fig.text(.5,.01,'Exact match after 4,000 updates (%)',ha='center',fontsize=8)
    fig.savefig(path/'w128_pairs.pdf')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=Path('paper/figures'))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    layout(args.out)
    results(args.out,read(args.root))
