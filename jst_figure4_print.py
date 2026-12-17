"""Generate Figure 4 as printed in the JST manuscript from reproduced CSVs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def draw(results, output):
    results=Path(results)
    fp=[(s,k) for s in ("US Series","Il Moro di Venezia' Series") for k in ('Ridge','RBF')]
    X=pd.read_csv(results/'external_changes.csv').set_index(['series','learner']).loc[fp]
    Y=pd.read_csv(results/'external_deletion_ranges.csv').set_index(['series','learner','type'])
    fig,axes=plt.subplots(1,2,figsize=(7.25,3.25),layout='constrained')
    plt.rcParams.update({'font.size':8})
    ls=['US ridge','US kernel','Il Moro ridge','Il Moro kernel']
    idx=np.arange(4)
    aa=axes[0]
    aa.barh(idx-.16,X.better_cases,.28,fc='0.8',ec='black',linewidth=.65,label='Corrected')
    aa.barh(idx+.16,X.worse_cases,.28,fc='white',ec='black',linewidth=.65,hatch='///',label='Newly wrong')
    aa.set(yticks=idx,yticklabels=ls,xlabel='Comparisons [count]',title='(a) Changes in ranking')
    aa.set_xlim(0,125)
    aa.legend(loc='upper right',fontsize=8,frameon=False)
    for b in aa.containers: aa.bar_label(b,padding=2,fontsize=8)
    bb=axes[1]
    for i,(s,k) in enumerate(fp):
        for typ,shift,sty in [('held-out hull omitted',-.15,'--'),('Delft hull omitted and refit',.15,'-')]:
            y=Y.loc[(s,k,typ)]
            z=100*np.array([y.delta_ordering_min,y.delta_ordering_max])
            bb.plot(z,[i+shift]*2,linestyle=sty,lw=1.2,c='black',marker='|',ms=5,label=(('Test omission' if shift<0 else 'Delft training omission') if i==0 else None))
        bb.plot(100*X.loc[s,k].delta_ordering,i,'ko',ms=3,label='All hulls' if i==0 else None)
    bb.axvline(0,color='.55',lw=.8)
    bb.set(yticks=idx,yticklabels=ls,xlabel='Change in ordering score [pp]',title='(b) One-hull deletion ranges',xlim=(-18,8))
    bb.legend(loc='lower left',fontsize=7.5,frameon=False)
    for a in axes:
        a.invert_yaxis()
        a.set_ylim(4.90,-.52)
        a.tick_params(labelsize=8)
        a.title.set_fontsize(10)
        a.xaxis.label.set_fontsize(9)
        a.spines[['top','right']].set_visible(False)
        a.grid(axis='x',color='.86',lw=.65)
        a.set_axisbelow(True)
    fig.savefig(output,dpi=620)
    plt.close(fig)

if __name__ == '__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('results',type=Path)
    a.add_argument('output',type=Path)
    x=a.parse_args()
    x.output.parent.mkdir(exist_ok=True,parents=True)
    draw(x.results,x.output)
