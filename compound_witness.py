"""Plot full legal completions that attain the three reported Compound F1 scores."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from tree_diagnostics import components,contingency

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stages',type=Path)
    ap.add_argument('destination',type=Path);args=ap.parse_args()
    archive=json.loads(args.stages.read_text())['archive']
    i,row=next((i,r) for i,r in enumerate(archive) if r['dataset']=='sipu-compound' and r['method']=='MST/D-WCNN25')
    result=next(r for r in row['suffixes'] if r['remaining']==2)
    with np.load(ROOT/'data/stages-trajectories.npz',allow_pickle=False) as trees:
        counts,edges,cuts=[trees[f't{i}_{s}'] for s in ('counts','edges','cuts')]
    xy=np.load(ROOT/'data/compound-xy.npy',allow_pickle=False)
    rare=np.flatnonzero(counts.sum(0)==counts.sum(0).min()).item()
    reference=counts[:,rare]>0
    plt.rcParams.update({'font.family':'Times New Roman','font.size':9.5,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(6.45,2.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.015,right=.985,bottom=.18,top=.83,wspace=.055)
    for ax,suffix,label in zip(axes,[result['witness'],result['parent_witness'],cuts[-2:]],
                               ['(a) Any parent','(b) Recorded parent','(c) Recorded cuts']):
        fixed=[*cuts[:-2],*suffix]
        groups=components(len(xy),edges,fixed)
        table=contingency(counts,groups)
        f1=2*table[:,rare]/(table.sum(1)+reference.sum())
        priority=2*table.astype(float);priority[:,rare]+=f1
        g,c=linear_sum_assignment(priority,maximize=True)
        block=g[c==rare].item()
        pred=groups==block
        print(label,table[block,rare],reference.sum(),table[block].sum(),f1[block])
        keep=np.ones(len(edges),bool);keep[fixed]=False
        ax.add_collection(LineCollection(xy[edges[keep]],colors='#b2b8bc',linewidths=.33,zorder=1))
        ax.scatter(*xy.T,s=3,c='#a9b1b5',linewidths=0,zorder=2)
        ax.scatter(*xy[pred].T,s=6,c='#197bb1',linewidths=0,zorder=3)
        ax.scatter(*xy[reference].T,s=18,edgecolors='#c2510a',facecolors='none',linewidths=.7,zorder=4)
        ax.set_aspect('equal');ax.axis('off')
        ax.text(.5,1.04,label,transform=ax.transAxes,ha='center')
        ax.text(.5,-.06,f'Minority F1 = {f1[block]:.3f}',transform=ax.transAxes,ha='center')
    h=[Line2D([],[],marker='o',linestyle='none',color='#197bb1',ms=4,label='Matched predicted cluster'),
       Line2D([],[],marker='o',linestyle='none',markerfacecolor='none',color='#c2510a',ms=5,label='Smallest reference class')]
    fig.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,-.02),ncol=2,frameon=False)
    for ext in ('pdf','png'):fig.savefig(args.destination/f'compound_witness.{ext}',dpi=300)
if __name__=='__main__':main()
