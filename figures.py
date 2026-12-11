"""Draw the stagewise and parameter-sensitivity figures from the archived diagnostics."""
import json
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

def stage_plot(records):
    cases=[('sipu-compound','MST/D-WCNN25','Compound, 26-point floor'),
           ('milaan9-zoo','MST/D-WCNN25 min1','Zoo, 1-point floor')]
    fig,axs=plt.subplots(1,2,figsize=(6.45,2.52),sharey=True)
    fig.subplots_adjust(left=.10,right=.98,bottom=.23,top=.82,wspace=.18)
    for j,(dataset,method,name) in enumerate(cases):
        row=next(x for x in records if x['dataset']==dataset and x['method']==method)
        ax=axs[j]
        old=np.array(row['stages_before']); new=np.array(row['stages_after']); t=np.arange(len(old))*.5
        ax.fill_between(t,*old.T,step='post',color='#e3e6e9',label='Single-edge bounds')
        ax.fill_between(t,*new.T,step='post',color='#92cce4',label='Refined bounds')
        for line in new.T:
            ax.step(t,line,where='post',color='#00699a',lw=1.05)
        exact=np.isclose(new[:,0],new[:,1],atol=1e-12,rtol=0)
        ax.scatter(t[exact],new[exact,0],s=9,c='#263a49',zorder=4)
        ax.set(xlabel='Cuts fixed',ylim=(-.04,1.04),xticks=np.arange(row['K']),xlim=(-.12,t[-1]+.12))
        ax.text(0,1.04,'('+chr(97+j)+')  '+name,transform=ax.transAxes)
        ax.grid(axis='y',lw=.4,alpha=.45)
    axs[0].set_ylabel('Best attainable minority F1')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=2,
               bbox_to_anchor=(.5,1.015),columnspacing=1.4)
    return fig

def sensitivity_plot(cases):
    # Each cell shows an exact terminal decision loss, conditional on the fitted trajectory.
    data=[c for c in cases if c['group']=='real']
    names=['Balance Scale','Birds','Dermatology','Heart Disease','Siberian Weather','Ecoli','Glass','Thyroid','Zoo']
    fig,axes=plt.subplots(1,2,figsize=(6.25,3.58),sharey=True)
    fig.subplots_adjust(left=.22,right=.88,bottom=.17,top=.88,wspace=.14)
    for ax,key,title in zip(axes,['parent_loss','edge_loss'],['Parent choice','Edge choice']):
        mat=np.full((len(data),3),np.nan)
        for i,c in enumerate(data):
            rows=sorted([r for r in c['records'] if r['comparison']=='target_k_refit'],key=lambda r:r['k'])
            for j,r in enumerate(rows):
                if r['status']=='complete':mat[i,j]=r['f1'][key]
        cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#dcdcdc')
        im=ax.imshow(mat,cmap=cmap,norm=Normalize(0,1),aspect='auto',interpolation='nearest')
        for (i,j),v in np.ndenumerate(mat):
            text='N/A' if np.isnan(v) else f'{v:.3f}'
            ax.text(j,i,text,ha='center',va='center',color='white' if v>.53 else '#142536',fontsize=8.6)
        ax.set_xticks(range(3),['$K_0-1$','$K_0$','$K_0+1$']);ax.set_xlabel('Target clusters')
        ax.set_yticks(range(len(data)),names)
        ax.text(.5,1.04,title,ha='center',transform=ax.transAxes)
        ax.tick_params(axis='both',length=0)
    cb=fig.colorbar(im,cax=fig.add_axes([.90,.18,.018,.70]));cb.set_label('F1 loss')
    return fig

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stages',type=Path)
    ap.add_argument('sensitivity',type=Path);ap.add_argument('output',type=Path);args=ap.parse_args()
    plt.rcParams.update({'font.family':'Times New Roman','font.size':9.4,'axes.linewidth':.6,'pdf.fonttype':42})
    for fn,fig in [('audit_paths',stage_plot(json.loads(args.stages.read_text())['archive'])),
                   ('sensitivity_grid',sensitivity_plot(json.loads(args.sensitivity.read_text())['cases']))]:
        for ext in ('png','pdf'):
            fig.savefig(args.output/f'{fn}.{ext}',dpi=300)
if __name__=='__main__':
    main()
