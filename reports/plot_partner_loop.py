"""Publication-style summary of the completed 64-mark sender ablations."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Derived aggregate metrics only; raw per-scene outputs and checkpoints stay remote.
# Pooled results: job 41660. Spatial attention: job 41638.
rows=['Pooled / width 16','Pooled / width 64','Spatial attention']
data={
 .1:{'late':[(47.38,2.47),(48.49,2.00),(87.85,4.67)],
     'early':[(99.07,.69),(98.92,.68),(89.10,2.89)],'oracle':100.00},
 .2:{'late':[(46.43,2.99),(47.38,1.97),(84.63,3.97)],
     'early':[(94.49,1.08),(94.28,1.34),(86.50,2.99)],'oracle':97.48},
}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11.2,4.6),sharey=True,constrained_layout=True)
y=np.arange(len(rows))[::-1]
for ax,(noise,d) in zip(axes,data.items()):
    for kind,delta,color,marker in [('late',-.10,'#496579','o'),('early',.10,'#15847b','D')]:
        values=np.array(d[kind])
        ax.errorbar(values[:,0],y+delta,xerr=values[:,1],fmt=marker,ms=7,capsize=3,
                    color=color,ecolor=color,lw=1.8,label='Late feedback' if kind=='late' else 'Visual feedback')
    ax.axvline(d['oracle'],ls='--',lw=1.2,color='#8c6a31',label='Oracle ceiling')
    ax.set_title(f'Appearance noise {noise:.1f}',weight='bold')
    ax.set_xlim(35,102);ax.set_xticks([40,50,60,70,80,90,100]);ax.set_xlabel('Final joint accuracy (%)')
    ax.set_yticks(y,rows);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
handles,labels=axes[1].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=3,fontsize=9,frameon=False)
fig.suptitle('Partner feedback helps most after early visual compression',weight='bold',fontsize=13)
fig.text(.5,-.13,'64-mark adaptive RGB game; 3 training seeds × 3 held-out test seeds. Error bars: SD across training seeds.',ha='center',fontsize=8,color='#50616d')
out=Path(__file__).resolve().parent/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'partner_feedback_ablation.png',dpi=220,bbox_inches='tight')
fig.savefig(out/'partner_feedback_ablation.pdf',bbox_inches='tight')
print(out/'partner_feedback_ablation.png')
