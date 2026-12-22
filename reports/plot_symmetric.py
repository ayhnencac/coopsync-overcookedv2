"""Plot aggregate-only metrics; raw checkpoints and episodes remain on remote Ceph."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DATA={
 .1:{'No feedback':[.62712,.62793,.62891],'Pooled head':[.66146,.66634,.66943],
     'Visual feedback':[.979,.98161,.96273],'Attention late':[.93473,.74105,.89079],
     'Attention early':[.9515,.94613,.90267]},
 .2:{'No feedback':[.61833,.62207,.61393],'Pooled head':[.65641,.66243,.66211],
     'Visual feedback':[.95882,.9598,.94206],'Attention late':[.91732,.73096,.87581],
     'Attention early':[.93945,.93148,.88249]},
}
LABELS=list(DATA[.1]);COLORS=['#89939b','#5278a4','#147d73','#bc8e50','#8b5a92']
fig,axes=plt.subplots(1,2,figsize=(10.2,4.1),sharey=True)
for ax,(noise,vals) in zip(axes,DATA.items()):
    for i,(name,color) in enumerate(zip(LABELS,COLORS)):
        v=np.asarray(vals[name]);x=i
        ax.bar(x,v.mean()*100,color=color,width=.66,alpha=.84)
        ax.scatter(x+np.array([-.12,0,.12]),v*100,s=18,facecolor='white',edgecolor='#273544',linewidth=.7,zorder=3)
    ax.axhline(25,color='#687681',lw=1,ls='--')
    ax.set_title(f'Candidate noise {noise:.1f}',fontweight='bold')
    ax.set_xticks(range(len(LABELS)),LABELS,rotation=30,ha='right')
    ax.set_ylim(20,105);ax.grid(axis='y',alpha=.18)
axes[0].set_ylabel('Four-candidate accuracy (%)')
fig.suptitle('Symmetric two-turn RGB game: exact-distribution training',fontsize=12,fontweight='bold')
fig.text(.5,.01,'Bars: mean of three training seeds, each averaged over three test seeds. White dots: training seeds. Dashed line: candidate-only chance.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,.055,1,.95])
out=Path(__file__).resolve().parent/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'symmetric_results.png',dpi=180)
fig.savefig(out/'symmetric_results.pdf')
print(out/'symmetric_results.png')
