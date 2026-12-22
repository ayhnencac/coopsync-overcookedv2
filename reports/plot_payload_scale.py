"""Aggregate-only comparison across payload-essential interaction horizons."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

data=[
    ('4 candidates\n2 turns',25,99.90,[62.27,60.78,62.53],[99.35,99.22,99.58]),
    ('8 candidates\n3 turns',12.5,99.84,[49.32,47.98,49.38],[98.70,99.38,99.22]),
]
fig,ax=plt.subplots(figsize=(7.5,4.5))
for j,(label,chance,oracle,late,early) in enumerate(data):
    for k,(values,color,name) in enumerate(((late,'#7894ae','Late pooled'),(early,'#167d73','Early visual match'))):
        x=j*2.5+k*.82;vals=np.asarray(values)
        ax.bar(x,vals.mean(),width=.7,color=color,label=name if j==0 else None)
        ax.scatter(np.full(3,x),vals,color='#1d3446',s=17,zorder=3)
    ax.plot([j*2.5-.35,j*2.5+1.15],[chance,chance],color='#66727d',ls=':',lw=1.4)
    ax.plot([j*2.5-.35,j*2.5+1.15],[oracle,oracle],color='#ad6d48',ls='--',lw=1.3)
ax.set_xticks([.41,2.91],[x[0] for x in data])
ax.set_ylim(0,105);ax.set_ylabel('Final candidate accuracy (%)')
ax.set_title('Payload-essential RGB relay at noise 0.08',fontweight='bold')
ax.legend(loc='center',bbox_to_anchor=(.5,.47),fontsize=8)
ax.grid(axis='y',alpha=.15)
fig.text(.5,.015,'Dots: training seed means (three test seeds each). Dotted: chance. Dashed: oracle sender.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,.05,1,1])
out=Path(__file__).resolve().parent/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'payload_scale.png',dpi=180)
fig.savefig(out/'payload_scale.pdf')
print(out/'payload_scale.png')
