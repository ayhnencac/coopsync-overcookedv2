"""Aggregate-only main figure for payload-essential RGB communication."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

training={
    .05:{'late':[.63542,.62272,.64030],'early':[.99642,.99642,.99740]},
    .08:{'late':[.62272,.60775,.62533],'early':[.99349,.99219,.99577]},
}
controls=[('Adaptive',99.39),('Fixed branch 0',75.25),('Fixed branch 1',73.27),
          ('Shuffled clue',39.95),('Blank reply',24.54)]
fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),sharey=True)
ax=axes[0]
for j,(noise,records) in enumerate(training.items()):
    for k,(mode,color) in enumerate((('late','#7894ae'),('early','#167d73'))):
        vals=np.asarray(records[mode])*100;x=j*2.3+k*.78
        ax.bar(x,vals.mean(),width=.67,color=color,label=mode.title() if j==0 else None)
        ax.scatter(np.full(3,x),vals,color='#1d3446',s=16,zorder=3)
ax.set_xticks([.39,2.69],['Noise 0.05','Noise 0.08'])
ax.set_title('Matched sender pair (18,753 parameters)',fontweight='bold')
ax.legend(loc='lower left',fontsize=8)
ax=axes[1]
ax.bar(range(len(controls)),[v for _,v in controls],width=.7,
       color=['#167d73']+['#7894ae']*3+['#a5aeb4'])
ax.set_xticks(range(len(controls)),[n for n,_ in controls],rotation=28,ha='right')
ax.set_title('Fresh-scene controls, noise 0.08',fontweight='bold')
ax.axhline(99.90,color='#ad6d48',ls='--',lw=1,label='Oracle sender')
ax.legend(loc='lower left',fontsize=8)
for ax in axes:
    ax.axhline(25,color='#66727d',ls=':',lw=1)
    ax.set_ylim(20,105)
    ax.grid(axis='y',alpha=.14)
axes[0].set_ylabel('Final four-candidate accuracy (%)')
fig.suptitle('Visual request, payload-essential RGB reply',fontweight='bold')
fig.text(.5,.012,'Dots: training seeds (three test seeds per dot). Controls: three new test seeds. Blank replies fall to candidate-only chance.',
         ha='center',fontsize=8)
fig.tight_layout(rect=[0,.06,1,.95])
out=Path(__file__).resolve().parent/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'payload_results.png',dpi=180)
fig.savefig(out/'payload_results.pdf')
print(out/'payload_results.png')
