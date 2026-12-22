"""Aggregate-only controls for the corrected dual-pointer text+RGB task."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

labels=['Full text+RGB','No direction word','Wrong word','Blank RGB reply']
seed_values=[[99.67,99.77,99.71],[55.70,54.82,54.36],None,None]
values=[99.72,54.96,25.93,25.26]
fig,ax=plt.subplots(figsize=(8.3,4.7))
ax.bar(range(4),values,color=['#167d73','#7894ae','#a5aeb4','#a5aeb4'],width=.67)
for i,vals in enumerate(seed_values):
    if vals is not None:ax.scatter(np.full(3,i),vals,color='#1d3446',s=20,zorder=3)
ax.axhline(99.93,color='#ad6d48',ls='--',lw=1.2,label='Oracle sender')
ax.axhline(25,color='#66727d',ls=':',lw=1.2,label='Candidate-only chance')
ax.set_xticks(range(4),labels,rotation=18,ha='right')
ax.set_ylim(0,105);ax.set_ylabel('Final four-candidate accuracy (%)')
ax.set_title('Corrected dual-pointer task, noise 0.08',fontweight='bold')
ax.grid(axis='y',alpha=.15)
ax.legend(loc='center right',fontsize=8)
fig.text(.5,.01,'Dots: training seed means (three test seeds each). Both sides of the RGB glyph contain valid pointers.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,.05,1,1])
out=Path(__file__).resolve().parent/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'pointer_v2.png',dpi=180)
fig.savefig(out/'pointer_v2.pdf')
print(out/'pointer_v2.png')
