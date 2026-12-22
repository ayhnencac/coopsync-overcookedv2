"""Aggregate-only figure for RGB glyph requests and dense visual search."""
from pathlib import Path
import matplotlib.pyplot as plt

fig,axes=plt.subplots(1,2,figsize=(10.4,4.3),sharey=True)
left=[('Adaptive',99.01),('Fixed left',73.71),('Fixed right',75.41),('Glyph shuffled',57.19)]
right=[('Pooled head',61.66),('Learned query FiLM',60.67),('Coordinate attention',61.56),('Image-level mask',99.10)]
for ax,data,title,ceiling,chance in [
    (axes[0],left,'RGB glyph request, noise 0.08',98.78,25),
    (axes[1],right,'256-mark search, noise 0.20',99.38,25)]:
    labels,values=zip(*data)
    colors=['#167d73' if i==0 and ax is axes[0] or i==3 and ax is axes[1] else '#7894ae' for i in range(4)]
    ax.bar(range(4),values,color=colors,width=.7)
    ax.axhline(chance,color='#66727d',ls=':',lw=1,label='Candidate-only chance')
    if ax is axes[1]:ax.axhline(ceiling,color='#ad6d48',ls='--',lw=1,label='Oracle sender')
    ax.set_xticks(range(4),labels,rotation=29,ha='right')
    ax.set_ylim(20,105);ax.grid(axis='y',alpha=.15);ax.set_title(title,fontweight='bold')
axes[0].set_ylabel('Four-candidate accuracy (%)')
axes[1].legend(loc='upper left',fontsize=8)
fig.suptitle('Communication controls and query routing',fontsize=12,fontweight='bold')
fig.text(.5,.012,'Means across three training and three test seeds. The 256-mark image mask supplies the requested pixel location explicitly.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,.06,1,.95])
out=Path(__file__).resolve().parent/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'visual_extensions.png',dpi=180)
fig.savefig(out/'visual_extensions.pdf')
print(out/'visual_extensions.png')
