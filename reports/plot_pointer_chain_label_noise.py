"""Plot aggregate joint accuracy against intermediate-label replacement rate.

Values are three training-seed means over the same three held-out test seeds,
from jobs 41888, 42035, 42039, 42041, 42043, and 41901.
"""
import numpy as np
import matplotlib.pyplot as plt

replacement=np.array([0,25,50,75,90,95,99,100])
seed_accuracy=np.array([
    [99.1211,99.0234,99.5117],
    [99.4466,98.0794,98.8281],
    [98.7630,98.8932,99.5768],
    [99.3815,99.0885,98.9258],
    [99.0885,97.7214,99.0560],
    [64.6159,64.8763,65.1367],
    [65.2669,64.5182,65.1042],
    [65.0065,64.8112,63.4766],
])
mean=seed_accuracy.mean(1)
fig,ax=plt.subplots(figsize=(8.0,3.8))
for j in range(3):
    ax.plot(replacement,seed_accuracy[:,j],color='#9db2c0',lw=1,alpha=.7)
ax.plot(replacement,mean,'o-',color='#087c75',lw=2.4,ms=5,label='Three-seed mean')
ax.axhline(25,color='#9ca8b2',ls=':',lw=1)
ax.text(1,27,'Chance (25%)',color='#647583',fontsize=8)
ax.annotate('90% selected: 98.62%',xy=(90,mean[4]),xytext=(45,88),
            arrowprops=dict(arrowstyle='->',color='#27435a'),fontsize=8,color='#27435a')
ax.annotate('95% selected: 64.88%',xy=(95,mean[5]),xytext=(41,69),
            arrowprops=dict(arrowstyle='->',color='#27435a'),fontsize=8,color='#27435a')
ax.set(xlabel='Intermediate location labels selected for replacement (%)',
       ylabel='Final team accuracy (%)',xlim=(-2,102),ylim=(20,104))
ax.set_xticks([0,25,50,75,90,100])
ax.grid(axis='y',alpha=.2)
ax.spines[['top','right']].set_visible(False)
ax.text(2,78,'Teal: three-seed mean\nGray: individual training seeds',
        color='#456276',fontsize=8)
fig.tight_layout()
fig.savefig('reports/figures/pointer_chain_label_noise.png',dpi=190)
fig.savefig('reports/figures/pointer_chain_label_noise.pdf')
