"""Draw the pointer-chain interaction schematic."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch,Rectangle

fig,ax=plt.subplots(figsize=(9.2,3.6))
ax.set(xlim=(0,9.2),ylim=(0,3.6));ax.axis('off')

def box(x,y,w,h,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,
                 boxstyle='round,pad=0.08,rounding_size=0.12',
                 facecolor=color,edgecolor='#26445c',lw=1.2))

def arrow(a,b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,
                                  lw=1.4,color='#168f86'))

box(.25,.55,2.1,2.25,'#edf4f5')
box(3.15,.55,5.65,2.25,'#f1f5fa')
ax.text(1.3,1.7,'Agent B\n4 candidate RGB scenes\nchooses next request',
        ha='center',va='center',fontsize=9,color='#17334b')
ax.text(5.95,2.58,'Agent A: private RGB tiles',
        ha='center',va='center',fontsize=10,color='#17334b')
for x,color,label in ((3.45,'#e9a5a0','glyph'),
                      (5.22,'#b9d9c0','pointer 1'),
                      (6.99,'#bfd0ea','pointer 2')):
    ax.add_patch(Rectangle((x,1.06),1.35,1.0,
                          facecolor=color,edgecolor='#26445c',lw=1))
    ax.text(x+.675,1.56,label,ha='center',va='center',fontsize=9,color='#17334b')
arrow((4.83,1.56),(5.18,1.56));arrow((6.6,1.56),(6.95,1.56))
arrow((2.42,2.42),(3.04,2.42))
ax.text(2.65,3.11,'request: RGB glyph + LEFT + 2 HOPS',
        ha='left',fontsize=9,color='#126f68')
arrow((3.04,.9),(2.42,.9))
ax.text(2.72,.35,'reply: one RGB tile',ha='center',fontsize=8,color='#126f68')
ax.text(5.95,2.25,'find glyph → first pointer → second pointer',
        ha='center',fontsize=9,color='#526272')
ax.text(4.6,.13,'B sees reply pixels only; A’s tile index and target label stay hidden',
        ha='center',fontsize=9,color='#526272')
fig.tight_layout(pad=.3)
fig.savefig('reports/figures/pointer_chain_protocol.png',dpi=180)
fig.savefig('reports/figures/pointer_chain_protocol.pdf')
