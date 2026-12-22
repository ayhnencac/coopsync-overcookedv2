"""Aggregate-only view of the coordinate-free RGB request experiment."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Each entry averages the same three held-out scene seeds for one training seed.
means = {
    .05: {'early': [.9944661458, .9912109375, .9977213542],
          'late': [.6057942708, .6181640625, .6126302083]},
    .08: {'early': [.9664713542, .96484375, .9749348958],
          'late': [.6015625, .6201171875, .6100260417]},
}
controls = [('Adaptive', 96.36), ('Fixed branch 0', 73.10),
            ('Fixed branch 1', 73.29), ('Shuffled clue', 58.83)]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True)
ax = axes[0]
for j, (noise, records) in enumerate(means.items()):
    for k, (mode, color) in enumerate((('late', '#7894ae'), ('early', '#167d73'))):
        vals = np.asarray(records[mode])*100
        x = j*2.35+k*.82
        ax.bar(x, vals.mean(), width=.7, color=color,
               label=mode.title() if j == 0 else None)
        ax.scatter(np.full(3, x), vals, color='#213347', s=17, zorder=3)
ax.set_xticks([.41, 2.76], ['Noise 0.05', 'Noise 0.08'])
ax.set_title('Matched sender pair (18,753 parameters)', fontweight='bold')
ax.legend(loc='upper right', fontsize=8)

ax = axes[1]
ax.bar(range(4), [v for _, v in controls], color=['#167d73']+['#7894ae']*3, width=.7)
ax.set_xticks(range(4), [n for n, _ in controls], rotation=28, ha='right')
ax.set_title('Interaction controls, noise 0.08', fontweight='bold')
ax.axhline(99.46, color='#ad6d48', ls='--', lw=1, label='Oracle sender')
ax.legend(loc='upper right', fontsize=8)
for ax in axes:
    ax.axhline(25, color='#66727d', ls=':', lw=1)
    ax.set_ylim(20, 105)
    ax.grid(axis='y', alpha=.14)
axes[0].set_ylabel('Final four-candidate accuracy (%)')
fig.suptitle('Coordinate-free visual request and RGB reply', fontweight='bold')
fig.text(.5, .012, 'Dots: training seeds (each averaged over three test seeds). Controls use fresh scene seeds; candidate-only chance is 25%.',
         ha='center', fontsize=8)
fig.tight_layout(rect=[0, .06, 1, .95])
out = Path(__file__).resolve().parent / 'figures'
out.mkdir(exist_ok=True)
fig.savefig(out / 'visual_search.png', dpi=180)
fig.savefig(out / 'visual_search.pdf')
print(out / 'visual_search.png')
