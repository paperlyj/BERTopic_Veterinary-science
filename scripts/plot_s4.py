"""Redraw Figure S4 from rounded public values. Uses the published adjusted q values."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]
def read(name):
    with (root/'results'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
topics = read('S11_topics.csv')
rng = np.random.default_rng(42)
fig, axes = plt.subplots(2, 2, figsize=(11,8), layout='constrained')
for ax, field, stats in zip(axes.flat, list(topics[0])[3:7], read('S4_statistics.csv')):
    for j,(flag,color) in enumerate([('Yes','#bc683f'),('No','#3976a0')]):
        y = [float(x[field]) for x in topics if x['Review flag']==flag]
        ax.boxplot(y, positions=[j], widths=.44, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=color+'25',edgecolor=color),medianprops=dict(color='black',lw=2))
        ax.scatter(j+rng.uniform(-.15,.15,len(y)),y,facecolors='white',edgecolors=color,alpha=.75)
    ax.set_xticks([0,1],['Previously flagged\n(n = 9)','Other topics\n(n = 68)'])
    ax.set_ylabel(field)
    ax.set_title(f"q = {float(stats['Q_value']):.4f}")
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
fig.savefig('S4_redrawn.png',dpi=300)
