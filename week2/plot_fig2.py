"""Fig. 2: share of the clean real-to-fake gap moved by the call, per XLS-R layer (checkpoint A).
Usage: python plot_fig2.py week2/inside_geometry.csv out.pdf"""
import sys, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
g = pd.read_csv(sys.argv[1]); g = g[g.ckpt == 'A']
stages = [('amrnb_4k75', 'AMR-NB 4.75 kbit/s'), ('g711u_loss10', 'G.711 + 10% loss'), ('opus_nb_8k', 'Opus 8 kbit/s')]
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), sharey=True)
for ax, (st, title) in zip(axs, stages):
    d = g[g.stage == st].sort_values('layer')
    ax.axvspan(5, 7, color='0.92', lw=0)
    ax.axhline(1, ls='--', lw=0.7, color='0.55'); ax.axhline(0, lw=0.7, color='0.55')
    ax.plot(d.layer, d.genuine_moves, '-o', ms=2.5, lw=1.8, color='#1f4e9c', label='Genuine speech')
    ax.plot(d.layer, d.fake_moves, '-o', ms=2.5, lw=1.8, color='0.6', label='Spoofed speech')
    ax.set_title(title, fontsize=9); ax.set_xlabel('XLS-R layer'); ax.set_xticks([0, 6, 12, 18, 23])
axs[0].set_ylabel('Share of the clean\nreal-to-fake gap moved')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(sys.argv[2], bbox_inches='tight')
