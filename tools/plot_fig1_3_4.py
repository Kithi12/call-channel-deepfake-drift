"""Figs. 1, 3 and 4 from the released scores. Usage: python plot_fig1_3_4.py <repo folder> <output folder>"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, O = sys.argv[1], sys.argv[2]
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False})
A, B = '#1f4e9c', '#9db7e0'
def eer(t, n):
    a = np.concatenate([t, n]); l = np.concatenate([np.ones(len(t)), np.zeros(len(n))])[np.argsort(a, kind='mergesort')]
    ts = np.cumsum(l); ns = len(n) - (np.arange(1, len(a) + 1) - ts)
    f = np.concatenate([[0], ts / len(t)]); g = np.concatenate([[1], ns / len(n)]); k = np.argmin(abs(f - g))
    return 50 * (f[k] + g[k])
# Fig. 1
st = [('clean', 'Clean'), ('clean_rms', 'Level −26 dBFS'), ('bandpass_300_3400', 'Band 300–3,400 Hz'), ('nb_resample', 'Resample to 8 kHz'),
      ('g711u', 'G.711 µ-law'), ('g711u_loss10', 'G.711 + 10% loss'), ('amrnb_12k2', 'AMR-NB 12.2 kbit/s'), ('amrnb_4k75', 'AMR-NB 4.75 kbit/s'), ('opus_nb_8k', 'Opus 8 kbit/s')]
val = {}
for c, d in (('A', 'scores'), ('B', 'scores_B')):
    v = pd.read_csv(f'{R}/{d}/dev__clean.csv'); thr = v.score[v.label == 0].max()
    for s, _ in st:
        x = pd.read_csv(f'{R}/{d}/eval__{s}.csv'); g = x.score[x.label == 1].values; f = x.score[x.label == 0].values
        val[c, s] = (eer(g, f), 100 * (g < thr).mean())
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.05), sharey=True); y = np.arange(len(st)); h = 0.38
for i, (ax, xl, top) in enumerate(zip(axs, ('EER (%)', 'Genuine utterances rejected, clean threshold (%)'), (32, 100))):
    for c, col, o in (('A', A, -h / 2), ('B', B, h / 2)):
        w = [val[c, s][i] for s, _ in st]
        ax.barh(y + o, w, h, color=col, label='Checkpoint ' + c)
        for yy, ww in zip(y + o, w): ax.text(ww + top * 0.012, yy, f'{ww:.1f}', va='center', ha='left', fontsize=6.6)
    ax.set_xlim(0, top); ax.set_xlabel(xl)
axs[0].set_yticks(y); axs[0].set_yticklabels([n for _, n in st]); axs[0].invert_yaxis(); axs[0].legend(frameon=False, loc='lower right', bbox_to_anchor=(1.0, 0.27))
fig.tight_layout(); fig.savefig(f'{O}/image1.pdf', bbox_inches='tight'); plt.close(fig); print({k: tuple(round(z, 1) for z in v) for k, v in val.items()})
# Fig. 3
L = [3, 5, 7, 11, 17, 21, 23]
geo = pd.read_csv(f'{R}/week04/geometry_all_stages.csv'); geo = geo[(geo.half == 'test') & (geo.cls == 'genuine')]; held = pd.read_csv(f'{R}/week5/heldout_stages.csv')
def line(m, s):
    d = geo[(geo.model == m) & (geo.stage == s)]
    if len(d): return d.set_index('layer').proj.reindex(L).values
    return held[(held.model == m) & (held.stage == s)][[f'proj_L{l}' for l in L]].values[0]
S = [('amrnb_4k75', 'AMR-NB 4.75', '#c8553d', '-'), ('opus_nb_6k', 'Opus 6 (held out)', '#7a2e20', '-'), ('g711u_loss10', 'G.711, 10% loss', '#e39a45', '-'), ('mp3_16k', 'MP3 16 (held out)', '#9a6bb5', '-'),
     ('noise_snr10', 'Noise 10 dB (held out)', '#2a6bdb', '--'), ('noise_snr20', 'Noise 20 dB (held out)', '#7ea8ec', '--'), ('lowpass_4k', 'Low-pass 4 kHz (held out)', '#5aa36b', ':')]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45), sharey=True)
for ax, m, t in zip(axs, ('A', 'B', 'SLS'), ('Checkpoint A', 'Checkpoint B', 'XLSR-SLS')):
    ax.axhline(1, ls='--', lw=0.7, color='0.55'); ax.axhline(0, lw=0.7, color='0.55')
    for s, n, c, ls in S: ax.plot(L, line(m, s), ls, marker='o', ms=2.8, lw=1.5, color=c, label=n)
    ax.set_title(t, fontsize=9); ax.set_xticks([3, 7, 11, 17, 23]); ax.set_xlabel('XLS-R layer')
axs[0].set_ylabel('Genuine drift along the\nclean real-to-fake axis')
hd, lb = axs[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, 0, 0.77, 1)); fig.legend(hd, lb, loc='center left', bbox_to_anchor=(0.77, 0.56), frameon=False, fontsize=8)
fig.savefig(f'{O}/image5.pdf', bbox_inches='tight'); plt.close(fig)
# Fig. 4
w = pd.read_csv(f'{R}/week3/layer_sweep.csv'); P = pd.read_csv(f'{R}/week3/fit_test_split.csv'); te = P[P.half == 'test'].utt
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.15))
for ax, (s, t) in zip(axs, (('amrnb_4k75', 'AMR-NB 4.75 kbit/s'), ('g711u_loss10', 'G.711, 10% loss'), ('opus_nb_8k', 'Opus 8 kbit/s'))):
    d = w[w.stage == s].sort_values('layer'); x = pd.read_csv(f'{R}/scores/eval__{s}.csv'); x = x[x.utt.isin(te)]; b = eer(x.score[x.label == 1].values, x.score[x.label == 0].values); print(s, round(b, 1))
    ax.fill_between(d.layer, 100 * d.eer_lo, 100 * d.eer_hi, color='#d6e2f7', lw=0); ax.plot(d.layer, 100 * d.eer, '-o', ms=3, lw=1.6, color='#2a6bdb', label='Test half (95% CI)')
    ax.plot(d.layer, 100 * d.fit_eer, '--', lw=1.2, color='0.3', label='Fit half (used to choose)'); ax.axhline(b, color='#c8553d', lw=1.2, label='No correction (test)'); ax.axvline(17, ls=':', lw=0.8, color='0.5')
    ax.set_title(t, fontsize=9); ax.set_xticks([3, 7, 11, 15, 19, 23]); ax.set_xlabel('XLS-R layer'); ax.set_ylim(0, None)
axs[0].set_ylabel('EER (%)'); hd, lb = axs[0].get_legend_handles_labels(); fig.legend(hd, lb, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{O}/image3.pdf', bbox_inches='tight')
