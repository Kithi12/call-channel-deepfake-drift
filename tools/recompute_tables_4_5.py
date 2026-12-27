"""Values added in v1.8.0, recomputed from the released scores (no GPU, no audio).
1. Table 4: real callers rejected by checkpoint A at the mid-gap threshold.
2. Section III-C: effect of the pairs whose estimated codec delay is off (AMR-NB 4.75 kbit/s).
3. Table 5: EER beside each share of the genuine-score drop (layer-17 interventions).
Usage: python tools/recompute_tables_4_5.py   (from the repository root)"""
import glob, os, sys
import numpy as np, pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else '.'


def eer(t, n):
    """EER (%) as in the SSL-AASIST evaluation code (t: genuine scores, n: spoof scores)."""
    a = np.concatenate([t, n]); l = np.concatenate([np.ones(len(t)), np.zeros(len(n))])[np.argsort(a, kind='mergesort')]
    ts = np.cumsum(l); ns = len(n) - (np.arange(1, len(a) + 1) - ts)
    frr = np.concatenate([[0], ts / len(t)]); far = np.concatenate([[1], ns / len(n)])
    k = np.argmin(abs(frr - far)); return 50 * (frr[k] + far[k])


def split(d, c='score'): return d[c][d.label == 1].values, d[c][d.label == 0].values


g, s = split(pd.read_csv(f'{R}/scores/dev__clean.csv'))
clean_thr, mid = s.max(), (np.percentile(g, 1) + np.percentile(s, 99)) / 2
print(f'Table 4. Checkpoint A, clean threshold {clean_thr:.3f}, mid-gap threshold {mid:.3f}')
for f in sorted(glob.glob(f'{R}/scores/eval__*.csv')):
    g, s = split(pd.read_csv(f))
    print(f'  {os.path.basename(f)[6:-4]:26s} EER {eer(g, s):5.1f}  rejected {100 * (g < clean_thr).mean():5.1f}  at mid-gap {100 * (g < mid).mean():5.1f}')

x = pd.read_csv(f'{R}/scores/eval__amrnb_4k75.csv'); usual = x.lag.mode()[0]; ok = x[(x.lag - usual).abs() <= 16]
w = pd.read_csv(f'{R}/week3/per_utterance_scores_week3.csv.gz'); w = w[(w.part == 'test') & (w.tag == 'amrnb_4k75__shift__L17')]
print(f'\nSection III-C. AMR-NB 4.75: usual delay {usual} samples, {len(x) - len(ok)} of {len(x)} pairs more than 1 ms away')
print(f'  EER, all pairs {eer(*split(x)):.1f}, without them {eer(*split(ok)):.1f}')
print(f'  EER after the layer-17 correction (test half), all pairs {eer(*split(w)):.1f}, without them {eer(*split(w[w.utt.isin(ok.utt)])):.1f}')

print('\nTable 5. Share (%) of the genuine-score drop / EER (%)')
cols = ['call', 'add_own_drift', 'add_projected', 'add_orthogonal', 'add_projected_shuffled', 'add_mean_drift_v', 'remove_mean_drift_v',
        'remove_projected', 'remove_orthogonal', 'remove_random_orth_matched', 'remove_own_drift']
T = {}
for m in ('A', 'B', 'SLSm'):
    for st in ('amrnb_4k75', 'g711u_loss10', 'opus_nb_8k'):
        q = pd.read_csv(f'{R}/week10/intervention_scores_v2_{m}_L17_{st}.csv'); b = q[q.label == 1]; drop = (b.clean - b.call).mean()
        T[m, st] = [f"{100 * ((b[c] - b.call) if c.startswith('remove') else (b.clean - b[c])).mean() / drop:.0f} / {eer(*split(q, c)):.1f}" for c in cols]
print(pd.DataFrame(T, index=cols).to_string())
