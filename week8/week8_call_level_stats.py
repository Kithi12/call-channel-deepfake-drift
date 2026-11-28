"""Call-level statistics for the WhatsApp calls (paper Section V-H).
Reads week8/realcall_scores.csv; writes week8/call_level_stats.csv and prints a summary.
Each clip's three copies (original, no-call, call) stay together in one row; the bootstrap resamples whole calls."""
import sys, numpy as np, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else 'week8/realcall_scores.csv'
out = sys.argv[2] if len(sys.argv) > 2 else 'week8/call_level_stats.csv'
TH = {'A': -3.4372, 'B': -2.762, 'SLS': -9.364}          # clean development EER thresholds
D = pd.read_csv(src); G = D[D.label == 1].copy(); S = D[D.label == 0].copy()
calls = np.sort(D.playlist.unique()); rng = np.random.default_rng(1234); NB = 10000
print('genuine clips', len(G), '| spoofed', len(S), '| calls', len(calls), '| genuine clips per call', G.groupby('playlist').size().agg(['min', 'max']).tolist())
def stats(df, m, a, b):
    t = TH[m]; d = df[f'{m}_{b}'] - df[f'{m}_{a}']
    return dict(shift=d.mean(), rej_a=(df[f'{m}_{a}'] < t).mean(), rej_b=(df[f'{m}_{b}'] < t).mean())
rows = []
for m in TH:
    for a, b, name in (('original', 'nocall', 'loudspeaker+room+microphone'), ('nocall', 'whatsapp', 'received call path'), ('original', 'whatsapp', 'total')):
        base = stats(G, m, a, b)
        idx = {c: np.where(G.playlist.values == c)[0] for c in calls}
        bs_shift, bs_drej = [], []
        for _ in range(NB):
            ii = np.concatenate([idx[c] for c in rng.choice(calls, len(calls))]); s = stats(G.iloc[ii], m, a, b)
            bs_shift.append(s['shift']); bs_drej.append(s['rej_b'] - s['rej_a'])
        loo = [stats(G[G.playlist != c], m, a, b) for c in calls]
        per_call = G.groupby('playlist').apply(lambda g: (g[f'{m}_{b}'] - g[f'{m}_{a}']).mean())
        sp = stats(S, m, a, b)
        rows.append(dict(model=m, effect=name, n_genuine=len(G),
            genuine_shift=base['shift'], shift_lo=np.percentile(bs_shift, 2.5), shift_hi=np.percentile(bs_shift, 97.5),
            rej_before=base['rej_a'], rej_after=base['rej_b'], n_rej_before=int(round(base['rej_a'] * len(G))), n_rej_after=int(round(base['rej_b'] * len(G))),
            d_rej=base['rej_b'] - base['rej_a'], d_rej_lo=np.percentile(bs_drej, 2.5), d_rej_hi=np.percentile(bs_drej, 97.5),
            loo_shift_min=min(l['shift'] for l in loo), loo_shift_max=max(l['shift'] for l in loo),
            loo_drej_min=min(l['rej_b'] - l['rej_a'] for l in loo), loo_drej_max=max(l['rej_b'] - l['rej_a'] for l in loo),
            calls_with_negative_shift=int((per_call < 0).sum()), per_call_shift_min=per_call.min(), per_call_shift_max=per_call.max(),
            spoof_shift=sp['shift']))
R = pd.DataFrame(rows); R.to_csv(out, index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(R.round(3).to_string())
