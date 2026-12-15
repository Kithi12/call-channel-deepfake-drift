"""Sir's task 2: speaker-clustered paired bootstrap for the behavioural results (A, B, XLSR-SLS).
Each draw resamples the 67 evaluation speakers with replacement and keeps every utterance of a drawn
speaker (genuine and spoof, all channel copies) together, so stage-minus-clean differences stay paired.
Usage: python3 speaker_bootstrap.py <repo dir> <out.csv> [n_draws]"""
import sys, os, numpy as np, pandas as pd

repo, out = sys.argv[1], sys.argv[2]
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
THR = {'A': -3.4372, 'B': -2.762, 'SLS': -9.364}          # clean development thresholds (paper, Section III-D)
SD = os.path.join(repo, 'week04', 'scores')

def eer(tar, non):
    # identical to pilot_lib.det_curve / eer (Tak et al.'s compute_det_curve)
    n = tar.size + non.size
    s = np.concatenate([tar, non]); l = np.concatenate([np.ones(tar.size), np.zeros(non.size)])
    idx = np.argsort(s, kind='mergesort'); l = l[idx]
    tsum = np.cumsum(l); nsum = non.size - (np.arange(1, n + 1) - tsum)
    frr = np.concatenate([[0], tsum / tar.size]); far = np.concatenate([[1], nsum / non.size])
    i = np.argmin(np.abs(frr - far)); return float(np.mean([frr[i], far[i]]))

def metrics(sc, ss, y, w, t):
    """sc, ss: clean and stage scores; y: 1 genuine / 0 spoof; w: draw multiplicity per utterance."""
    g, f = y == 1, y == 0
    wg, wf = w[g], w[f]
    rej = lambda s: np.sum(wg * (s[g] < t)) / wg.sum()
    acc = lambda s: np.sum(wf * (s[f] >= t)) / wf.sum()
    gs = np.sum(wg * (ss[g] - sc[g])) / wg.sum(); fs = np.sum(wf * (ss[f] - sc[f])) / wf.sum()
    rg, rf = np.repeat(np.arange(g.sum()), wg), np.repeat(np.arange(f.sum()), wf)
    e_c = eer(sc[g][rg], sc[f][rf]); e_s = eer(ss[g][rg], ss[f][rf])
    return dict(d_real_rejected=rej(ss) - rej(sc), d_fakes_accepted=acc(ss) - acc(sc),
                genuine_shift=gs, spoof_shift=fs, shift_contrast=gs - fs, d_eer=e_s - e_c,
                real_rejected=rej(ss), fakes_accepted=acc(ss), eer=e_s)

rng = np.random.default_rng(20261205)
rows = []
stages = sorted({f.split('__', 1)[1][:-4] for f in os.listdir(SD)} - {'clean'})
for m in ('A', 'B', 'SLS'):
    c = pd.read_csv(f'{SD}/{m}__clean.csv')
    spk = np.array(sorted(c.speaker.unique())); sidx = {s: i for i, s in enumerate(spk)}
    u_spk = c.speaker.map(sidx).values; y = c.label.values
    draws = rng.integers(0, len(spk), size=(NB, len(spk)))
    W = np.zeros((NB, len(c)), dtype=int)
    for b in range(NB):
        cnt = np.bincount(draws[b], minlength=len(spk)); W[b] = cnt[u_spk]
    for st in stages:
        s = pd.read_csv(f'{SD}/{m}__{st}.csv').set_index('utt').loc[c.utt]
        sc, ss = c.score.values, s.score.values
        point = metrics(sc, ss, y, np.ones(len(c), dtype=int), THR[m])
        bs = pd.DataFrame([metrics(sc, ss, y, W[b], THR[m]) for b in range(NB)])
        for k, v in point.items():
            lo, hi = np.percentile(bs[k], [2.5, 97.5])
            rows.append(dict(model=m, stage=st, metric=k, value=v, lo=lo, hi=hi, n_speakers=len(spk), n_draws=NB))
        print(m, st, 'done', flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
print('written', out)
