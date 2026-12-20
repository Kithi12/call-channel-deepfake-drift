"""Speaker-level 95% intervals for the test-half EER of every method in Table 7 (1,000 resamples of the 34 held-out speakers).

Run from the repository root:  python week3/speaker_level_table7.py   -> week3/speaker_level_table7.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from pilot_lib import eer as _eer, speaker_split
sub = pd.read_csv('subset.csv'); EV = sub[sub.part == 'eval'].reset_index(drop=True)
EV['half'] = speaker_split(EV.speaker.values, 1234)
T = EV[EV.half == 'test'].reset_index(drop=True); y, spk = T.label.values, T.speaker.values
W = pd.read_csv('week3/per_utterance_scores_week3.csv.gz'); W = W[W.part == 'test']
tag = lambda t: W[W.tag == t].set_index('utt').score.reindex(T.utt).values
base = lambda st: pd.read_csv(f'scores/eval__{st}.csv').set_index('utt').score.reindex(T.utt).values
eer = lambda s, yy: 100 * _eer(s[yy == 1], s[yy == 0])[0]
us = np.unique(spk); idx = {s: np.where(spk == s)[0] for s in us}; rng = np.random.default_rng(7)
BS = [np.concatenate([idx[s] for s in rng.choice(us, len(us))]) for _ in range(1000)]
rows = []
for st in ['amrnb_4k75', 'g711u_loss10', 'opus_nb_8k']:
    M = {'none': base(st), **{m: tag(f'{st}__{t}__L17') for m, t in [('paired', 'shift'), ('unpaired', 'unpaired'), ('leace', 'leace'),
         ('coral', 'coral'), ('nap1', 'nap1'), ('nap4', 'nap4'), ('nap16', 'nap16'), ('mix10', 'mix10'), ('mix90', 'mix90')]}}
    for m, s in M.items():
        assert not np.isnan(s).any(), (st, m)
        v = [eer(s[b], y[b]) for b in BS]
        rows.append(dict(stage=st, method=m, eer=eer(s, y), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
pd.DataFrame(rows).round(1).to_csv('week3/speaker_level_table7.csv', index=False)
print(pd.DataFrame(rows).round(1).to_string(index=False))
