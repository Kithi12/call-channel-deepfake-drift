"""Our port under a current stack (torch 2.x, transformers 5.x, no fairseq installed) against the saved outputs of
the ORIGINAL fairseq models from parity_local.py (same random weights, same inputs).
Usage: python parity_modern.py <tak repo> <out.json>"""
import sys, os, json, numpy as np, torch
torch.set_grad_enabled(False)
tak_dir, out = sys.argv[1:3]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformers, pilot_lib as P, sls_port

def compare(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64); d = np.abs(a - b)
    return dict(max_abs=float(d.max()), median_abs=float(np.median(d)), scale=float(np.abs(b).mean()))

def run(net, X, shift=None):
    x = torch.tensor(X)
    if shift is None:
        with P.LayerTaps(net, range(24)) as tp:
            s = net(x)
    else:
        with P.LayerShift(net, 17, shift):
            with P.LayerTaps(net, range(24)) as tp:
                s = net(x)
    return s.numpy(), np.stack([tp.store[l] for l in range(24)], 1)

R = {'torch': torch.__version__, 'transformers': transformers.__version__, 'fairseq_installed': False}
for name, build, ref in (('ssl_aasist', lambda: P.build_ssl_aasist(tak_dir, '/tmp/tak_random.pth', 'cpu')[0], '/tmp/tak_orig_out.npz'),
                         ('xlsr_sls', lambda: sls_port.build_sls('/tmp/sls_random.pth', 'cpu'), '/tmp/sls_orig_out.npz')):
    z = np.load(ref); net = build()
    s, L = run(net, z['X']); s2, L2 = run(net, z['X'])                 # repeat on the same stack
    ss, Ls = run(net, z['X'], z['vec'])
    R[name] = dict(score_bonafide=compare(s[:, 1], z['s'][:, 1]), logits=compare(s, z['s']),
                   layers_worst_max_abs=max(compare(L[:, l], z['L'][:, l])['max_abs'] for l in range(24)),
                   layers_mean_scale=float(np.mean([np.abs(z['L'][:, l]).mean() for l in range(24)])),
                   shift17_logits=compare(ss, z['s_shift']),
                   shift17_layers_worst_max_abs=max(compare(Ls[:, l], z['L_shift'][:, l])['max_abs'] for l in range(24)),
                   repeat_same_stack_max_abs=float(max(np.abs(s - s2).max(), np.abs(L - L2).max())),
                   score_rank_identical=bool((np.argsort(s[:, 1]) == np.argsort(z['s'][:, 1])).all()))
    del net
json.dump(R, open(out, 'w'), indent=1); print(json.dumps(R, indent=1))
