"""Forward-equivalence test of our Hugging Face port against the ORIGINAL fairseq implementations
(sir's task 1), run with random weights so that every parameter is exercised:
  * Tak et al.'s SSL-AASIST (model.py, fairseq commit a540213 as bundled in their repository)
  * Zhang et al.'s XLSR-SLS (model.py, with the one-line fairseq change bundled in their repository)
Each original model is built, given random weights (LayerNorm, BatchNorm statistics and biases included), saved in the
authors' checkpoint format and loaded through our released port (pilot_lib.build_ssl_aasist, sls_port.build_sls).
Compared: detector scores, the time-averaged output of all 24 layers, and the effect of adding a vector to layer 17.
Usage (Python 3.9, torch 1.13, fairseq a540213, transformers 4.40):
  python parity_local.py <tak repo> <sls repo> <sls fairseq wav2vec2.py> <out.json>"""
import sys, os, json, types, importlib.util, re
import numpy as np, torch
torch.set_grad_enabled(False)
tak_dir, sls_dir, sls_w2v, out = sys.argv[1:5]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fairseq
from fairseq.models.wav2vec import wav2vec2 as W
from fairseq.models.wav2vec.wav2vec2 import Wav2Vec2Model, Wav2Vec2Config

# XLS-R 300M architecture (fairseq names); dropouts are inactive in eval mode
XCFG = dict(extractor_mode='layer_norm', encoder_layers=24, encoder_embed_dim=1024, encoder_ffn_embed_dim=4096,
            encoder_attention_heads=16, activation_fn='gelu', layer_norm_first=True, conv_bias=True,
            conv_feature_layers='[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2', conv_pos=128, conv_pos_groups=16,
            final_dim=768, quantize_targets=True, latent_vars=320, latent_groups=2, feature_grad_mult=1.0,
            dropout=0.1, attention_dropout=0.1, activation_dropout=0.0, encoder_layerdrop=0.0, dropout_input=0.1,
            dropout_features=0.1)

def randomise(module, seed):
    g = torch.Generator().manual_seed(seed)
    for n, p in module.named_parameters():
        if p.dim() == 1 and ('norm' in n or 'bn' in n) and n.endswith('weight'):
            p.copy_(1 + 0.2 * torch.randn(p.shape, generator=g))
        elif n.endswith('bias'):
            p.copy_(0.05 * torch.randn(p.shape, generator=g))
        else:
            p.add_(0.01 * torch.randn(p.shape, generator=g))
    for n, b in module.named_buffers():
        if n.endswith('running_mean'): b.copy_(0.1 * torch.randn(b.shape, generator=g))
        if n.endswith('running_var'): b.copy_(1 + 0.3 * torch.rand(b.shape, generator=g))

SEED = [0]
def fake_loader(paths, *a, **k):
    SEED[0] += 1; torch.manual_seed(100 + SEED[0])
    return [Wav2Vec2Model(Wav2Vec2Config(**XCFG))], None, None
fairseq.checkpoint_utils.load_model_ensemble_and_task = fake_loader

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m

# ---- test inputs: 64,600 samples each (Tak's input length); speech-like, noise, chirp, near-silence, tiled short clip
sr, n = 16000, 64600; t = np.arange(n) / sr; rng = np.random.default_rng(7)
f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t)
voiced = sum(np.sin(2 * np.pi * k * np.cumsum(f0) / sr) / k for k in range(1, 15)) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) ** 2
short = rng.standard_normal(9000) * np.hanning(9000)
X = np.stack([0.1 * voiced, 0.05 * rng.standard_normal(n), 0.2 * np.sin(2 * np.pi * (200 + 1500 * t) * t),
              1e-4 * rng.standard_normal(n), np.tile(0.3 * short, n // 9000 + 1)[:n],
              0.1 * voiced + 0.02 * rng.standard_normal(n)]).astype(np.float32)
x = torch.tensor(X)

def fs_layer_means(net_fs_w2v, run, shift=None):
    """Original: time-averaged output of each fairseq encoder layer (unpadded frames), optional vector added at a layer."""
    store, hs = {}, []
    for l, lay in enumerate(net_fs_w2v.encoder.layers):
        def hook(m, i, o, l=l):
            h = o[0]
            if shift is not None and l == shift[0]:
                h = h + torch.as_tensor(shift[1], dtype=h.dtype); o = (h,) + tuple(o[1:])
            store[l] = h
            return o
        hs.append(lay.register_forward_hook(hook))
    try:
        s = run()
    finally:
        for h in hs: h.remove()
    T = 201                                            # real frames for 64,600 samples
    L = np.stack([store[l][:T].mean(0).numpy() for l in range(24)], 1)   # B x 24 x 1024
    return s, L

def hf_layer_means(P, net, run, shift=None):
    # the shift hook is registered before the taps, so the recorded layer includes the shift (as in the original hook)
    if shift is None:
        with P.LayerTaps(net, range(24)) as tp:
            s = run()
    else:
        with P.LayerShift(net, shift[0], shift[1]):
            with P.LayerTaps(net, range(24)) as tp:
                s = run()
    return s, np.stack([tp.store[l] for l in range(24)], 1)

def compare(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64); d = np.abs(a - b)
    return dict(max_abs=float(d.max()), median_abs=float(np.median(d)), max_rel=float((d / (np.abs(b) + 1e-6)).max()),
                scale=float(np.abs(b).mean()))

import gc
PART = os.environ.get('PART', 'both')
R = {'part': PART, 'torch': torch.__version__, 'fairseq_commit': 'a54021305d6b3c4c5959ac9395135f63202db8f1'}
import transformers; R['transformers'] = transformers.__version__
import pilot_lib as P
vec = (np.random.default_rng(3).standard_normal(1024) * 0.5).astype(np.float32)

# ================= SSL-AASIST (Tak et al.) =================
if PART in ('both', 'tak'):
  exec(compile(r'''
tak = load('tak_model', os.path.join(tak_dir, 'model.py'))
net_o = tak.Model(None, 'cpu'); randomise(net_o, 1); net_o.eval()
torch.save(net_o.state_dict(), '/tmp/tak_random.pth')
import gc as _g
s_o, L_o = fs_layer_means(net_o.ssl_model.model, lambda: net_o(x))
emb_o = net_o.ssl_model.extract_feat(x)
assert not net_o.ssl_model.model.training, 'original front end switched itself to training mode'
s_os, L_os = fs_layer_means(net_o.ssl_model.model, lambda: net_o(x), shift=(17, vec))
o_training = bool(net_o.ssl_model.model.training); del net_o; _g.collect()
np.savez('/tmp/tak_orig_out.npz', X=X, s=s_o.numpy(), L=L_o, emb=emb_o.numpy(), s_shift=s_os.numpy(), L_shift=L_os, vec=vec)

sys.modules.pop('model', None)
net_p, rep = P.build_ssl_aasist(tak_dir, '/tmp/tak_random.pth', 'cpu')
s_p, L_p = hf_layer_means(P, net_p, lambda: net_p(x))
emb_p = net_p.ssl_model.extract_feat(x)
s_ps, L_ps = hf_layer_means(P, net_p, lambda: net_p(x), shift=(17, vec))
s_pz, L_pz = hf_layer_means(P, net_p, lambda: net_p(x), shift=(17, np.zeros(1024, np.float32)))
R['ssl_aasist'] = dict(
    load_report=rep,
    logits=compare(s_p.numpy(), s_o.numpy()), score_bonafide=compare(s_p[:, 1].numpy(), s_o[:, 1].numpy()),
    final_embedding=compare(emb_p.numpy(), emb_o.numpy()),
    layers_max_abs=[compare(L_p[:, l], L_o[:, l])['max_abs'] for l in range(24)],
    layers_scale=[compare(L_p[:, l], L_o[:, l])['scale'] for l in range(24)],
    shift17_logits=compare(s_ps.numpy(), s_os.numpy()),
    shift17_layers_max_abs=max(compare(L_ps[:, l], L_os[:, l])['max_abs'] for l in range(24)),
    shift17_effect_on_score=float(np.abs(s_ps[:, 1] - s_p[:, 1]).max()),
    shift17_layers_below_unchanged=bool(np.array_equal(L_ps[:, :17], L_p[:, :17])),
    shift17_layer17_moved_by_vec=float(np.abs(L_ps[:, 17] - L_p[:, 17] - vec).max()),
    zero_shift_identical=bool(torch.equal(s_pz, s_p) and np.array_equal(L_pz, L_p)),
    orig_front_end_training_mode=o_training)

''', 'tak', 'exec'))
  for _v in ('net_o', 'net_p'): globals().pop(_v, None)
  gc.collect()
# ================= XLSR-SLS (Zhang et al.) =================
if PART in ('both', 'sls'):
  exec(compile(r'''
# their bundled fairseq differs from a540213 in one line: layer results are collected when tgt_layer is None
src = open(sls_w2v).read()
i = src.index('class TransformerEncoder(nn.Module):'); j = src.index('    def extract_features(self, x, padding_mask=None, tgt_layer=None):', i)
k = src.index('\n    def ', j + 10)
fn_src = 'def extract_features' + src[j + len('    def extract_features'):k].replace('\n    ', '\n')
ns = dict(W.__dict__); exec(fn_src, ns)
orig_extract = W.TransformerEncoder.extract_features
W.TransformerEncoder.extract_features = ns['extract_features']
sls = load('sls_model', os.path.join(sls_dir, 'model.py'))
net_so = sls.Model(None, 'cpu'); randomise(net_so, 2); net_so.eval()
torch.save(net_so.state_dict(), '/tmp/sls_random.pth')
s_so, L_so = fs_layer_means(net_so.ssl_model.model, lambda: net_so(x))
s_sos, L_sos = fs_layer_means(net_so.ssl_model.model, lambda: net_so(x), shift=(17, vec))
_, lr = net_so.ssl_model.extract_feat(x)
R['sls_layer_results_returned'] = len(lr)
del net_so, lr; import gc as _g; _g.collect()
np.savez('/tmp/sls_orig_out.npz', X=X, s=s_so.numpy(), L=L_so, s_shift=s_sos.numpy(), L_shift=L_sos, vec=vec)
import sls_port
net_sp = sls_port.build_sls('/tmp/sls_random.pth', 'cpu')
s_sp, L_sp = hf_layer_means(P, net_sp, lambda: net_sp(x))
s_sps, L_sps = hf_layer_means(P, net_sp, lambda: net_sp(x), shift=(17, vec))
gate_shift = net_sp.last_gates.copy()
_ = net_sp(x); gate_base = net_sp.last_gates.copy()
R['xlsr_sls'] = dict(
    logits=compare(s_sp.numpy(), s_so.numpy()), score_bonafide=compare(s_sp[:, 1].numpy(), s_so[:, 1].numpy()),
    layers_max_abs=[compare(L_sp[:, l], L_so[:, l])['max_abs'] for l in range(24)],
    layers_scale=[compare(L_sp[:, l], L_so[:, l])['scale'] for l in range(24)],
    shift17_logits=compare(s_sps.numpy(), s_sos.numpy()),
    shift17_effect_on_score=float(np.abs(s_sps[:, 1] - s_sp[:, 1]).max()),
    shift17_changes_gate17=float(np.abs(gate_shift[:, 17] - gate_base[:, 17]).max()),
    shift17_gates_below_unchanged=bool(np.allclose(gate_shift[:, :17], gate_base[:, :17], atol=0)),
    shift17_changes_layers_above=float(np.abs(L_sps[:, 18:] - L_sp[:, 18:]).max()))
W.TransformerEncoder.extract_features = orig_extract
''', 'sls', 'exec'))
json.dump(R, open(out, 'w'), indent=1)
for k in [k for k in ('ssl_aasist', 'xlsr_sls') if k in R]:
    r = R[k]; print(k, '| logits max abs', f"{r['logits']['max_abs']:.2e}", '| worst layer max abs', f"{max(r['layers_max_abs']):.2e}",
                       '| mean |layer| ', f"{np.mean(r['layers_scale']):.3f}", '| shift17 logits max abs', f"{r['shift17_logits']['max_abs']:.2e}",
                       '| shift17 effect', f"{r['shift17_effect_on_score']:.3f}")
print(json.dumps({k: v for k, v in R.items() if k not in ('ssl_aasist', 'xlsr_sls')}, indent=1))
for k in [k for k in ('ssl_aasist', 'xlsr_sls') if k in R]: print({kk: v for kk, v in R[k].items() if not isinstance(v, (list, dict))})
