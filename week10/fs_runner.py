
import sys, os, json, numpy as np, torch, importlib.util
torch.set_grad_enabled(False)
kind, repo, ckpt, sls_w2v, inp, out = sys.argv[1:7]
os.chdir('/kaggle/working')                      # the authors' code loads xlsr2_300m.pt from the working directory
from fairseq.models.wav2vec import wav2vec2 as W
if kind == 'sls':                                # Zhang et al.'s fairseq differs in one line: collect layer results
    src = open(sls_w2v).read(); i = src.index('class TransformerEncoder(nn.Module):')
    j = src.index('    def extract_features(self, x, padding_mask=None, tgt_layer=None):', i); k = src.index('\n    def ', j + 10)
    ns = dict(W.__dict__); exec('def extract_features' + src[j + len('    def extract_features'):k].replace('\n    ', '\n'), ns)
    W.TransformerEncoder.extract_features = ns['extract_features']
spec = importlib.util.spec_from_file_location('orig_model', os.path.join(repo, 'model.py'))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
net = M.Model(None, 'cpu')
sd = torch.load(ckpt, map_location='cpu')
for key in ('state_dict', 'model'):
    if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict): sd = sd[key]
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
res = net.load_state_dict(sd, strict=False)
net.eval()
z = np.load(inp); X = torch.tensor(z['X']); S, L = [], []
layers = net.ssl_model.model.encoder.layers
for b in range(0, len(X), 4):
    store = {}
    hs = [lay.register_forward_hook(lambda m, i, o, l=l: store.__setitem__(l, o[0])) for l, lay in enumerate(layers)]
    s = net(X[b:b + 4]); [h.remove() for h in hs]
    S.append(s.numpy()); L.append(np.stack([store[l][:201].mean(0).numpy() for l in range(24)], 1))
np.savez(out, s=np.concatenate(S), L=np.concatenate(L), training=net.ssl_model.model.training,
         missing=np.array(res.missing_keys, dtype=object), unexpected=np.array(res.unexpected_keys, dtype=object))
print(kind, 'done', len(X))
