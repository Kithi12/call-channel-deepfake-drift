import torch, torch.nn as nn, torch.nn.functional as F
from transformers import Wav2Vec2Model
import pilot_lib as P

class _SSL(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = Wav2Vec2Model(cfg)

class XLSRSLS(nn.Module):
    """Zhang et al.'s SLS back end: every XLS-R layer output (as fairseq layer_results) is time-pooled, gated by a
    learned sigmoid (fc0), the gated layers are summed, then BatchNorm, SELU, 3x3 max-pool, fc1, SELU, fc3, SELU,
    log-softmax. Index 1 = bona fide. Layer outputs are taken with forward hooks, so LayerTaps/LayerShift work as for A."""
    def __init__(self, cfg):
        super().__init__()
        self.ssl_model = _SSL(cfg)
        self.fc0 = nn.Linear(1024, 1)
        self.first_bn = nn.BatchNorm2d(1)
        self.fc1 = nn.Linear(22847, 1024)
        self.fc3 = nn.Linear(1024, 2)
        self.last_gates = None
    def forward(self, x):
        if x.ndim == 3:
            x = x[..., 0]
        outs = []
        hs = [l.register_forward_hook(lambda m, i, o: outs.append(o[0] if isinstance(o, tuple) else o))
              for l in self.ssl_model.model.encoder.layers]
        try:
            self.ssl_model.model(x)
        finally:
            for h in hs:
                h.remove()
        L = torch.stack(outs, 1)                               # B, 24, T, 1024
        g = torch.sigmoid(self.fc0(L.mean(2)))                 # B, 24, 1
        self.last_gates = g[..., 0].detach().float().cpu().numpy()
        f = (L * g[..., None]).sum(1, keepdim=True)            # B, 1, T, 1024
        f = F.max_pool2d(F.selu(self.first_bn(f)), (3, 3))
        f = F.selu(self.fc1(torch.flatten(f, 1)))
        return F.log_softmax(F.selu(self.fc3(f)), dim=1)

def build_sls(path, device):
    try:
        sd = torch.load(path, map_location='cpu')
    except Exception:
        sd = torch.load(path, map_location='cpu', weights_only=False)   # public benchmark checkpoint
    for key in ('state_dict', 'model'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    k0 = next(k for k in sd if k.endswith('encoder.layers.0.self_attn.k_proj.weight'))
    pre = k0[:-len('encoder.layers.0.self_attn.k_proj.weight')]
    fs = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    rest = {k: v for k, v in sd.items() if not k.startswith(pre)}
    n_layers = 1 + max(int(k.split('.')[2]) for k in fs if k.startswith('encoder.layers.'))
    net = XLSRSLS(P.xlsr_config(n_layers, 'feature_extractor.conv_layers.0.0.bias' in fs))
    mapped, unused, missing = P.map_fairseq_to_hf(fs, net.ssl_model.model.state_dict().keys())
    bad = [k for k in unused if not k.startswith(P.IGNORED_FS_PREFIXES)]
    missing = [k for k in missing if k != 'masked_spec_embed']
    assert not bad and not missing, f'XLS-R mapping failed: {bad[:10]} {missing[:10]}'
    # back end: match by name, else by shape
    want = {k: v.shape for k, v in net.state_dict().items() if not k.startswith('ssl_model.')}
    back = {}
    for k, v in rest.items():
        if k in want and tuple(v.shape) == tuple(want[k]):
            back[k] = v
    if len(back) < len([k for k in want if 'num_batches_tracked' not in k]):
        groups = {}
        for k, v in rest.items():
            groups.setdefault(k.rsplit('.', 1)[0], {})[k.rsplit('.', 1)[1]] = v
        for g, p in groups.items():
            w = p.get('weight')
            if w is not None and tuple(w.shape) == (1, 1024): tgt = 'fc0'
            elif w is not None and tuple(w.shape) == (1024, 22847): tgt = 'fc1'
            elif w is not None and tuple(w.shape) == (2, 1024): tgt = 'fc3'
            elif 'running_mean' in p and p['running_mean'].numel() == 1: tgt = 'first_bn'
            else: continue
            for n, v in p.items():
                back[f'{tgt}.{n}'] = v
    full = {'ssl_model.model.' + k: v for k, v in mapped.items()}
    if 'masked_spec_embed' in net.ssl_model.model.state_dict():
        full.setdefault('ssl_model.model.masked_spec_embed', net.ssl_model.model.masked_spec_embed.detach())
    full.update(back)
    res = net.load_state_dict(full, strict=False)
    miss = [k for k in res.missing_keys if 'num_batches_tracked' not in k]
    assert not miss, f'XLSR-SLS back end not loaded: {miss}. Back-end keys in the file: {[(k, tuple(v.shape)) for k, v in rest.items()]}'
    return net.to(device).eval()

