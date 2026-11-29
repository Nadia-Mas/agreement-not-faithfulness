"""Shared loading and scoring for the full RQ1/RQ2 runs (decided 2026-11-25).
Models: medgemma, nexus (own cache), qwen3vl8b, medgemma4b (den365 cache). Score s = logP(yes)-logP(no)
at the answer position after the prefill. Nothing here prints case-level data."""
import sys, json, hashlib, importlib.util
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoProcessor
import paths
R = paths.ROOT; O = paths.OUT; G = 8
MODELS4 = ('medgemma', 'nexus', 'qwen3vl8b', 'medgemma4b')
import registry as B; OWN = B.CACHE
import models_extra; models_extra.patch(B); EXTRA = B.CACHE

import os
SPLIT = os.environ.get('FV_SPLIT', 'trainval'); assert SPLIT in ('trainval', 'test')
def P(kind):
    """Output folder for this split: train+val keeps the original names, test gets a '_test' suffix."""
    return O/kind if SPLIT == 'trainval' else O/({'q2_trainval': 'q2'}.get(kind, kind) + '_test')
def questions():
    qf = O/'questions_full_v4.json'
    if SPLIT == 'trainval':
        D = [q for q in json.load(open(qf)) if q['split'] in ('train', 'val')]
        assert len(D) == 1393 and not any(q['split'] == 'test' for q in D)
    else:
        assert (O/'TEST_PROTOCOL_FROZEN').exists(), 'test split is locked until the protocol is frozen'
        D = [q for q in json.load(open(qf)) if q['split'] == 'test']; assert len(D) == 229
    return D, hashlib.sha256(qf.read_bytes()).hexdigest()

def key(q): return q['dicom_id'] + '__' + q['finding'].replace(' ', '_')

def image(q):
    p = paths.IMAGES/q['image_path']; b = p.read_bytes()
    assert hashlib.sha256(b).hexdigest() == q['image_sha256']
    return Image.open(p).convert('RGB')

class M:
    def __init__(self, name):
        assert name in MODELS4
        self.name = name; mid, rev, cls, dt, kw, ip = B.MODELS[name]; self.dt = dt
        cache = OWN if name in ('medgemma', 'nexus') else EXTRA
        snap = cache/('models--' + mid.replace('/', '--'))/'snapshots'/rev; assert snap.is_dir(), snap
        self.cfg = dict(model=mid, revision=rev, dtype=str(dt), attn='eager', processor_kwargs=kw, prefix=B.PREFIX)
        self.proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True, **kw)
        assert type(self.proc.image_processor).__name__ == ip
        self.model = cls.from_pretrained(str(snap), local_files_only=True, torch_dtype=dt, attn_implementation='eager').to('cuda').eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        enc = lambda s: self.proc.tokenizer.encode(s, add_special_tokens=False); pre = enc(B.PREFIX)
        t = {w: enc(B.PREFIX + w) for w in ('yes', 'no')}
        assert all(v[:len(pre)] == pre and len(v) == len(pre) + 1 for v in t.values())
        self.yes, self.no = t['yes'][-1], t['no'][-1]
        c = self.model.config; self.itok = getattr(c, 'image_token_id', None) or getattr(c, 'image_token_index')

    def inp(self, img, prompt):
        m = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': prompt}]},
             {'role': 'assistant', 'content': [{'type': 'text', 'text': B.PREFIX}]}]
        return self.proc.apply_chat_template(m, tokenize=True, continue_final_message=True, return_dict=True, return_tensors='pt')

    def score(self, imgs, prompt, bs=8):
        """Returns s for each image (batched, inference only) and argmax token ids."""
        S, T = [], []
        for i in range(0, len(imgs), bs):
            xs = [self.inp(im, prompt) for im in imgs[i:i + bs]]
            b = {k: torch.cat([x[k] for x in xs]).to('cuda') for k in xs[0]}
            b = {k: v.to(self.dt) if v.is_floating_point() else v for k, v in b.items()}
            with torch.inference_mode(): lg = self.model(**b, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            lp = lg.log_softmax(-1); S += (lp[:, self.yes] - lp[:, self.no]).tolist(); T += lg.argmax(-1).tolist()
        return np.array(S), T

def edges(W, H, g=G): return np.linspace(0, H, g + 1).astype(int), np.linspace(0, W, g + 1).astype(int)

def occlude(a, cells, fill, ys, xs):
    """a: HxWx3 uint8; cells: iterable of (i,j) on the 8x8 grid; fill: scalar or HxWx3 array."""
    c = a.copy()
    for i, j in cells:
        sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1])); c[sl] = fill if np.isscalar(fill) else fill[sl]
    return Image.fromarray(c)

def rank(a): return np.argsort(np.argsort(np.asarray(a, float).ravel(), kind='stable'), kind='stable').astype(float)
def rho(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    return float(np.corrcoef(rank(a), rank(b))[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')
def pool(m8, f=2): return m8.reshape(8 // f, f, 8 // f, f).sum((1, 3))

EXPL_ONLY = {'missing explanation', 'unexpected or missing keys'}
def parse(x):
    """Decision 5 (2026-11-25): a response is USED if answer and regions are readable and the only problem is a
    missing explanation; any other format error excludes it. Returns (parsed dict, listed regions, usable)."""
    p = x['parsed_output'] if isinstance(x['parsed_output'], dict) else {}
    errs = set(x['format_errors'])
    ok = p.get('answer') in ('yes', 'no', 'uncertain') and isinstance(p.get('regions'), list) and errs <= EXPL_ONLY \
         and ('unexpected or missing keys' not in errs or 'missing explanation' in errs)
    regs = [r for r in (p.get('regions') or []) if isinstance(r, str) and r != 'cannot_localize'] if ok else []
    return p, regs, ok
