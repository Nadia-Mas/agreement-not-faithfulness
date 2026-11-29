#!/usr/bin/env python3
"""Input x gradient (approved 2026-11-25) for all 1,393 train+val questions. Target s = logP(yes)-logP(no)
at the answer position. Map = sum over hidden dims of embedding x gradient at the image tokens entering the
language model (+ deepstack embeds for Qwen3-VL), kept SIGNED at token resolution and area-resampled to 8x8.
Positive part / sign-by-answer are applied at analysis time. Resumable; aggregates only."""
import sys, json, time, collections
import numpy as np, torch
from importlib.metadata import version
import common_full as C
name = sys.argv[1]; m = C.M(name); D, qsha = C.questions()
out = C.P('attr_full')/name; rec = out/'records'; rec.mkdir(parents=True, exist_ok=True)
cfg = dict(m.cfg, method='input_x_gradient_signed', target='logP(yes)-logP(no)', grid=8, questions_sha256=qsha,
           torch=torch.__version__, transformers=version('transformers'))
cp = out/'protocol.json'
if cp.exists(): assert json.load(open(cp)) == cfg, 'protocol changed'
else: json.dump(cfg, open(cp, 'x'), indent=1)
lm = m.model.model.language_model; cap = {}
def hook(mod, a, k):
    e = k['inputs_embeds'].detach().requires_grad_(True); cap['e'] = e; k['inputs_embeds'] = e
    ds = k.get('deepstack_visual_embeds'); cap['d'] = []
    if ds is not None: cap['d'] = [x.detach().requires_grad_(True) for x in ds]; k['deepstack_visual_embeds'] = cap['d']
    return a, k
lm.register_forward_pre_hook(hook, with_kwargs=True)
def Wm(n):
    a = np.zeros((8, n))
    for i in range(8):
        lo, hi = i*n/8, (i+1)*n/8
        for j in range(n): a[i, j] = max(0, min(hi, j+1) - max(lo, j))
    return a / a.sum(1, keepdims=True)
def ixg(img, prompt):
    b = m.inp(img, prompt); b = {k: v.to('cuda', dtype=m.dt if v.is_floating_point() else v.dtype) for k, v in b.items()}
    pos = (b['input_ids'][0] == m.itok).nonzero()[:, 0]; n = len(pos)
    if 'image_grid_thw' in b: _, h, w = b['image_grid_thw'][0].tolist(); h //= 2; w //= 2
    else: h = w = int(round(n ** .5))
    assert h*w == n, (h, w, n)
    with torch.enable_grad():
        lg = m.model(**b, use_cache=False).logits[0, -1].float(); lp = lg.log_softmax(-1); s = lp[m.yes] - lp[m.no]
        g = torch.autograd.grad(s, [cap['e']] + cap['d'])
    v = (cap['e'].detach().float()[0, pos] * g[0].float()[0, pos]).sum(-1)
    for dv, dg in zip(cap['d'], g[1:]): v = v + (dv.detach().float() * dg.float()).sum(-1)
    t = v.double().cpu().numpy().reshape(h, w); g8 = Wm(h) @ t @ Wm(w).T
    assert np.isfinite(t).all()
    return t, g8, float(s), int(lg.argmax())
q2 = lambda q: json.load(open(C.P('q2_trainval')/name/'records'/(C.key(q) + '.json')))
todo = [q for q in D if not (rec/(C.key(q) + '.npz')).exists()]; print(name, 'todo', len(todo), flush=True); t0 = time.time(); rep = []
for n, q in enumerate(todo):
    img = C.image(q); t, g8, s, top = ixg(img, q['prompt_v4'])
    if n % 100 == 0: t2, *_ = ixg(img, q['prompt_v4']); rep.append(float(np.abs(t - t2).max() / (np.abs(t).max() + 1e-12)))
    tmp = rec/(C.key(q) + '.tmp.npz')
    np.savez_compressed(tmp, tok=t.astype('f4'), g8=g8.astype('f4'), s=np.float64(s), argmax=np.int64(top)); tmp.rename(rec/(C.key(q) + '.npz'))
    if n % 200 == 199: print(n + 1, round(time.time() - t0), 's', flush=True)
match = agree = nA = 0; edge = []; tok = collections.Counter()
for q in D:
    z = np.load(rec/(C.key(q) + '.npz')); x = q2(q); match += int(z['argmax']) == x['generated_token_ids'][0]
    p = x['parsed_output'] if isinstance(x['parsed_output'], dict) else {}; a = p.get('answer')
    if a in ('yes', 'no'): nA += 1; agree += (float(z['s']) > 0) == (a == 'yes')
    g = np.abs(z['g8']); edge.append((g.sum() - g[1:7, 1:7].sum()) / g.sum()); tok[str(z['tok'].shape)] += 1
S = dict(model=name, n=len(D), argmax_equals_q2_first_token=match, sign_agrees_with_q2_yes_no=f'{agree}/{nA}',
         repeat_max_rel_diff=max(rep) if rep else None, edge_share_abs_median_uniform_0p44=round(float(np.median(edge)), 3),
         token_grids=dict(tok.most_common(5)), sec_this_run=round(time.time() - t0), peak_gpu_gb=round(torch.cuda.max_memory_allocated()/1e9, 1))
json.dump(S, open(out/'summary.json', 'w'), indent=1); print('SUMMARY', json.dumps(S))
