#!/usr/bin/env python3
"""Larger-area occlusion check on the same 10 development cases as the pilots (user 'go', 2026-11-25).
Question: is the near-zero input x gradient vs 8x8-occlusion agreement caused by cells too small to matter?
(a) block occlusion 4x4 (2x2 cells, gray and blur) and 2x2 quadrants vs attribution pooled to the same blocks;
(b) deletion: occlude the k cells with most attribution support for the predicted answer vs bottom-k and
    5 random k-sets (k=4,8,16), with the 8x8-occlusion top-k as a reference. Aggregates only."""
import sys, json, time, collections
import numpy as np
from PIL import ImageFilter
import common_full as C
name = sys.argv[1]; m = C.M(name)
recs = json.load(open(C.O/'dev60_v4.json')); by = collections.defaultdict(list)
for r in recs: by[r['group']].append(r)
sel = by['ms_cxr_annotated'][:5] + by['report_negative_control'][:5]
att = np.load(C.O/f'attribution_pilot/{name}_maps.npz'); occ8 = np.load(C.O/f'occlusion_pilot/{name}_maps.npz')
blocks = lambda f: [[(i, j) for i in range(I*f, I*f+f) for j in range(J*f, J*f+f)] for I in range(8//f) for J in range(8//f)]
K = (4, 8, 16); rng = np.random.default_rng(5243); res = []; t0 = time.time(); keep = {}
for n, r in enumerate(sel):
    img = C.image(r); W, H = img.size; a = np.array(img); mean = int(a.mean()); ys, xs = C.edges(W, H)
    bl = np.array(img.resize((W//8, H//8)).filter(ImageFilter.GaussianBlur(12)).resize((W, H)))
    s = m.score([img], r['prompt_v4'])[0][0]; sg = 1.0 if s > 0 else -1.0
    ixg = att[f'ixg_{n}'].astype(float); D8 = occ8[f'mean_{n}'].astype(float)
    x = dict(group=r['group'], yes=bool(s > 0))
    for lab, f, fill in (('b4_gray', 2, mean), ('b4_blur', 2, bl), ('q2_gray', 4, mean)):
        sc = m.score([C.occlude(a, cl, fill, ys, xs) for cl in blocks(f)], r['prompt_v4'])[0]
        D = (s - sc).reshape(8//f, 8//f); keep[f'{lab}_{n}'] = D.astype('f4')
        x[lab] = dict(rho_ixg=C.rho(C.pool(ixg, f), D), rho_occ8_sum=C.rho(C.pool(D8, f), D),
                      maxabs=float(np.abs(D).max()), flip=bool(((s - D > 0) != (s > 0)).any()))
    sup = sg * ixg; order = np.argsort(-sup.ravel(), kind='stable'); oo = np.argsort(-(sg * D8).ravel(), kind='stable')
    cell = lambda idx: [divmod(int(v), 8) for v in idx]
    for k in K:
        sets = [cell(order[:k]), cell(order[-k:]), cell(oo[:k])] + [cell(rng.choice(64, k, replace=False)) for _ in range(5)]
        sc = m.score([C.occlude(a, cl, mean, ys, xs) for cl in sets], r['prompt_v4'])[0]; e = sg * (s - sc)
        x[f'del{k}'] = dict(top=float(e[0]), bottom=float(e[1]), occ_top=float(e[2]), rand=float(np.median(e[3:])),
                            top_gt_all_rand=bool(e[0] > e[3:].max()), flip_top=bool((sg * sc[0]) < 0))
    res.append(x)
    if n == 0: print(name, 'first case s:', round(time.time() - t0, 1), flush=True)
np.savez_compressed(C.O/f'occlusion_check/{name}_maps.npz', **keep)
q = lambda v: [round(float(z), 3) for z in np.nanquantile(v, [0, .5, 1])]
null = {lab: q([C.rho(C.pool(att[f'ixg_{i}'].astype(float), f), keep[f'{lab}_{j}']) for i in range(10) for j in range(10) if i != j])
        for lab, f in (('b4_gray', 2), ('b4_blur', 2), ('q2_gray', 4))}
A = dict(model=name, n=len(res), yes=sum(x['yes'] for x in res), sec_per_case=round((time.time() - t0) / len(res), 1))
for lab in ('b4_gray', 'b4_blur', 'q2_gray'):
    A[lab] = dict(rho_ixg_min_med_max=q([x[lab]['rho_ixg'] for x in res]), rho_ixg_OTHER_case=null[lab],
                  rho_vs_sum_of_8x8=q([x[lab]['rho_occ8_sum'] for x in res]), maxabs=q([x[lab]['maxabs'] for x in res]),
                  cases_with_flip=sum(x[lab]['flip'] for x in res))
for k in K:
    d = [x[f'del{k}'] for x in res]
    A[f'deletion_k{k}'] = {c: q([v[c] for v in d]) for c in ('top', 'bottom', 'rand', 'occ_top')}
    A[f'deletion_k{k}'].update(top_beats_all_5_random=sum(v['top_gt_all_rand'] for v in d), top_flips_answer=sum(v['flip_top'] for v in d))
json.dump(A, open(C.O/f'occlusion_check/{name}_summary.json', 'w'), indent=1); print(json.dumps(A))
