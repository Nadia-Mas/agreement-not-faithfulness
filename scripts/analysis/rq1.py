#!/usr/bin/env python3
"""RQ1: do the regions a model lists (text) and its input x gradient map (visual) agree?
Train+val only. Unit: one question with answer yes/uncertain, format OK, >=1 listed region with a box.
Attribution support A = clip(sign(s) * map, 0) (evidence for the model's own answer).
Text map t = fraction of each cell covered by the union of listed-region boxes.
Metrics (8x8 primary; token resolution as sensitivity):
  share  = sum(A*t)/sum(A)      (attribution mass inside the text regions)
  area   = mean(t)              (share expected by chance)
  enrich = share/area           (1 = chance)
  hit    = top attribution cell has t >= 0.5 (pointing game)
Null: same text map against the attribution map of another question from the same model (shifted pairing),
so generic position bias (e.g. lungs/centre) is accounted for. Patient-cluster bootstrap, 2,000 reps.
Writes per-question table (restricted folder) and aggregate summary; prints aggregates only."""
import json, csv, collections
import numpy as np
import common_full as C
D, _ = C.questions(); an = {x['dicom_id']: x for x in json.load(open(C.paths.anatomy()))}
N = 256; out = C.P('rq1'); out.mkdir(exist_ok=True)
def Wm(n, g):
    a = np.zeros((g, n))
    for i in range(g):
        lo, hi = i*n/g, (i+1)*n/g
        for j in range(n): a[i, j] = max(0, min(hi, j+1) - max(lo, j))
    return a / a.sum(1, keepdims=True)
def raster(regs, bx):
    k = np.zeros((N, N), bool)
    for r in regs:
        if r in bx: x0, y0, x1, y1 = bx[r]; k[int(y0*N):int(np.ceil(y1*N)), int(x0*N):int(np.ceil(x1*N))] = True
    return k
def metrics(A, t):
    A = np.clip(A, 0, None); ar = t.mean()
    if A.sum() <= 0 or ar <= 0: return None
    sh = float((A*t).sum()/A.sum()); return dict(share=sh, area=float(ar), enrich=sh/ar, hit=float(t.ravel()[A.argmax()] >= .5))
def boot(rows, f, reps=2000, seed=5243):
    by = collections.defaultdict(list)
    for r in rows: by[r['patient']].append(r)
    P = list(by); rng = np.random.default_rng(seed); est = f(rows); bs = []
    for _ in range(reps): bs.append(f([r for p in rng.choice(P, len(P)) for r in by[p]]))
    return [round(est, 3)] + [round(float(v), 3) for v in np.nanquantile(bs, [.025, .975])]
S = {}
for name in C.MODELS4:
    rows = []
    for q in D:
        p, regs, usable = C.parse(json.load(open(C.P('q2_trainval')/name/'records'/(C.key(q) + '.json'))))
        if not (regs and p.get('answer') in ('yes', 'uncertain') and usable): continue
        bx = {r['region']: r['box_xyxy_normalized'] for r in an[q['dicom_id']]['regions'] if r['valid']}; k = raster(regs, bx)
        if not k.any(): continue
        z = np.load(C.P('attr_full')/name/'records'/(C.key(q) + '.npz')); sg = 1.0 if float(z['s']) > 0 else -1.0
        tok = sg * z['tok'].astype(float); h, w = tok.shape
        t8 = Wm(N, 8) @ k.astype(float) @ Wm(N, 8).T; tt = Wm(N, h) @ k.astype(float) @ Wm(N, w).T
        m8 = metrics(sg * z['g8'].astype(float), t8); mt = metrics(tok, tt)
        if m8 is None: continue
        rows.append(dict(key=C.key(q), patient=q['patient_id'], split=q['split'], dev=q['development_patient'], finding=q['finding'],
                         group=q['group'], answer=p['answer'], correct=(p['answer'] == 'yes') == (q['group'] == 'positive') if p['answer'] != 'uncertain' else None,
                         n_regions=len(regs), t8=t8, A8=np.clip(sg * z['g8'].astype(float), 0, None), **m8,
                         **{'tok_' + kk: v for kk, v in (mt or {}).items()}))
    n = len(rows)
    for i, r in enumerate(rows):  # null: pair text map with the attribution of the question n//2 positions away
        o = rows[(i + n//2) % n]; mn = metrics(o['A8'], r['t8']); r['null_share'] = mn['share'] if mn else np.nan; r['null_hit'] = mn['hit'] if mn else np.nan
    mean = lambda k: (lambda R: float(np.nanmean([r[k] for r in R])))
    S[name] = dict(n=n, by_group=dict(collections.Counter(r['group'] for r in rows)),
        share_mean_CI=boot(rows, mean('share')), chance_area_mean=round(mean('area')(rows), 3), null_share_mean_CI=boot(rows, mean('null_share')),
        share_minus_null_CI=boot(rows, lambda R: float(np.nanmean([r['share'] - r['null_share'] for r in R]))),
        enrich_median=round(float(np.median([r['enrich'] for r in rows])), 3), frac_enrich_gt1=round(float(np.mean([r['enrich'] > 1 for r in rows])), 3),
        hit_rate_CI=boot(rows, mean('hit')), null_hit_rate_CI=boot(rows, mean('null_hit')),
        tok_share_mean=round(float(np.nanmean([r.get('tok_share', np.nan) for r in rows])), 3), tok_area_mean=round(float(np.nanmean([r.get('tok_area', np.nan) for r in rows])), 3),
        nondev_share_minus_null=boot([r for r in rows if not r['dev']], lambda R: float(np.nanmean([r['share'] - r['null_share'] for r in R]))))
    cols = ['key', 'patient', 'split', 'dev', 'finding', 'group', 'answer', 'correct', 'n_regions', 'share', 'area', 'enrich', 'hit', 'tok_share', 'tok_area', 'tok_enrich', 'tok_hit', 'null_share', 'null_hit']
    with open(out/f'{name}_rq1_rows.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, cols, extrasaction='ignore'); wr.writeheader(); wr.writerows(rows)
json.dump(S, open(out/'rq1_summary.json', 'w'), indent=1); print(json.dumps(S, indent=1))
