#!/usr/bin/env python3
"""Full occlusion run for RQ2 on all 1,393 train+val questions (design fixed 2026-11-25 after occ_check_v4).
Gray (image-mean) fill. Effect e = sign(s) * (s - s_occluded) = support for the model's own answer removed.
Per question:
  - base s, whole-image gray
  - 4x4 block map (16 blocks of 2x2 grid cells)  -> coarse occlusion map for RQ1/RQ2 rank comparisons
  - TEXT: union of Chest ImaGenome boxes of the regions the model listed (yes/uncertain with regions)
  - ATTR-matched: the k 8x8 cells with most input x gradient support for the answer, k matched to the text area
  - RAND-matched: 3 random k-cell sets (same k)
  - fixed k=8: attribution top, attribution bottom, 3 random
Resumable; aggregates only."""
import sys, json, time, hashlib, collections
import numpy as np, torch
from PIL import Image
from importlib.metadata import version
import common_full as C
name = sys.argv[1]; m = C.M(name); D, qsha = C.questions()
out = C.P('occ_full')/name; rec = out/'records'; rec.mkdir(parents=True, exist_ok=True)
cfg = dict(m.cfg, fill='image_mean_gray', block_grid=4, fixed_k=8, n_random=3, effect='sign(s)*(s-s_occ)',
           boxes='anatomy_manifest_image_bounded valid boxes', questions_sha256=qsha, torch=torch.__version__, transformers=version('transformers'))
cp = out/'protocol.json'
if cp.exists(): assert json.load(open(cp)) == cfg, 'protocol changed'
else: json.dump(cfg, open(cp, 'x'), indent=1)
an = {x['dicom_id']: x for x in json.load(open(C.paths.anatomy()))}
q2 = lambda q: json.load(open(C.P('q2_trainval')/name/'records'/(C.key(q) + '.json')))
att = lambda q: np.load(C.P('attr_full')/name/'records'/(C.key(q) + '.npz'))
blocks = [[(i, j) for i in range(2*I, 2*I+2) for j in range(2*J, 2*J+2)] for I in range(4) for J in range(4)]
cells = lambda idx: [divmod(int(v), 8) for v in idx]
todo = [q for q in D if not (rec/(C.key(q) + '.json')).exists()]; print(name, 'todo', len(todo), flush=True); t0 = time.time()
for n, q in enumerate(todo):
    img = C.image(q); W, H = img.size; a = np.array(img); mean = int(a.mean()); ys, xs = C.edges(W, H)
    x2 = q2(q); p, regs_ok, usable = C.parse(x2)
    z = att(q); s = m.score([img], q['prompt_v4'])[0][0]; sg = 1.0 if s > 0 else -1.0
    assert abs(s - float(z['s'])) < 1e-2 * max(1, abs(s)), 'score mismatch with attribution run'
    rng = np.random.default_rng(int(hashlib.sha256(('5243|occ|' + C.key(q)).encode()).hexdigest()[:12], 16))
    imgs, tags = [], []
    imgs.append(C.occlude(a, [(i, j) for i in range(8) for j in range(8)], mean, ys, xs)); tags.append('whole')
    for b in blocks: imgs.append(C.occlude(a, b, mean, ys, xs)); tags.append('block')
    order = np.argsort(-(sg * z['g8'].astype(float)).ravel(), kind='stable')
    for nm, idx in (('top8', order[:8]), ('bot8', order[-8:])): imgs.append(C.occlude(a, cells(idx), mean, ys, xs)); tags.append(nm)
    for _ in range(3): imgs.append(C.occlude(a, cells(rng.choice(64, 8, replace=False)), mean, ys, xs)); tags.append('rand8')
    regs = regs_ok
    info = dict(n_regions_listed=len(regs), n_regions_with_box=0, text_area=None, k=None)
    if regs and p.get('answer') in ('yes', 'uncertain') and usable:
        bx = {r['region']: r['box_xyxy_normalized'] for r in an[q['dicom_id']]['regions'] if r['valid']}
        mk = np.zeros((H, W), bool)
        for r in regs:
            if r in bx: x0, y0, x1, y1 = bx[r]; mk[int(y0*H):int(np.ceil(y1*H)), int(x0*W):int(np.ceil(x1*W))] = True; info['n_regions_with_box'] += 1
        if mk.any():
            fr = float(mk.mean()); k = int(min(63, max(1, round(64 * fr)))); info.update(text_area=fr, k=k)
            c = a.copy(); c[mk] = mean; imgs.append(Image.fromarray(c)); tags.append('text')
            imgs.append(C.occlude(a, cells(order[:k]), mean, ys, xs)); tags.append('attrk')
            for _ in range(3): imgs.append(C.occlude(a, cells(rng.choice(64, k, replace=False)), mean, ys, xs)); tags.append('randk')
    sc = m.score(imgs, q['prompt_v4'])[0]; e = sg * (s - sc); E = collections.defaultdict(list)
    for t, v, raw in zip(tags, e, sc): E[t].append(float(v)); E[t + '_flip'].append(bool(sg * raw < 0))
    x = dict(key=C.key(q), s=float(s), answer=p.get('answer'), format_ok=usable, block4=E['block'],
             **{t: E[t] for t in ('whole', 'top8', 'bot8', 'rand8', 'text', 'attrk', 'randk')},
             flips={t: E[t + '_flip'] for t in ('whole', 'top8', 'text', 'attrk')}, **info)
    tmp = rec/(C.key(q) + '.tmp'); json.dump(x, open(tmp, 'w')); tmp.rename(rec/(C.key(q) + '.json'))
    if n == 0: print('first', round(time.time() - t0, 1), 's', flush=True)
    if n % 100 == 99: print(n + 1, round(time.time() - t0), 's', flush=True)
R = [json.load(open(rec/(C.key(q) + '.json'))) for q in D]; md = lambda v: round(float(np.median(v)), 3) if len(v) else None
T = [r for r in R if r['text']]
S = dict(model=name, n=len(R), with_text_mask=len(T), median_effect=dict(whole=md([r['whole'][0] for r in R]),
         top8=md([r['top8'][0] for r in R]), bot8=md([r['bot8'][0] for r in R]), rand8=md([np.median(r['rand8']) for r in R]),
         text=md([r['text'][0] for r in T]), attrk=md([r['attrk'][0] for r in T]), randk=md([np.median(r['randk']) for r in T])),
         text_area_median=md([r['text_area'] for r in T]), sec_this_run=round(time.time() - t0))
json.dump(S, open(out/'summary.json', 'w'), indent=1); print('SUMMARY', json.dumps(S))
