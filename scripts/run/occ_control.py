#!/usr/bin/env python3
"""Fair controls for the text-region occlusion (user 'go', 2026-11-28). For every train+val question whose
answer listed regions with boxes (same mask as occ_full.py), gray-occlude:
  rect  : 3 random solid rectangles, same area and bounding-box aspect as the text mask
  anat  : up to 3 random sets of OTHER Chest ImaGenome regions of this image, union area within
          0.75-1.33x the text area and <25% overlap with the text mask
  attrR : the solid rectangle (same area/aspect) with the highest input x gradient support for the answer
Effect e = sign(s) * (s - s_occ). Resumable; aggregates only."""
import sys, json, time, hashlib
import numpy as np, torch
from PIL import Image
from importlib.metadata import version
import common_full as C
name = sys.argv[1]; m = C.M(name); D, qsha = C.questions()
out = C.P('occ_control')/name; rec = out/'records'; rec.mkdir(parents=True, exist_ok=True)
cfg = dict(m.cfg, fill='image_mean_gray', control_resolution='1/4 for anat selection and attrR search', n_rect=3, n_anat=3, anat_area=[0.75, 1.33], anat_max_overlap=0.25,
           questions_sha256=qsha, torch=torch.__version__, transformers=version('transformers'))
cp = out/'protocol.json'
if cp.exists(): assert json.load(open(cp)) == cfg, 'protocol changed'
else: json.dump(cfg, open(cp, 'x'), indent=1)
an = {x['dicom_id']: x for x in json.load(open(C.paths.anatomy()))}
q2 = lambda q: json.load(open(C.P('q2_trainval')/name/'records'/(C.key(q) + '.json')))
def boxmask(bx, H, W):
    k = np.zeros((H, W), bool); x0, y0, x1, y1 = bx; k[int(y0*H):int(np.ceil(y1*H)), int(x0*W):int(np.ceil(x1*W))] = True; return k
def rect_dims(area, ar, H, W):
    rw = np.sqrt(area / ar); rh = area / rw
    if rw > W: rw = W; rh = area / W
    if rh > H: rh = H; rw = min(W, area / H)
    return max(1, int(round(rh))), max(1, int(round(rw)))
todo = []
for q in D:
    if (rec/(C.key(q) + '.json')).exists(): continue
    p, regs, usable = C.parse(q2(q))
    if regs and p.get('answer') in ('yes', 'uncertain') and usable: todo.append((q, regs))
print(name, 'todo', len(todo), flush=True); t0 = time.time()
for n, (q, regs) in enumerate(todo):
    img = C.image(q); W, H = img.size; a = np.array(img); mean = int(a.mean()); ys, xs = C.edges(W, H)
    bx = {r['region']: r['box_xyxy_normalized'] for r in an[q['dicom_id']]['regions'] if r['valid']}
    mk = np.zeros((H, W), bool)
    for r in regs:
        if r in bx: mk |= boxmask(bx[r], H, W)
    x = dict(key=C.key(q))
    if not mk.any():
        x['skipped'] = 'no boxes'; json.dump(x, open(rec/(C.key(q) + '.json'), 'w')); continue
    rng = np.random.default_rng(int(hashlib.sha256(('5243|ctrl|' + C.key(q)).encode()).hexdigest()[:12], 16))
    area = float(mk.sum()); yy, xx = np.where(mk); ar = (yy.max() - yy.min() + 1) / (xx.max() - xx.min() + 1)
    rh, rw = rect_dims(area, ar, H, W); imgs, tags = [], []
    def put(mask, tag): c = a.copy(); c[mask] = mean; imgs.append(Image.fromarray(c)); tags.append(tag)
    for _ in range(3):
        y0 = rng.integers(0, H - rh + 1); x0 = rng.integers(0, W - rw + 1); r_ = np.zeros((H, W), bool); r_[y0:y0+rh, x0:x0+rw] = True; put(r_, 'rect')
    F = 4; h4, w4 = -(-H // F), -(-W // F); up = lambda k4: np.repeat(np.repeat(k4, F, 0), F, 1)[:H, :W]
    def box4(b):
        k = np.zeros((h4, w4), bool); x0, y0, x1, y1 = b; k[int(y0*h4):int(np.ceil(y1*h4)), int(x0*w4):int(np.ceil(x1*w4))] = True; return k
    B4 = {r: box4(bx[r]) for r in bx}; mk4 = np.zeros((h4, w4), bool)
    for r in regs:
        if r in B4: mk4 |= B4[r]
    a4 = mk4.sum(); others = [r for r in bx if r not in regs and (B4[r] & mk4).sum() <= 0.25 * B4[r].sum()]; got = 0
    for _ in range(300):
        if got == 3 or not others: break
        u = np.zeros((h4, w4), bool)
        for r in rng.permutation(others):
            u |= B4[r]
            if u.sum() >= 0.75 * a4: break
        if 0.75 * a4 <= u.sum() <= 1.33 * a4 and (u & mk4).sum() < 0.25 * u.sum(): put(up(u), 'anat'); got += 1
    z = np.load(C.P('attr_full')/name/'records'/(C.key(q) + '.npz')); s0 = float(z['s']); sg = 1.0 if s0 > 0 else -1.0
    g = sg * z['g8'].astype(float); sup = np.zeros((h4, w4)); y4 = np.linspace(0, h4, 9).astype(int); x4 = np.linspace(0, w4, 9).astype(int)
    for i in range(8):
        for j in range(8): sup[y4[i]:y4[i+1], x4[j]:x4[j+1]] = g[i, j] / max(1, (y4[i+1]-y4[i]) * (x4[j+1]-x4[j]))
    I = np.pad(sup.cumsum(0).cumsum(1), ((1, 0), (1, 0))); rh4 = min(h4, max(1, round(rh / F))); rw4 = min(w4, max(1, round(rw / F)))
    V = I[rh4:, rw4:] - I[:-rh4, rw4:] - I[rh4:, :-rw4] + I[:-rh4, :-rw4]
    by_, bx_ = np.unravel_index(np.argmax(V), V.shape); best = (None, min(by_ * F, H - rh), min(bx_ * F, W - rw))
    r_ = np.zeros((H, W), bool); r_[best[1]:best[1]+rh, best[2]:best[2]+rw] = True; put(r_, 'attrR')
    sc, _ = m.score([img] + imgs, q['prompt_v4']); s = sc[0]
    assert abs(s - s0) < 1e-2 * max(1, abs(s)), 'score mismatch'
    e = sg * (s - sc[1:])
    for t in ('rect', 'anat', 'attrR'): x[t] = [float(v) for v, tt in zip(e, tags) if tt == t]
    x.update(s=float(s), text_area=area / (H * W), n_anat=got, attrR_overlap_text=float((r_ & mk).sum() / area))
    tmp = rec/(C.key(q) + '.tmp'); json.dump(x, open(tmp, 'w')); tmp.rename(rec/(C.key(q) + '.json'))
    if n == 0: print('first', round(time.time() - t0, 1), 's', flush=True)
    if n % 100 == 99: print(n + 1, round(time.time() - t0), 's', flush=True)
R = [json.load(open(f)) for f in sorted(rec.glob('*.json'))]; R = [r for r in R if 'rect' in r]
md = lambda v: round(float(np.median(v)), 3) if len(v) else None
S = dict(model=name, n=len(R), median=dict(rect=md([np.median(r['rect']) for r in R]), anat=md([np.median(r['anat']) for r in R if r['anat']]),
         attrR=md([r['attrR'][0] for r in R])), with_anat_control=sum(1 for r in R if r['anat']), sec_this_run=round(time.time() - t0))
json.dump(S, open(out/'summary.json', 'w'), indent=1); print('SUMMARY', json.dumps(S))
