#!/usr/bin/env python3
"""Figure 7 (qualitative examples) -- TO BE RUN AND INSPECTED BY THE AUTHOR, not by the assistant.
It opens MIMIC-CXR images; check the PhysioNet data use agreement before putting any image in a paper.

Step 1, list candidates (prints question keys; test split, one category):
  FV_SPLIT=test python make_fig7_examples.py --list medgemma agree_faithful
  categories: agree_faithful, agree_not_faithful, disagree_faithful, disagree_not_faithful
Step 2, render chosen keys (2-4 recommended):
  FV_SPLIT=test python make_fig7_examples.py --render medgemma KEY1 KEY2 KEY3 --out /path/to/private_folder
Each row: (1) X-ray with named-region boxes, (2) input x gradient support map, (3) named regions occluded,
(4) the median-effect random same-size box occluded (violet; the other 2 random boxes dashed grey, named regions dotted blue).
The 3 random boxes are rebuilt exactly from occ_control.py's seed, so no GPU is needed; add --verify to re-score them on a GPU
and print the difference from the saved effects (should be ~0).
Output is written to --out (keep it in a private folder until you have decided to publish)."""
import sys, json, csv, argparse, hashlib, textwrap
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'afn'))
import common_full as C
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors
from PIL import Image
from matplotlib.patches import Rectangle

ap = argparse.ArgumentParser(); ap.add_argument('--list', nargs=2); ap.add_argument('--render', nargs='+'); ap.add_argument('--out', required=True); ap.add_argument('--blank', action='store_true', help='layout check: replace X-ray pixels with flat grey'); ap.add_argument('--verify', action='store_true', help='re-score the rebuilt random boxes on the GPU and compare with the saved effects')
a = ap.parse_args()
D, _ = C.questions(); Q = {C.key(q): q for q in D}
an = {x['dicom_id']: x for x in json.load(open(C.paths.anatomy()))}
def info(name, k):
    o = json.load(open(C.P('occ_full')/name/'records'/(k + '.json'))); c = json.load(open(C.P('occ_control')/name/'records'/(k + '.json')))
    return o, c
def rand_boxes(k, mk):
    """Rebuild the 3 random rectangles of occ_control.py exactly (same seed, same first 3 draws, same order as c['rect'])."""
    H, W = mk.shape; area = float(mk.sum()); yy, xx = np.where(mk); ar = (yy.max() - yy.min() + 1) / (xx.max() - xx.min() + 1)
    rw = np.sqrt(area / ar); rh = area / rw
    if rw > W: rw = W; rh = area / W
    if rh > H: rh = H; rw = min(W, area / H)
    rh, rw = max(1, int(round(rh))), max(1, int(round(rw)))
    rng = np.random.default_rng(int(hashlib.sha256(('5243|ctrl|' + k).encode()).hexdigest()[:12], 16)); out = []
    for _ in range(3):
        y0 = int(rng.integers(0, H - rh + 1)); x0 = int(rng.integers(0, W - rw + 1)); out.append((x0, y0, rw, rh))
    return out
if a.list:
    name, cat = a.list
    thr = float(np.median([float(r['share']) for r in csv.DictReader(open(C.O/'rq1'/f'{name}_rq1_rows.csv'))]))
    for r in csv.DictReader(open(C.P('rq1')/f'{name}_rq1_rows.csv')):
        o, c = info(name, r['key'])
        if not o.get('text') or 'rect' not in c: continue
        agree = float(r['share']) >= thr; faith = o['text'][0] > max(c['rect'])
        if (cat == 'agree_faithful' and agree and faith) or (cat == 'agree_not_faithful' and agree and not faith) or (cat == 'disagree_faithful' and not agree and faith) or (cat == 'disagree_not_faithful' and not agree and not faith):
            print(r['key'], r['finding'], r['group'], f"share={float(r['share']):.2f}", f"e_text={o['text'][0]:.2f}", f"e_rand_max={max(c['rect']):.2f}")
if a.render:
    name, keys = a.render[0], a.render[1:]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bad = [k for k in keys if k not in Q]
    if bad:
        sys.exit(f"Unknown key(s): {bad}. Copy the first column of a --list line (looks like '<long id>__Finding_Name').")
    fig, axs = plt.subplots(len(keys), 4, figsize=(9.4, 2.75 * len(keys)), squeeze=False); vm = C.M(name) if a.verify else None
    for row, k in zip(axs, keys):
        q = Q[k]; img = np.array(C.image(q).convert('L')); H, W = img.shape
        if a.blank: img = np.full_like(img, 90)
        p, regs, ok = C.parse(json.load(open(C.P('q2_trainval')/name/'records'/(k + '.json'))))
        bx = {r['region']: r['box_xyxy_normalized'] for r in an[q['dicom_id']]['regions'] if r['valid']}
        z = np.load(C.P('attr_full')/name/'records'/(k + '.npz')); sg = 1.0 if float(z['s']) > 0 else -1.0
        sup = np.clip(sg * z['tok'].astype(float), 0, None); o, c = info(name, k)
        mk = np.zeros((H, W), bool); rects = []
        for r in regs:
            if r in bx:
                x0, y0, x1, y1 = bx[r]; mk[int(y0 * H):int(np.ceil(y1 * H)), int(x0 * W):int(np.ceil(x1 * W))] = True
                rects.append((x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H))
        im3 = img.copy(); im3[mk] = int(img.mean())
        RB = rand_boxes(k, mk); assert len(c['rect']) == 3
        if vm is not None:
            col = C.image(q); A = np.array(col); ims = []
            for (x, y, w, h) in RB:
                cc = A.copy(); cc[y:y + h, x:x + w] = int(A.mean()); ims.append(Image.fromarray(cc))
            sc, _ = vm.score([col] + ims, q['prompt_v4']); e = sg * (sc[0] - np.asarray(sc[1:]))
            print('verify: max |rebuilt - saved| effect =', float(np.max(np.abs(e - np.asarray(c['rect'])))))
        im_ = int(np.argsort(c['rect'])[1]); x, y, w, h = RB[im_]
        im4 = img.copy(); im4[y:y + h, x:x + w] = int(img.mean())
        for ax, im in zip(row, (img, img, im3, im4)):
            ax.imshow(im, cmap='gray', vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
        for (x, y, w, h) in rects:
            row[0].add_patch(Rectangle((x, y), w, h, fill=False, ec='#2a78d6', lw=1.8))
            row[2].add_patch(Rectangle((x, y), w, h, fill=False, ec='#2a78d6', lw=1.2, ls='--'))
            row[3].add_patch(Rectangle((x, y), w, h, fill=False, ec='#2a78d6', lw=0.8, ls=':'))
        for j, (x, y, w, h) in enumerate(RB):
            row[3].add_patch(Rectangle((x, y), w, h, fill=False, ec='#6250d6' if j == im_ else '#a3a29c', lw=1.6 if j == im_ else 0.8, ls='-' if j == im_ else '--'))
        rgba = np.zeros(sup.shape + (4,)); rgba[..., :3] = matplotlib.colors.to_rgb('#eb6834')
        rgba[..., 3] = 0.85 * sup / sup.max() if sup.max() > 0 else 0
        row[1].imshow(rgba, extent=(0, W, H, 0), interpolation='nearest')
        row[0].set_title(f"{q['finding']}: \"{p.get('answer')}\"\n" + textwrap.fill('named: ' + ', '.join(regs), 40), fontsize=7.5)
        row[1].set_title('input $\\times$ gradient\n(support for the answer)', fontsize=7.5)
        row[2].set_title(f"named regions hidden\nsupport removed: {o['text'][0]:.1f}", fontsize=7.5)
        row[3].set_title(f"random same-size box hidden\nsupport removed: {c['rect'][im_]:.1f} (others: " + ', '.join(f'{c["rect"][j]:.1f}' for j in range(3) if j != im_) + ')', fontsize=7.5)
    tag = '_layoutcheck' if a.blank else ''
    fig.tight_layout(); fig.savefig(out/f'fig7_{name}{tag}.pdf'); fig.savefig(out/f'fig7_{name}{tag}.png', dpi=220)
    print('written to', out)
