#!/usr/bin/env python3
"""Figure 1 with a REAL test X-ray (same layout as make_fig1.py, whose cartoon chests are replaced).
TO BE RUN AND INSPECTED BY THE AUTHOR, not by the assistant: it opens a MIMIC-CXR image.

The chosen question supplies every panel: the model's real answer and named regions (b1), its real
input x gradient map (b2, RQ1), the named regions and the median-effect random box occluded (RQ2),
and the real support removed in the RQ2 bar chart. RQ1 prints this X-ray's real attribution share;
RQ3 shows the model's real ROC curves on the split (RQ3 is a statistic over questions, not one image).

  FV_SPLIT=test python make_fig1_real.py --out /path/to/private_folder            # default key = Fig. 7 row (a)
  FV_SPLIT=test python make_fig1_real.py --key <KEY> --out /path/to/private_folder
  --blank : layout check with flat grey pixels instead of the X-ray"""
import sys, json, csv, hashlib, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'afn'))
import common_full as C
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

ap = argparse.ArgumentParser()
ap.add_argument('--key', default='07515550-14af81c0-806f3f68-f59c3ffa-114de6b0__Pneumothorax')
ap.add_argument('--model', default='medgemma'); ap.add_argument('--out', required=True)
ap.add_argument('--blank', action='store_true', help='layout check: flat grey pixels instead of the X-ray')
a = ap.parse_args()

BLUE, ORANGE, AQUA, YELLOW, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#8a8984'
BLUE_T, ORANGE_T, AQUA_T, VIOLET_T, GREY_T = '#e8f1fc', '#fdece5', '#e3f6ef', '#ecebfb', '#f3f2ef'
plt.rcParams.update({'font.size': 8, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})

# ---------------------------------------------------------------- data for the chosen question
D, _ = C.questions(); Q = {C.key(q): q for q in D}
if a.key not in Q: sys.exit(f'Unknown key {a.key!r}: use a key from make_fig7_examples.py --list')
q = Q[a.key]; name = a.model
img = np.array(C.image(q).convert('L')); H, W = img.shape
if a.blank: img = np.full_like(img, 90)
an = {x['dicom_id']: x for x in json.load(open(C.paths.anatomy()))}
bx = {r['region']: r['box_xyxy_normalized'] for r in an[q['dicom_id']]['regions'] if r['valid']}
p, regs, ok = C.parse(json.load(open(C.P('q2_trainval')/name/'records'/(a.key + '.json'))))
z = np.load(C.P('attr_full')/name/'records'/(a.key + '.npz')); sg = 1.0 if float(z['s']) > 0 else -1.0
sup = np.clip(sg * z['tok'].astype(float), 0, None)
o = json.load(open(C.P('occ_full')/name/'records'/(a.key + '.json'))); c = json.load(open(C.P('occ_control')/name/'records'/(a.key + '.json')))
named = [bx[r] for r in regs if r in bx]                       # normalized xyxy boxes
mk = np.zeros((H, W), bool)
for x0, y0, x1, y1 in named: mk[int(y0 * H):int(np.ceil(y1 * H)), int(x0 * W):int(np.ceil(x1 * W))] = True

def rand_boxes(k, mk):
    """The 3 random rectangles of occ_control.py, rebuilt exactly (same seed and draws)."""
    H, W = mk.shape; area = float(mk.sum()); yy, xx = np.where(mk); ar = (yy.max() - yy.min() + 1) / (xx.max() - xx.min() + 1)
    rw = np.sqrt(area / ar); rh = area / rw
    if rw > W: rw = W; rh = area / W
    if rh > H: rh = H; rw = min(W, area / H)
    rh, rw = max(1, int(round(rh))), max(1, int(round(rw)))
    rng = np.random.default_rng(int(hashlib.sha256(('5243|ctrl|' + k).encode()).hexdigest()[:12], 16)); out = []
    for _ in range(3):
        y0 = int(rng.integers(0, H - rh + 1)); x0 = int(rng.integers(0, W - rw + 1)); out.append((x0, y0, rw, rh))
    return out
RB = rand_boxes(a.key, mk); im_ = int(np.argsort(c['rect'])[1]); rx, ry, rw_, rh_ = RB[im_]
img_named = img.copy(); img_named[mk] = int(img.mean())
img_rand = img.copy(); img_rand[ry:ry + rh_, rx:rx + rw_] = int(img.mean())
rand_norm = (rx / W, ry / H, (rx + rw_) / W, (ry + rh_) / H)
row1 = next(r for r in csv.DictReader(open(C.P('rq1')/f'{name}_rq1_rows.csv')) if r['key'] == a.key)
share, area = float(row1['share']), float(row1['area'])

def roc(score, wrong):
    """Same ROC/AUC as make_figures.py (Figure 6)."""
    thr = np.unique(score)[::-1]; P, N = wrong.sum(), (~wrong).sum()
    tpr = np.r_[0, [(wrong & (score >= t)).sum() / P for t in thr]]; fpr = np.r_[0, [((~wrong) & (score >= t)).sum() / N for t in thr]]
    allv = np.r_[score[wrong], score[~wrong]]; r = np.argsort(np.argsort(allv, kind='stable'), kind='stable').astype(float) + 1
    for v in np.unique(allv): k = allv == v; r[k] = r[k].mean()
    return fpr, tpr, float((r[:P].sum() - P * (P + 1) / 2) / (P * N))
fd = np.load(C.O/'fig_data'/f'{C.SPLIT}.npz'); yes = fd[f'{name}__yes'].astype(bool); wrong = ~fd[f'{name}__pos'].astype(bool)[yes]
roc_agree = roc(-fd[f'{name}__share'][yes], wrong); roc_conf = roc(-np.abs(fd[f'{name}__s'][yes]), wrong)
vals = [o['text'][0], c['attrR'][0], float(np.median(c['rect'])), float(np.median(c['anat'])) if c['anat'] else 0.0]

# ---------------------------------------------------------------- canvas (same as make_fig1.py)
fig = plt.figure(figsize=(7.4, 3.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 45); ax.axis('off')
UX, UY = 7.4 / 100, 3.3 / 45                                   # inches per data unit

def card(x, y, w, h, fc, ec, title=None, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec=ec, lw=1.2))
    if title: ax.text(x + 0.8, y + h - 1.0, title, fontsize=8.2, fontweight='bold', color=tc, va='top')

def xray(cx, cy, s, im=None, boxes=(), heat=False, dashed=(), rand=None):
    """Real X-ray centred at (cx, cy), 14*s units tall (the cartoon chest's height)."""
    h = 14 * s; w = h * (W / H) * UY / UX; l, b = cx - w / 2, cy - h / 2; t = b + h
    ax.imshow(img if im is None else im, cmap='gray', vmin=0, vmax=255, extent=(l, l + w, b, t), aspect='auto', zorder=2)
    if heat and sup.max() > 0:
        rgba = np.zeros(sup.shape + (4,)); rgba[..., :3] = matplotlib.colors.to_rgb(ORANGE); rgba[..., 3] = 0.85 * sup / sup.max()
        ax.imshow(rgba, extent=(l, l + w, b, t), aspect='auto', interpolation='nearest', zorder=3)
    def box(nb, **kw):
        x0, y0, x1, y1 = nb; ax.add_patch(Rectangle((l + x0 * w, t - y1 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False, zorder=4, **kw))
    for nb in boxes: box(nb, ec=BLUE, lw=1.3)
    for nb in dashed: box(nb, ec=BLUE, lw=0.9, ls='--')
    if rand is not None: box(rand, ec=VIOLET, lw=1.3)
    ax.add_patch(Rectangle((l, b), w, h, fill=False, ec='#3b3a37', lw=0.6, zorder=5))

def arrow(x0, y0, x1, y1, col=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, color=col, lw=1.3))

# ---- (a) input
card(0.8, 7, 17.5, 36, GREY_T, '#d3d2cc', '(a) Question')
xray(9.5, 27, 1.0)
ax.text(9.5, 16.0, f'"Is {q["finding"]}\npresent?"', ha='center', fontsize=7.8, color=INK, style='italic')
ax.text(9.5, 11.5, 'Answer + region list\nfrom 36 anatomy names', ha='center', fontsize=7, color=INK2)
arrow(18.6, 31, 22.0, 33.5); arrow(18.6, 22, 22.0, 17.5)

# ---- (b) two explanations
card(22.3, 24.5, 30, 18.5, BLUE_T, BLUE, '(b1) Text: named regions', tc=BLUE)
shown = regs[:3]; lines = [f'  "{r}"' for r in shown]
js = '{"answer": "' + str(p.get('answer')) + '",\n "regions": [\n' + ',\n'.join(lines) + (',\n  ...' if len(regs) > 3 else '') + ']}'
ax.text(23.3, 38.4, js, fontsize=6.0, family='monospace', color=INK, va='top')
xray(48.3, 31.6, 0.60, boxes=named)
ax.text(23.3, 26.0, 'names → Chest ImaGenome boxes', fontsize=6.8, color=INK2)
card(22.3, 7, 30, 15.5, ORANGE_T, ORANGE, '(b2) Visual: attribution map', tc=ORANGE)
xray(47.0, 14.0, 0.58, heat=True)
ax.text(23.3, 18.2, r'input $\times$ gradient of', fontsize=7.2, color=INK)
ax.text(23.3, 15.3, r'$s=\log P(\mathrm{yes})-\log P(\mathrm{no})$', fontsize=7.2, color=INK)
ax.text(23.3, 11.6, '(rollout rejected:\nfails sanity checks)', fontsize=6.6, color=INK2)
ax.plot([53.0, 54.4, 54.4, 53.0], [33.5, 33.5, 15.0, 15.0], color=MUTED, lw=1.3)
for yy in (37.0, 22.7, 7.5): arrow(54.4, 24.2 if yy != 22.7 else 22.7, 56.2, yy)
ax.plot([54.4, 54.4], [24.2, 22.7], color=MUTED, lw=1.3)

# ---- (c) research questions
card(56.5, 31.5, 42.7, 11.5, AQUA_T, AQUA, 'RQ1  Do the two explanations agree?', tc='#127a55')
xray(64.0, 36.4, 0.40, heat=True, boxes=named)
ax.text(68.5, 39.2, 'share of attribution inside the named\nregions vs. chance and vs. another\nquestion\'s map', fontsize=6.6, color=INK, va='top')
ax.text(68.5, 33.6, f'this X-ray: {100 * share:.0f}% of the attribution lies in\nnamed regions covering {100 * area:.0f}% of the image', fontsize=6.3, color='#127a55', va='center')
card(56.5, 16.0, 42.7, 13.5, VIOLET_T, VIOLET, 'RQ2  Is the evidence causal (occlusion)?', tc=VIOLET)
xray(62.5, 21.4, 0.36, im=img_named, dashed=named); ax.text(62.5, 17.0, 'named', ha='center', fontsize=6.4, color=INK2)
xray(70.0, 21.4, 0.36, im=img_rand, rand=rand_norm); ax.text(70.0, 17.0, 'random box', ha='center', fontsize=6.4, color=INK2)
top = max(max(vals), 1e-6)
for i, (v, col) in enumerate(zip(vals, (BLUE, ORANGE, '#a3a29c', '#d3d2cc'))):
    ax.add_patch(Rectangle((76.0 + i * 2.4, 18.0), 1.8, max(0.15, 5.2 * max(v, 0) / top), fc=col, ec='none'))
ax.text(75.6, 24.6, 'support\nremoved', fontsize=6.2, color=INK2)
ax.text(87.6, 26.0, 'faithful = named\nregions beat all 3\nrandom boxes;\nis it higher when\nthey agree?', fontsize=6.6, color=INK, va='top')
card(56.5, 1.0, 42.7, 13.0, '#fff6e0', YELLOW, 'RQ3  Does low agreement flag wrong answers?', tc='#8a5e00')
X0, Y0, SW, SH = 60.0, 2.6, 9.0, 8.0                          # real ROC curves of this model on this split
ax.add_patch(Rectangle((X0, Y0), SW, SH, fill=False, ec='#d3d2cc', lw=0.6))
ax.plot([X0, X0 + SW], [Y0, Y0 + SH], color=MUTED, lw=1, ls=(0, (3, 2)))
for (f, t, _), col in ((roc_agree, BLUE), (roc_conf, ORANGE)): ax.plot(X0 + SW * f, Y0 + SH * t, color=col, lw=1.6, drawstyle='steps-post')
ax.text(71.5, 10.6, 'AUROC for wrong "yes" answers (no labels\nneeded at use time), ' + {'medgemma': 'MedGemma-1.5', 'medgemma4b': 'MedGemma-1', 'qwen3vl8b': 'Qwen3-VL-8B', 'nexus': 'NEXUS'}[name] + f', {C.SPLIT}:', fontsize=6.6, color=INK, va='top')
ax.text(71.5, 6.0, f'low agreement  {roc_agree[2]:.2f}', fontsize=6.9, color=BLUE, fontweight='bold', va='top')
ax.text(71.5, 3.9, f'low confidence {roc_conf[2]:.2f}', fontsize=6.9, color=ORANGE, fontweight='bold', va='top')
ax.text(56.5, 44.2, 'Developed on train+val; confirmed once on held-out test', fontsize=7, color=INK2)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True); tag = '_layoutcheck' if a.blank else ''
fig.savefig(out/f'fig1_overview_real{tag}.pdf', bbox_inches='tight'); fig.savefig(out/f'fig1_overview_real{tag}.png', dpi=220, bbox_inches='tight')
print('written to', out, f'| RQ1 share {share:.2f} area {area:.2f} | RQ3 AUROC {roc_agree[2]:.2f} / {roc_conf[2]:.2f} | bars (named, attribution box, random median, other anatomy median):', [round(v, 2) for v in vals])
