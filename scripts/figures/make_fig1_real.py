#!/usr/bin/env python3
"""Overview figure with a REAL test X-ray: input -> VLM -> text and visual explanations -> RQ1-RQ3.
TO BE RUN AND INSPECTED BY THE AUTHOR, not by the assistant: it opens a MIMIC-CXR image.

The chosen question supplies every panel: the model's real answer and named regions (b1), its real
input x gradient map (b2, RQ1), the named regions and the median-effect random box occluded (RQ2),
and the real support removed in the RQ2 bar chart. RQ1 prints this X-ray's real attribution share;
RQ3 shows the model's real ROC curves on the split (RQ3 is a statistic over questions, not one image).

  FV_SPLIT=test python make_fig1_real.py --out /path/to/private_folder            # default key = Fig. 7 row (a)
  FV_SPLIT=test python make_fig1_real.py --key <KEY> --out /path/to/private_folder
  --blank : layout check with no per-case content (grey pixels, placeholder regions, boxes, map, numbers)"""
import sys, json, csv, hashlib, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'afn'))
import common_full as C
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors
import textwrap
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
if a.blank:   # layout check: no per-case content at all (placeholder regions, boxes, map and numbers)
    regs = ['placeholder region A', 'placeholder region B']; p = {'answer': 'yes'}
    named = [(0.55, 0.35, 0.85, 0.65), (0.6, 0.65, 0.9, 0.8)]; rand_norm = (0.1, 0.2, 0.35, 0.45)
    mk = np.zeros((H, W), bool); mk[int(.35 * H):int(.65 * H), int(.55 * W):int(.85 * W)] = True
    img_named = img.copy(); img_rand = img.copy()
    yy, xx = np.mgrid[0:H, 0:W]; sup = np.exp(-(((xx / W - .7) ** 2 + (yy / H - .5) ** 2) / .01))
    share, area, vals = 0.5, 0.1, [1.0, 0.6, 0.2, 0.1]
    q = dict(q, finding='Pleural Effusion', region_order=['placeholder region name number one', 'placeholder region B', 'placeholder region C'])
    regs = ['placeholder region name number one', 'placeholder region B', 'placeholder region C', 'D']
    p = {'answer': 'yes', 'explanation': 'Placeholder explanation sentence that is about as long as a real one could be.'}

# ---------------------------------------------------------------- canvas: pipeline on top, RQs below
FW, FH = 7.2, 5.0
fig = plt.figure(figsize=(FW, FH)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100 * FH / FW); ax.axis('off')
UX = UY = FW / 100                                             # inches per data unit (square units)

def card(x, y, w, h, fc, ec, title=None, tc=INK, fs=7.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.4', fc=fc, ec=ec, lw=1.1))
    if title: ax.text(x + 1.0, y + h - 1.1, title, fontsize=fs, fontweight='bold', color=tc, va='top')

def xray(cx, cy, hh, im=None, boxes=(), heat=False, dashed=(), rand=None):
    """Real X-ray centred at (cx, cy), hh data units tall."""
    h = hh; w = h * (W / H); l, b = cx - w / 2, cy - h / 2; t = b + h
    ax.imshow(img if im is None else im, cmap='gray', vmin=0, vmax=255, extent=(l, l + w, b, t), aspect='auto', zorder=2)
    if heat and sup.max() > 0:
        rgba = np.zeros(sup.shape + (4,)); rgba[..., :3] = matplotlib.colors.to_rgb(ORANGE); rgba[..., 3] = 0.85 * sup / sup.max()
        ax.imshow(rgba, extent=(l, l + w, b, t), aspect='auto', interpolation='nearest', zorder=3)
    def box(nb, **kw):
        x0, y0, x1, y1 = nb; ax.add_patch(Rectangle((l + x0 * w, t - y1 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False, zorder=4, **kw))
    for nb in boxes: box(nb, ec=BLUE, lw=1.1)
    for nb in dashed: box(nb, ec=BLUE, lw=0.8, ls='--')
    if rand is not None: box(rand, ec=VIOLET, lw=1.1)
    ax.add_patch(Rectangle((l, b), w, h, fill=False, ec='#3b3a37', lw=0.5, zorder=5))
    return l, l + w

def arrow(x0, y0, x1, y1, col=MUTED, lw=1.2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, color=col, lw=lw, zorder=6))

def clip(t, n): return t if len(t) <= n else t[:n - 1] + '…'
MONO = dict(family='monospace', color=INK, va='top')
TOP = 100 * FH / FW - 1.0                                       # top edge of the cards (≈68.4)

# ---- (a) input: image + the exact prompt (v4)
card(0.6, 36.0, 33.4, TOP - 36.0, GREY_T, '#c9c8c2', '(a) Input: image + prompt')
xray(7.6, 57.4, 12.4)
ax.text(15.2, 62.6, '\n'.join(textwrap.wrap(f'Is {q["finding"]} present in this chest X-ray?', 22)), fontsize=7.0,
        color=INK, style='italic', fontweight='bold', va='top')
ax.text(15.2, 53.2, 'one question per\n(image, finding)', fontsize=6.0, color=INK2, va='top')
ro = q['region_order']
prompt = ('Return one JSON object with keys:\n'
          '"answer": "yes", "no" or "uncertain";\n'
          '"regions": a list of region names;\n'
          '"explanation": one short sentence.\n'
          'Select each listed region where you see\n'
          'evidence; use only the names below.\n'
          'Available regions:\n' + '\n'.join('- ' + clip(r, 34) for r in ro[:2]) + '\n- … (36 Chest ImaGenome names)\n'
          '- cannot_localize\n'
          'prefill: {"answer": "')
ax.add_patch(FancyBboxPatch((1.6, 36.9), 31.4, 12.7, boxstyle='round,pad=0,rounding_size=0.8', fc='white', ec='#d3d2cc', lw=0.6))
ax.text(2.3, 49.0, prompt, fontsize=4.55, linespacing=1.12, **MONO)
arrow(34.2, 52.0, 36.4, 52.0)

# ---- (b) the VLM under test
card(36.6, 36.0, 11.4, TOP - 36.0, '#f7f7f5', '#3b3a37', '(b) VLM')
for i, (mname, size) in enumerate((('MedGemma-1.5', '4B'), ('MedGemma-1', '4B'), ('Qwen3-VL', '8B'), ('NEXUS', '7B'))):
    yc = 60.4 - i * 5.6
    ax.add_patch(FancyBboxPatch((37.4, yc - 2.3), 9.8, 4.6, boxstyle='round,pad=0,rounding_size=0.8', fc='white', ec='#bdbcb6', lw=0.6))
    ax.text(42.3, yc + 0.8, mname, ha='center', va='center', fontsize=5.9, color=INK, fontweight='bold')
    ax.text(42.3, yc - 1.3, size, ha='center', va='center', fontsize=5.5, color=INK2)
ax.text(42.3, 38.2, 'greedy, float32', ha='center', va='center', fontsize=5.4, color=INK2)
arrow(48.2, 58.0, 50.4, 58.0); arrow(48.2, 43.0, 50.4, 43.0)

# ---- (c1) text explanation -> image space
c1y = 52.6
card(50.6, c1y, 48.8, TOP - c1y, BLUE_T, BLUE, '(c1) Text: answer + named regions', tc=BLUE)
shown = regs[:3]
js = ('{"answer": "' + str(p.get('answer')) + '",\n "regions": [' + ',\n             '.join(f'"{clip(r, 26)}"' for r in shown)
      + (', …' if len(regs) > 3 else '') + '],\n "explanation":\n  "' + '\n   '.join(textwrap.wrap(clip(str(p.get('explanation', '')), 76), 38)) + '"}')
ax.text(51.6, TOP - 4.0, js, fontsize=4.7, linespacing=1.12, **MONO)
arrow(79.6, 59.8, 83.2, 59.8, col=BLUE)
ax.text(81.4, 61.0, 'Chest\nImaGenome', ha='center', va='bottom', fontsize=4.8, color=BLUE)
l1, r1 = xray(90.2, 60.6, 10.2, boxes=named)
ax.text(90.2, 53.3, 'names → boxes (image space)', ha='center', va='bottom', fontsize=4.9, color=INK2)

# ---- (c2) visual explanation from the same model
card(50.6, 36.0, 48.8, 15.2, ORANGE_T, ORANGE, '(c2) Visual: attribution map', tc=ORANGE)
ax.text(51.6, 46.0, r'input $\times$ gradient of the same answer score', fontsize=6.3, color=INK, va='top')
ax.text(51.6, 42.4, r'$s=\log P(\mathrm{yes})-\log P(\mathrm{no})$', fontsize=6.3, color=INK, va='top')
ax.text(51.6, 38.9, 'attention rollout rejected: fails sanity checks', fontsize=5.4, color=INK2, va='top')
xray(90.2, 42.2, 10.2, heat=True)

# ---- connector: both explanations feed the three questions
ax.plot([17.0, 83.5], [33.4, 33.4], color=MUTED, lw=1.1)
ax.plot([75.0, 75.0], [36.0, 33.4], color=MUTED, lw=1.1)
for xc in (17.0, 50.0, 83.5): arrow(xc, 33.4, xc, 31.6)
ax.text(1.0, 34.75, 'Developed on train+val; confirmed once on held-out test', fontsize=5.2, color=INK2, va='center')

# ---- (d) research questions
RH = 30.6; RW = 32.2
card(0.6, 0.6, RW, RH, AQUA_T, AQUA, 'RQ1  Do the two explanations agree?', tc='#127a55', fs=7.2)
xray(8.6, 17.0, 17.0, heat=True, boxes=named)
ax.text(16.8, 26.0, 'share of attribution\ninside the named\nregions, vs. chance\nand vs. another\nquestion\'s map', fontsize=5.9, color=INK, va='top')
ax.text(1.6, 5.6, f'this X-ray: {100 * share:.0f}% of the attribution lies in\nnamed regions covering {100 * area:.0f}% of the image', fontsize=5.6, color='#127a55', va='center')

X2 = 0.6 + RW + 1.1
card(X2, 0.6, RW, RH, VIOLET_T, VIOLET, 'RQ2  Is the evidence causal?', tc=VIOLET, fs=7.2)
ax.text(X2 + 1.0, 26.6, 'occlude regions, measure support removed', fontsize=5.6, color=INK2, va='top')
xray(X2 + 5.8, 15.6, 11.0, im=img_named, dashed=named); ax.text(X2 + 5.8, 8.4, 'named\nhidden', ha='center', va='top', fontsize=5.4, color=INK2)
xray(X2 + 15.6, 15.6, 11.0, im=img_rand, rand=rand_norm); ax.text(X2 + 15.6, 8.4, 'random box\nhidden', ha='center', va='top', fontsize=5.4, color=INK2)
top = max(max(vals), 1e-6)
for i, (v, col, lab) in enumerate(zip(vals, (BLUE, ORANGE, '#a3a29c', '#d3d2cc'), ('named', 'attr.', 'rand.', 'anat.'))):
    ax.add_patch(Rectangle((X2 + 22.4 + i * 2.5, 10.2), 1.9, max(0.2, 11.0 * max(v, 0) / top), fc=col, ec='none'))
    ax.text(X2 + 23.35 + i * 2.5, 9.6, lab, rotation=90, ha='center', va='top', fontsize=4.4, color=INK2)
ax.text(X2 + 1.0, 3.6, 'faithful = named regions beat all 3 random boxes', fontsize=5.5, color=INK, va='center')

X3 = X2 + RW + 1.1
card(X3, 0.6, RW, RH, '#fff6e0', YELLOW, 'RQ3  Does low agreement flag errors?', tc='#8a5e00', fs=7.2)
X0, Y0, SW, SH = X3 + 1.8, 7.0, 14.0, 17.0                      # real ROC curves of this model on this split
ax.add_patch(Rectangle((X0, Y0), SW, SH, fill=False, ec='#d3d2cc', lw=0.6))
ax.plot([X0, X0 + SW], [Y0, Y0 + SH], color=MUTED, lw=0.9, ls=(0, (3, 2)))
for (f, t, _), col in ((roc_agree, BLUE), (roc_conf, ORANGE)): ax.plot(X0 + SW * f, Y0 + SH * t, color=col, lw=1.4, drawstyle='steps-post')
ax.text(X0 + SW / 2, 5.6, 'false-positive rate', ha='center', va='top', fontsize=4.8, color=INK2)
mlabel = {'medgemma': 'MedGemma-1.5', 'medgemma4b': 'MedGemma-1', 'qwen3vl8b': 'Qwen3-VL-8B', 'nexus': 'NEXUS'}[name]
ax.text(X3 + 17.4, 25.6, f'AUROC for wrong\n"yes" answers,\n{mlabel}, {C.SPLIT}:', fontsize=5.9, color=INK, va='top')
ax.text(X3 + 17.4, 15.4, f'low agreement\n{roc_agree[2]:.2f}', fontsize=6.3, color=BLUE, fontweight='bold', va='top')
ax.text(X3 + 17.4, 9.6, f'low confidence\n{roc_conf[2]:.2f}', fontsize=6.3, color=ORANGE, fontweight='bold', va='top')
ax.text(X3 + 1.0, 3.0, 'no labels needed at use time', fontsize=5.4, color=INK2, va='center')

out = Path(a.out); out.mkdir(parents=True, exist_ok=True); tag = '_layoutcheck' if a.blank else ''
fig.savefig(out/f'fig1_overview_real{tag}.pdf', bbox_inches='tight', pad_inches=0.02); fig.savefig(out/f'fig1_overview_real{tag}.png', dpi=220, bbox_inches='tight', pad_inches=0.02)
print('written to', out) if a.blank else print('written to', out, f'| RQ1 share {share:.2f} area {area:.2f} | RQ3 AUROC {roc_agree[2]:.2f} / {roc_conf[2]:.2f} | bars (named, attribution box, random median, other anatomy median):', [round(v, 2) for v in vals])
