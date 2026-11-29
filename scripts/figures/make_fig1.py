#!/usr/bin/env python3
"""Figure 1: overview schematic (cartoon chest; no patient data)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, FancyArrowPatch

BLUE, ORANGE, AQUA, YELLOW, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#8a8984'
BLUE_T, ORANGE_T, AQUA_T, VIOLET_T, GREY_T = '#e8f1fc', '#fdece5', '#e3f6ef', '#ecebfb', '#f3f2ef'
F = Path(__file__).resolve().parents[2]/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})
fig = plt.figure(figsize=(7.4, 3.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 45); ax.axis('off')

def card(x, y, w, h, fc, ec, title=None, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec=ec, lw=1.2))
    if title: ax.text(x + 0.8, y + h - 1.0, title, fontsize=8.2, fontweight='bold', color=tc, va='top')

def chest(cx, cy, s=1.0, heat=False, boxes=False, gray=None, rand=None):
    """Cartoon frontal chest: body outline, lungs, heart, spine."""
    ax.add_patch(FancyBboxPatch((cx - 6.2 * s, cy - 7 * s), 12.4 * s, 14 * s, boxstyle=f'round,pad=0,rounding_size={2.5 * s}', fc='#3b3a37', ec='none'))
    for dx in (-2.7, 2.7):
        ax.add_patch(Ellipse((cx + dx * s, cy + 0.3 * s), 4.6 * s, 10.5 * s, fc='#6f6d68', ec='none'))
    ax.add_patch(Ellipse((cx + 0.9 * s, cy - 2.4 * s), 4.6 * s, 4.0 * s, fc='#9a9892', ec='none'))
    ax.add_patch(Rectangle((cx - 0.45 * s, cy - 7 * s), 0.9 * s, 14 * s, fc='#8a8883', ec='none'))
    if heat:
        for (dx, dy, r, a) in ((-3.2, -3.3, 2.6, .55), (-2.4, -1.4, 1.8, .45), (2.8, 3.0, 1.4, .30), (-3.6, -4.6, 1.5, .5)):
            ax.add_patch(Ellipse((cx + dx * s, cy + dy * s), 2 * r * s, 1.7 * r * s, fc=ORANGE, alpha=a, ec='none'))
    if boxes:
        ax.add_patch(Rectangle((cx - 5.1 * s, cy - 5.7 * s), 4.6 * s, 4.6 * s, fc='none', ec=BLUE, lw=1.8))
        ax.add_patch(Rectangle((cx - 5.6 * s, cy - 6.6 * s), 2.6 * s, 2.0 * s, fc='none', ec=AQUA, lw=1.8))
    if gray is not None:
        ax.add_patch(Rectangle((cx + gray[0] * s, cy + gray[1] * s), gray[2] * s, gray[3] * s, fc='#a7a6a1', ec='none'))
    if rand is not None:
        ax.add_patch(Rectangle((cx + rand[0] * s, cy + rand[1] * s), rand[2] * s, rand[3] * s, fc='#a7a6a1', ec='none'))

def arrow(x0, y0, x1, y1, c=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, color=c, lw=1.3))

# ---- (a) input
card(0.8, 7, 17.5, 36, GREY_T, '#d3d2cc', '(a) Question')
chest(9.5, 27, s=1.0)
ax.text(9.5, 16.0, '"Is Pleural Effusion\npresent?"', ha='center', fontsize=7.8, color=INK, style='italic')
ax.text(9.5, 11.5, 'Answer + region list\nfrom 36 anatomy names', ha='center', fontsize=7, color=INK2)
arrow(18.6, 31, 22.0, 33.5); arrow(18.6, 22, 22.0, 17.5)

# ---- (b) two explanations
card(22.3, 24.5, 30, 18.5, BLUE_T, BLUE, '(b1) Text: named regions', tc=BLUE)
ax.text(23.3, 38.4, '{"answer": "yes",\n "regions": [\n  "right lower lung zone",\n  "right costophrenic angle"]}', fontsize=6.4, family='monospace', color=INK, va='top')
chest(48.3, 31.6, s=0.60, boxes=True)
ax.text(23.3, 26.0, 'names → Chest ImaGenome boxes', fontsize=6.8, color=INK2)
card(22.3, 7, 30, 15.5, ORANGE_T, ORANGE, '(b2) Visual: attribution map', tc=ORANGE)
chest(47.0, 14.0, s=0.58, heat=True)
ax.text(23.3, 18.2, r'input $\times$ gradient of', fontsize=7.2, color=INK)
ax.text(23.3, 15.3, r'$s=\log P(\mathrm{yes})-\log P(\mathrm{no})$', fontsize=7.2, color=INK)
ax.text(23.3, 11.6, '(rollout rejected:\nfails sanity checks)', fontsize=6.6, color=INK2)
ax.plot([53.0, 54.4, 54.4, 53.0], [33.5, 33.5, 15.0, 15.0], color=MUTED, lw=1.3)
for yy in (37.0, 22.7, 7.5): arrow(54.4, 24.2 if yy != 22.7 else 22.7, 56.2, yy)
ax.plot([54.4, 54.4], [24.2, 22.7], color=MUTED, lw=1.3)

# ---- (c) research questions
card(56.5, 31.5, 42.7, 11.5, AQUA_T, AQUA, 'RQ1  Do the two explanations agree?', tc='#127a55')
chest(64.0, 36.4, s=0.40, heat=True, boxes=True)
ax.text(68.5, 38.9, 'share of attribution inside the named\nregions vs. chance and vs. another\nquestion\'s map', fontsize=6.9, color=INK, va='top')
card(56.5, 16.0, 42.7, 13.5, VIOLET_T, VIOLET, 'RQ2  Is the evidence causal (occlusion)?', tc=VIOLET)
chest(62.5, 21.4, s=0.36, gray=(-5.1, -5.7, 4.6, 4.6)); ax.text(62.5, 17.0, 'named', ha='center', fontsize=6.4, color=INK2)
chest(70.0, 21.4, s=0.36, rand=(0.8, 1.5, 4.6, 4.6)); ax.text(70.0, 17.0, 'random box', ha='center', fontsize=6.4, color=INK2)
for i, (h, c) in enumerate(((5.2, BLUE), (3.0, ORANGE), (0.7, '#a3a29c'), (0.5, '#d3d2cc'))):
    ax.add_patch(Rectangle((76.0 + i * 2.4, 18.0), 1.8, h, fc=c, ec='none'))
ax.text(75.6, 24.6, 'support\nremoved', fontsize=6.2, color=INK2)
ax.text(87.6, 26.0, 'faithful = named\nregions beat all 3\nrandom boxes;\nis it higher when\nthey agree?', fontsize=6.6, color=INK, va='top')
card(56.5, 1.0, 42.7, 13.0, '#fff6e0', YELLOW, 'RQ3  Does low agreement flag wrong answers?', tc='#8a5e00')
xs = np.linspace(0, 1, 30)
ax.plot(60 + 9 * xs, 2.8 + 7 * xs, color=MUTED, lw=1, ls=(0, (3, 2)))
ax.plot(60 + 9 * xs, 2.8 + 7 * np.sqrt(xs), color=ORANGE, lw=1.8); ax.plot(60 + 9 * xs, 2.8 + 7 * xs ** 1.05, color=BLUE, lw=1.8)
ax.text(71.5, 10.3, 'AUROC of low agreement vs. low\nmodel confidence for wrong "yes"\nanswers (no labels needed)', fontsize=6.9, color=INK, va='top')
ax.text(56.5, 44.2, 'Developed on train+val; confirmed once on held-out test', fontsize=7, color=INK2)
fig.savefig(F/'fig1_overview.pdf', bbox_inches='tight'); fig.savefig(F/'fig1_overview.png', dpi=220, bbox_inches='tight')
print('ok')
