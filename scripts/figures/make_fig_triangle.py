#!/usr/bin/env python3
"""Concept figure: the explanation triangle (text, visual attribution, causal evidence). No patient data."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#8a8984'
BLUE_T, ORANGE_T, AQUA_T, GREY_T = '#e8f1fc', '#fdece5', '#e3f6ef', '#f3f2ef'
F = Path(__file__).resolve().parents[2] / 'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})

fig = plt.figure(figsize=(5.4, 3.7)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(-7, 62); ax.axis('off')

T, L, R = np.array([50, 55.5]), np.array([17, 9.5]), np.array([83, 9.5])   # vertices: causal, text, visual


def edge(p, q, c, lw=2.0, ls='-'):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=lw, ls=ls, solid_capstyle='round', zorder=1)


edge(L, R, MUTED); edge(L, T, BLUE); edge(R, T, ORANGE)


def node(xy, w, h, fill, border, title, sub):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=2.2',
                                fc=fill, ec=border, lw=1.4, zorder=3))
    ax.text(x, y + 1.9, title, ha='center', va='center', fontsize=8.6, fontweight='bold', color=INK, zorder=4)
    ax.text(x, y - 2.4, sub, ha='center', va='center', fontsize=6.9, color=INK2, zorder=4)


node(T, 34, 11, AQUA_T, AQUA, 'Causal evidence', 'what the answer depends on\n(occlusion vs. matched controls)')
node(L, 30, 11, BLUE_T, BLUE, 'Text explanation', 'regions the model names\n(36 Chest ImaGenome names)')
node(R, 30, 11, ORANGE_T, ORANGE, 'Visual explanation', r'attribution map' '\n' r'(input $\times$ gradient)')


def label(xy, rq, q, res, c, rot=0, ha='center'):
    ax.text(xy[0], xy[1], rq, ha=ha, va='center', fontsize=8.4, fontweight='bold', color=c, rotation=rot, zorder=4)
    ax.text(xy[0], xy[1] - 3.3, q, ha=ha, va='top', fontsize=7.0, color=INK, rotation=rot, zorder=4)
    ax.text(xy[0], xy[1] - 6.9, res, ha=ha, va='top', fontsize=6.6, color=INK2, style='italic', rotation=rot, zorder=4)


# RQ1 on the bottom edge (text <-> visual)
label((50, 5.6), 'RQ1', 'Do the two explanations agree?', 'above chance, but mostly small', INK)
# RQ2 on the two sides (text <-> causal, visual <-> causal)
label((14.5, 38.5), 'RQ2a', 'Are the named\nregions causal?', '', BLUE, ha='center')
ax.text(14.5, 28.4, 'yes: beat random boxes\non 67–86% of questions', ha='center', va='top', fontsize=6.6,
        color=INK2, style='italic')
label((85.5, 38.5), 'RQ2b', 'Is the attribution\nbox causal?', '', ORANGE, ha='center')
ax.text(85.5, 28.4, 'weaker: beats random\nboxes on 50–66%', ha='center', va='top', fontsize=6.6,
        color=INK2, style='italic')

# RQ3 in the middle: does low agreement (RQ1) flag wrong answers?
ax.add_patch(FancyBboxPatch((37, 21.5), 26, 11.5, boxstyle='round,pad=0,rounding_size=1.8',
                            fc=GREY_T, ec=MUTED, lw=0.9, ls=(0, (3, 2)), zorder=2))
ax.text(50, 30.3, 'RQ3', ha='center', va='center', fontsize=8.0, fontweight='bold', color=INK2, zorder=4)
ax.text(50, 25.9, 'Does low agreement\nflag wrong answers? No', ha='center', va='center', fontsize=6.7,
        color=INK, zorder=4)
ax.add_patch(FancyArrowPatch((50, 15.5), (50, 21.3), arrowstyle='-|>', mutation_scale=8, color=MUTED, lw=1.0,
                             zorder=2))

for ext in ('pdf', 'png'):
    fig.savefig(F / f'fig0_triangle.{ext}', dpi=300)
print('wrote', F / 'fig0_triangle.pdf')
