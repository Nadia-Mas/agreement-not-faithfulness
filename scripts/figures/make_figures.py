#!/usr/bin/env python3
"""Figures 2-6 of the paper (white background, reference categorical palette, light mode).
Inputs are aggregate summaries and the per-question arrays from fig_data.py (no IDs, no images)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "afn")); import paths
O = paths.OUT
F = Path(__file__).resolve().parents[2]/'figures'; F.mkdir(exist_ok=True)
# reference palette (light), fixed order; text never wears series colour
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e0'
CTRL1, CTRL2 = '#a3a29c', '#d3d2cc'            # neutral greys for control conditions
plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'font.size': 9, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'axes.labelsize': 9, 'axes.edgecolor': MUTED,
    'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'legend.frameon': False, 'legend.fontsize': 8.5, 'lines.linewidth': 2, 'pdf.fonttype': 42})
MODELS = [('medgemma', 'MedGemma-1.5'), ('medgemma4b', 'MedGemma-1'), ('qwen3vl8b', 'Qwen3-VL-8B'), ('nexus', 'NEXUS')]
def save(fig, name):
    fig.savefig(F/f'{name}.pdf', bbox_inches='tight'); fig.savefig(F/f'{name}.png', dpi=220, bbox_inches='tight'); plt.close(fig)
D = {s: np.load(O/'fig_data'/f'{s}.npz') for s in ('trainval', 'test')}
g = lambda s, m, k: D[s][f'{m}__{k}']

# ---------------- Figure 2: attribution sanity checks (pilot, 5 models) ----------------
fig, ax = plt.subplots(figsize=(4.6, 3.6))
meth = [('rollout', 'Attention rollout', ORANGE), ('gradroll', 'Gradient-weighted rollout', AQUA), ('ixg_pos', r'Input $\times$ gradient', BLUE)]
marks = {'medgemma': 'o', 'medgemma4b': 's', 'qwen3vl8b': 'D', 'nexus': '^', 'medvlmr1': 'v'}
ax.add_patch(Rectangle((-0.2, -0.2), 0.9, 0.7, color='#eef6ff', zorder=0, lw=0))  # illustration only
seen = {}
ax.text(-0.16, 0.42, 'depends on question\nand on model weights', color=BLUE, fontsize=8, va='top')
for k, lab, col in meth:
    for m, mk in marks.items():
        f = O/'attribution_pilot'/f'{m}_summary.json'  # development sanity checks; shipped in results/development
        f = f if f.exists() else Path(__file__).resolve().parents[2]/'results/development/attribution_pilot'/f.name
        a = json.load(open(f))[k]
        xy = (a['same_img_diff_question'][1], a['randomized_weights'][1])
        if (k, xy) in seen:   # identical medians: ring the hidden earlier marker so both models stay visible at their exact values
            ax.scatter(*xy, s=150, marker=seen[(k, xy)], facecolors='none', edgecolors=col, linewidth=1.3, zorder=4)
        ax.scatter(*xy, s=48, marker=mk, color=col, edgecolor='white', linewidth=1.2, zorder=3)
        seen.setdefault((k, xy), mk)
ax.set_xlim(-0.2, 1.1); ax.set_ylim(-0.2, 1.1)
ax.set_xlabel('Map similarity when the question changes\n(rank corr., median; lower = question-specific)')
ax.set_ylabel('Map similarity after weight randomization\n(rank corr., median; lower = model-dependent)')
h1 = [Patch(color=c, label=l) for _, l, c in meth]
h2 = [Line2D([], [], marker=mk, ls='', color=INK2, label=n, markersize=6) for (m, n), mk in
      zip(MODELS + [('medvlmr1', 'MedVLM-R1')], ['o', 's', 'D', '^', 'v'])]
ax.legend(handles=h1 + h2, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8)
save(fig, 'fig2_sanity')

# ---------------- Figure 3: RQ1 share vs other-image baseline vs chance ----------------
fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.1), sharey=True)
for ax, s, title in zip(axs, ('trainval', 'test'), ('Training + validation (exploratory)', 'Test (confirmatory)')):
    x = np.arange(4); w = 0.36
    sh = [g(s, m, 'share').mean() * 100 for m, _ in MODELS]; nu = [g(s, m, 'null_share').mean() * 100 for m, _ in MODELS]
    ch = [g(s, m, 'area').mean() * 100 for m, _ in MODELS]
    ax.bar(x - w/2 - 0.01, sh, w, color=BLUE, label='Attribution inside named regions')
    ax.bar(x + w/2 + 0.01, nu, w, color=CTRL1, label="Same regions, another question's map")
    for i in range(4):
        ax.plot([i - w - 0.04, i + w + 0.04], [ch[i]] * 2, color=INK, lw=1.4, ls=(0, (3, 2)))
        ax.text(i, max(sh[i], nu[i]) + 1.2, f'+{sh[i] - nu[i]:.1f}', ha='center', fontsize=8.5, color=INK, fontweight='bold')
    ax.set_xticks(x, ['MedGemma\n1.5', 'MedGemma\n1', 'Qwen3-VL\n8B', 'NEXUS'], fontsize=7.4); ax.set_title(title, loc='left'); ax.set_ylim(0, 36)
    ax.grid(axis='x', visible=False)
axs[0].set_ylabel('Share of attribution (%)')
h = [Patch(color=BLUE, label='Attribution inside named regions'), Patch(color=CTRL1, label="Same regions, another question's map"),
     Line2D([], [], color=INK, lw=1.4, ls=(0, (3, 2)), label='Chance (area of named regions)')]
fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.13))
fig.text(0.5, 0.995, 'Numbers above bars: agreement beyond the other-question baseline (points)', ha='center', va='top', fontsize=8, color=INK2)
save(fig, 'fig3_rq1')

# ---------------- Figure 4: RQ2 support removed (test) ----------------
conds = [('e_text', 'Named regions', BLUE), ('e_attrR', 'Attribution box', ORANGE), ('e_anat', 'Other anatomy', CTRL1), ('e_rect', 'Random box', CTRL2)]
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.8))
rng = np.random.default_rng(0)
for ax, (m, n) in zip(axs, MODELS):
    data = [g('test', m, k)[~np.isnan(g('test', m, k))] for k, _, _ in conds]
    bp = ax.boxplot(data, positions=range(4), widths=0.62, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.6), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    for b, (_, _, c) in zip(bp['boxes'], conds): b.set_facecolor(c); b.set_edgecolor('white'); b.set_linewidth(1.5)
    for i, d in enumerate(data):
        lo, hi = np.percentile(d, [5, 95]); d = d[(d >= lo) & (d <= hi)]
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(d)), d, s=4, color=INK, alpha=0.18, lw=0, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_title(n, loc='left'); ax.set_xticks([]); ax.grid(axis='x', visible=False)
axs[0].set_ylabel('Support removed for own answer\n' + r'sign$(s)\,(s-s_{\mathrm{occ}})$')
fig.legend(handles=[Patch(color=c, label=l) for _, l, c in conds], loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout(w_pad=1.2); save(fig, 'fig4_rq2_occlusion')

# ---------------- Figure 5: agreement vs faithfulness ----------------
def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.6), sharey=True)
for ax, (m, n) in zip(axs, MODELS):
    cuts = np.quantile(g('trainval', m, 'share'), [.2, .4, .6, .8])
    for s, col, lab, off in (('trainval', BLUE, 'Training + validation', -0.08), ('test', ORANGE, 'Test', 0.08)):
        q = np.digitize(g(s, m, 'share'), cuts); faith = g(s, m, 'e_text') > g(s, m, 'e_rect_max')
        st = np.array([wilson(faith[q == b].sum(), (q == b).sum()) for b in range(5)]) * 100
        x = np.arange(5) + off
        ax.errorbar(x, st[:, 0], yerr=[st[:, 0] - st[:, 1], st[:, 2] - st[:, 0]], color=col, marker='o', ms=5, lw=2,
                    capsize=0, elinewidth=1.2, label=lab, mec='white', mew=1)
    ax.set_title(n, loc='left'); ax.set_xticks(range(5), ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']); ax.set_ylim(0, 100)
    ax.grid(axis='x', visible=False)
axs[0].set_ylabel('Faithful questions (%)')
fig.supxlabel('Text-attribution agreement quintile (cut-points from training + validation; Q5 = highest)', fontsize=9, color=INK2, y=0.02)
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(w_pad=1.0); save(fig, 'fig5_agreement_vs_faithfulness')

# ---------------- Figure 6: RQ3 ROC ----------------
def roc(score, wrong):
    """ROC with tied scores grouped; AUC by the average-rank (Mann-Whitney) formula used in rq23.py."""
    thr = np.unique(score)[::-1]; P, N = wrong.sum(), (~wrong).sum()
    tpr = np.r_[0, [(wrong & (score >= t)).sum() / P for t in thr]]; fpr = np.r_[0, [((~wrong) & (score >= t)).sum() / N for t in thr]]
    allv = np.r_[score[wrong], score[~wrong]]; r = np.argsort(np.argsort(allv, kind='stable'), kind='stable').astype(float) + 1
    for v in np.unique(allv): k = allv == v; r[k] = r[k].mean()
    return fpr, tpr, float((r[:P].sum() - P * (P + 1) / 2) / (P * N))
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.75), sharey=True)
for ax, (m, n) in zip(axs, MODELS):
    y = g('test', m, 'yes').astype(bool); wrong = ~g('test', m, 'pos').astype(bool)[y]; au = []
    for sc, col in ((-g('test', m, 'share')[y], BLUE), (-np.abs(g('test', m, 's'))[y], ORANGE)):
        f, t, a = roc(sc, wrong); au.append(a); ax.plot(f, t, color=col, lw=2)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (3, 2)))
    ax.set_title(n, loc='left', pad=24); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    ax.text(0, 1.02, f'AUROC {au[0]:.2f} vs {au[1]:.2f}\n{wrong.sum()} wrong "yes"', transform=ax.transAxes, fontsize=7.5, color=INK2, va='bottom')
    ax.set_xlabel('False-alarm rate')
axs[0].set_ylabel('Wrong "yes" caught')
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label='Low text-attribution agreement'), Line2D([], [], color=ORANGE, lw=2, label='Low model confidence'),
                    Line2D([], [], color=MUTED, lw=1, ls=(0, (3, 2)), label='No signal')], loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(w_pad=0.8, rect=(0, 0.08, 1, 1)); save(fig, 'fig6_rq3_roc')
print('figures written to', F)
