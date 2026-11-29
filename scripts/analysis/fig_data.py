#!/usr/bin/env python3
"""Collect per-question numbers needed for the paper figures, for both splits, into one npz per split
(no IDs, no text, no images). Uses exactly the RQ2/RQ3 definitions of code/rq23.py.
Run with: FV_SPLIT=trainval|test python fig_data.py"""
import sys, json, csv
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'afn'))
import common_full as C
out = {}
for name in C.MODELS4:
    rows = list(csv.DictReader(open(C.P('rq1')/f'{name}_rq1_rows.csv')))
    thr = float(np.median([float(r['share']) for r in csv.DictReader(open(C.O/'rq1'/f'{name}_rq1_rows.csv'))]))
    V = {k: [] for k in ('share', 'null_share', 'area', 'pos', 's', 'e_text', 'e_rect', 'e_rect_max', 'e_anat', 'e_attrR', 'yes')}
    for r in rows:
        f1 = C.P('occ_full')/name/'records'/(r['key'] + '.json'); f2 = C.P('occ_control')/name/'records'/(r['key'] + '.json')
        if not (f1.exists() and f2.exists()): continue
        o = json.load(open(f1)); c = json.load(open(f2))
        if not o.get('text') or 'rect' not in c: continue
        V['share'].append(float(r['share'])); V['null_share'].append(float(r['null_share'])); V['area'].append(float(r['area']))
        V['pos'].append(r['group'] == 'positive'); V['yes'].append(r['answer'] == 'yes'); V['s'].append(o['s'])
        V['e_text'].append(o['text'][0]); V['e_rect'].append(float(np.median(c['rect']))); V['e_rect_max'].append(max(c['rect']))
        V['e_anat'].append(float(np.median(c['anat'])) if c['anat'] else np.nan); V['e_attrR'].append(c['attrR'][0])
    for k, v in V.items(): out[f'{name}__{k}'] = np.asarray(v, float)
    out[f'{name}__thr'] = np.float64(thr)
dst = C.O/'fig_data'; dst.mkdir(exist_ok=True)
np.savez(dst/f'{C.SPLIT}.npz', **out); print('saved', C.SPLIT, {m: int(len(out[f'{m}__share'])) for m in C.MODELS4})
