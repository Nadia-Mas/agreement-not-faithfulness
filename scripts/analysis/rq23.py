#!/usr/bin/env python3
"""RQ2 and RQ3 on train+val (exploratory; test split untouched). Aggregates only.
Inputs: rq1/<model>_rq1_rows.csv (agreement), occ_full and occ_control records (effects).
Effect e = support removed for the model's own answer = sign(s) * (s - s_occluded).
RQ2
  a) Text regions vs controls: e_text vs random solid rectangles (same area/aspect, median of 3) and
     vs other anatomy (median of <=3). Paired mean difference and win rate, patient-cluster bootstrap.
  b) Attribution vs controls: best-attribution solid rectangle vs random rectangles.
  c) Agreement vs faithfulness: 'faithful' = e_text > all 3 random rectangles. Compare P(faithful) for
     high vs low agreement (split at the model's median share), and Spearman(share, e_text - e_rect).
     'Agree but not faithful' rate = high-agreement questions that are not faithful.
RQ3
  Among usable yes answers with listed regions: wrong = report-negative. AUROC (wrong vs correct) of
  low agreement (-share), of -e_text (low causal effect), and of low confidence (-|s|) as baseline;
  plus agreement within confidence halves."""
import json, csv, collections
import numpy as np
import common_full as C
B = 2000
def boot(rows, f, seed=5243):
    by = collections.defaultdict(list)
    for r in rows: by[r['patient']].append(r)
    P = list(by); rng = np.random.default_rng(seed); est = f(rows); bs = [f([r for p in rng.choice(P, len(P)) for r in by[p]]) for _ in range(B)]
    return [round(float(est), 3)] + [round(float(v), 3) for v in np.nanquantile(bs, [.025, .975])]
def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0: return np.nan
    allv = np.concatenate([pos, neg]); r = np.argsort(np.argsort(allv, kind='stable'), kind='stable').astype(float) + 1
    for v in np.unique(allv):  # average ranks for ties
        m = allv == v; r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else np.nan
S = {}; C.P('rq23').mkdir(exist_ok=True)
for name in C.MODELS4:
    rows = list(csv.DictReader(open(C.P('rq1')/f'{name}_rq1_rows.csv')))
    R = []
    for r in rows:
        f1 = C.P('occ_full')/name/'records'/(r['key'] + '.json'); f2 = C.P('occ_control')/name/'records'/(r['key'] + '.json')
        if not (f1.exists() and f2.exists()): continue
        o = json.load(open(f1)); c = json.load(open(f2))
        if not o.get('text') or 'rect' not in c: continue
        R.append(dict(patient=r['patient'], dev=r['dev'] == 'True', group=r['group'], answer=r['answer'], share=float(r['share']),
                      null_share=float(r['null_share']), s=o['s'], e_text=o['text'][0], e_rect=float(np.median(c['rect'])), e_rect_max=max(c['rect']),
                      e_anat=float(np.median(c['anat'])) if c['anat'] else np.nan, e_attrR=c['attrR'][0], e_attrk=o['attrk'][0], e_randk=float(np.median(o['randk']))))
    if not R: continue
    med = float(np.median([float(r['share']) for r in csv.DictReader(open(C.O/'rq1'/f'{name}_rq1_rows.csv'))]))  # train+val median, also used for test (TEST_PROTOCOL)
    for r in R: r['faithful'] = r['e_text'] > r['e_rect_max']; r['agree'] = r['share'] >= med
    mean = lambda k: (lambda X: float(np.nanmean([x[k] for x in X])))
    diff = lambda a, b: (lambda X: float(np.nanmean([x[a] - x[b] for x in X])))
    win = lambda a, b: (lambda X: float(np.nanmean([x[a] > x[b] for x in X if not np.isnan(x[b])])))
    pf = lambda flag: (lambda X: float(np.mean([x['faithful'] for x in X if x['agree'] == flag])) if any(x['agree'] == flag for x in X) else np.nan)
    A = dict(n=len(R), agreement_threshold_trainval_median=round(med, 4),
        median_effect=dict(text=round(float(np.median([r['e_text'] for r in R])), 3), rect=round(float(np.median([r['e_rect'] for r in R])), 3),
                           anat=round(float(np.nanmedian([r['e_anat'] for r in R])), 3), attr_rect=round(float(np.median([r['e_attrR'] for r in R])), 3)),
        text_minus_rect=boot(R, diff('e_text', 'e_rect')), text_beats_rect=boot(R, win('e_text', 'e_rect')),
        text_minus_anat=boot(R, diff('e_text', 'e_anat')), text_beats_anat=boot(R, win('e_text', 'e_anat')),
        attrR_minus_rect=boot(R, diff('e_attrR', 'e_rect')), attrR_beats_rect=boot(R, win('e_attrR', 'e_rect')),
        text_minus_attrR=boot(R, diff('e_text', 'e_attrR')),
        faithful_rate=boot(R, mean('faithful')), faithful_if_agree=boot(R, pf(True)), faithful_if_disagree=boot(R, pf(False)),
        agree_minus_disagree=boot(R, lambda X: pf(True)(X) - pf(False)(X)),
        agree_but_not_faithful=boot(R, lambda X: float(np.mean([not x['faithful'] for x in X if x['agree']]))),
        spearman_share_vs_text_gain=boot(R, lambda X: spearman([x['share'] for x in X], [x['e_text'] - x['e_rect'] for x in X])),
        nondev_text_minus_rect=boot([r for r in R if not r['dev']], diff('e_text', 'e_rect')))
    Y = [r for r in R if r['answer'] == 'yes']; nw = sum(r['group'] != 'positive' for r in Y)
    au = lambda key, sign: (lambda X: auroc([sign * x[key] for x in X if x['group'] != 'positive'], [sign * x[key] for x in X if x['group'] == 'positive']))
    for r in Y: r['abs_s'] = abs(r['s'])
    cm = np.median([r['abs_s'] for r in Y])
    A['rq3'] = dict(n_yes=len(Y), n_wrong=nw,
        auroc_low_agreement=boot(Y, au('share', -1)), auroc_low_text_effect=boot(Y, au('e_text', -1)), auroc_low_confidence=boot(Y, au('abs_s', -1)),
        auroc_low_agreement_low_conf_half=boot([y for y in Y if y['abs_s'] < cm], au('share', -1)),
        auroc_low_agreement_high_conf_half=boot([y for y in Y if y['abs_s'] >= cm], au('share', -1)),
        wrong_in_half=[sum(y['group'] != 'positive' for y in Y if y['abs_s'] < cm), sum(y['group'] != 'positive' for y in Y if y['abs_s'] >= cm)])
    S[name] = A
json.dump(S, open(C.P('rq23')/'summary.json', 'w'), indent=1); print(json.dumps(S, indent=1))
