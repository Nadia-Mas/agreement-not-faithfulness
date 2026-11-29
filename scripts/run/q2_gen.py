#!/usr/bin/env python3
"""Q2 v4 greedy generation for one split (FV_SPLIT=trainval|test), same protocol as run_q2_trainval*.py:
same prompt, prefill, decoding (B.GEN), float32, eager. Used for the test split. Resumable; aggregates only."""
import sys, json, time, collections
import torch
from importlib.metadata import version
import common_full as C
name = sys.argv[1]; m = C.M(name); D, qsha = C.questions(); B = C.B
out = C.P('q2_trainval')/name; rec = out/'records'; rec.mkdir(parents=True, exist_ok=True)
cfg = dict(m.cfg, generation=B.GEN, split=C.SPLIT, questions_sha256=qsha, torch=torch.__version__, transformers=version('transformers'))
cp = out/'protocol.json'
if cp.exists(): assert json.load(open(cp)) == cfg, 'protocol changed'
else: json.dump(cfg, open(cp, 'x'), indent=1)
fn = lambda q: rec/(C.key(q) + '.json'); todo = [q for q in D if not fn(q).exists()]; print(name, C.SPLIT, 'todo', len(todo), flush=True); t0 = time.time()
for n, q in enumerate(todo):
    b = m.inp(C.image(q), q['prompt_v4']); b = {k: v.to('cuda', dtype=m.dt if v.is_floating_point() else v.dtype) for k, v in b.items()}
    with torch.inference_mode(): g = m.model.generate(**b, **B.GEN)
    ids = g[0, b['input_ids'].shape[1]:].tolist(); txt = B.PREFIX + m.proc.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    try: p = json.loads(txt); err, fl = B.check(p, set(q['region_order']) | {'cannot_localize'})
    except json.JSONDecodeError: p = None; err = ['invalid JSON']; fl = []
    x = {k: q[k] for k in ('dicom_id', 'patient_id', 'finding', 'group', 'split', 'development_patient', 'n_labels_on_image')}
    x.update(model=name, prompt_version='v4', generated_token_ids=ids, combined_text=txt, parsed_output=p, format_errors=err, format_flags=fl,
             hit_token_limit=len(ids) >= B.GEN['max_new_tokens'])
    tmp = fn(q).with_suffix('.tmp'); json.dump(x, open(tmp, 'w')); tmp.rename(fn(q))
    if n % 50 == 49: print(n + 1, round(time.time() - t0), 's', flush=True)
c = collections.Counter()
for q in D:
    p, regs, ok = C.parse(json.load(open(fn(q)))); c['usable'] += ok
    if ok: c[('pos' if q['group'] == 'positive' else 'neg') + '_' + p['answer']] += 1
json.dump(dict(model=name, split=C.SPLIT, n=len(D), **c), open(out/'summary.json', 'w'), indent=1); print('SUMMARY', dict(c))
