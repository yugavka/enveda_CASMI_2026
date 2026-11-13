"""Insert the top-5 reranker into a submission notebook, before its class-3 cell.

The LightGBM model is exported to compact arrays (split feature, threshold, children, missing handling, leaf values)
and evaluated with plain numpy in the kernel, so the cell stays small (the kernel source must stay under ~1 MB) and
needs no LightGBM. The cell re-orders the top K of submission.csv as it stands before class-3 (the list rerank5/train.py
was trained on with --final submission_before_class3.csv) and leaves the rest of each list alone.

Usage: python rerank5/embed.py NOTEBOOK METADATA MODEL.txt OUTDIR SLUG --margin 0.5 [--drop pre3,e004,e006,ref] [--k 5]
"""
import argparse
import base64
import json
import re
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).parent


def export(model_path):
    b = lgb.Booster(model_file=str(model_path))
    d = b.dump_model()
    trees = []
    for t in d['tree_info']:
        nodes, leaves = [], []

        def walk(n):
            if 'leaf_value' in n:
                leaves.append(round(n['leaf_value'], 6))
                return -len(leaves)          # leaf j encoded as -(j+1)
            i = len(nodes)
            nodes.append(None)
            left, right = walk(n['left_child']), walk(n['right_child'])
            mt = {'None': 0, 'Zero': 1, 'NaN': 2}[n['missing_type']]
            nodes[i] = [n['split_feature'], float('%.9g' % n['threshold']), left, right, mt, int(n['default_left'])]
            return i

        walk(t['tree_structure'])
        trees.append([nodes, leaves])
    return dict(features=d['feature_names'], trees=trees), b


PREDICT = '''
def _rr5_predict(M, X):
    out = np.zeros(len(X))
    for nodes, leaves in M['trees']:
        for r in range(len(X)):
            i = 0
            if not nodes:
                out[r] += leaves[0]; continue
            while i >= 0:
                f, thr, le, ri, mt, dl = nodes[i]
                v = X[r, f]
                if np.isnan(v) and mt != 2:
                    v = 0.0
                if (mt == 2 and np.isnan(v)) or (mt == 1 and v == 0.0):
                    i = le if dl else ri
                else:
                    i = le if v <= thr else ri
            out[r] += leaves[-i - 1]
    return out
'''


def check(M, booster, model_path):
    """The numpy predictor must reproduce LightGBM on random rows (with missing values)."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 5, (400, len(M['features'])))
    X[rng.random(X.shape) < 0.1] = np.nan
    ns = {'np': np}
    exec(PREDICT, ns)
    diff = np.abs(ns['_rr5_predict'](M, X) - booster.predict(X)).max()
    assert diff < 1e-4, diff
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook'); ap.add_argument('metadata'); ap.add_argument('model'); ap.add_argument('out')
    ap.add_argument('slug'); ap.add_argument('--margin', type=float, required=True)
    ap.add_argument('--drop', default='pre3'); ap.add_argument('--k', type=int, default=5)
    a = ap.parse_args()
    M, booster = export(a.model)
    print('numpy predictor max |diff|', check(M, booster, a.model))
    blob = base64.b64encode(zlib.compress(json.dumps(M, separators=(',', ':')).encode(), 9)).decode()

    feats = (HERE / 'features.py').read_text()
    feats = feats.split('"""', 2)[2]                          # drop the module docstring
    cell = f'''# ── Top-{a.k} reranker (ours, rerank5): re-order the top {a.k} before class-3 from the stage lists ──
# LambdaRank on the pipeline's own stage lists and precursor mass error, trained on enveda-180 timsTOF structures of
# the scorers' validation split (holdout/build_train.py). Leader changes only when a challenger leads by > margin.
import shutil, traceback
import numpy as np, pandas as pd
RR5_CFG = dict(k={a.k}, margin={a.margin}, drop={a.drop.split(',')!r})
RR5_MODEL = {blob!r}
RR5_FEATURES = {feats!r}
{PREDICT}
def _apex_rr5():
    import zlib, base64, json, shutil, time, traceback
    t0 = time.time()
    ns = {{}}
    exec(compile(RR5_FEATURES, 'rr5_features', 'exec'), ns)
    for n in RR5_CFG['drop']:
        ns['SOURCES'].pop(n, None)
    M = json.loads(zlib.decompress(base64.b64decode(RR5_MODEL)))
    shutil.copyfile(ROOT / 'submission.csv', ROOT / 'submission_before_rr5.csv')
    df = ns['build'](ROOT, COMP / 'test.parquet', RR5_CFG['k'], final='submission_before_rr5.csv')
    missing = [f for f in M['features'] if f not in df.columns]
    assert not missing, missing
    df['pred'] = _rr5_predict(M, df[M['features']].to_numpy(float))
    sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    groups = dict(tuple(df.groupby('molecule_id')))
    moved = lead = 0
    out = []
    for mid, smiles in zip(sub.molecule_id, sub.smiles):
        L = smiles.split(';')
        g = groups.get(mid)
        if g is None or len(g) < 2:
            out.append(smiles); continue
        g = g.sort_values('r_final')
        best = g.sort_values('pred', ascending=False, kind='stable')
        if best.iloc[0].r_final != 1 and best.iloc[0].pred - g.iloc[0].pred <= RR5_CFG['margin']:
            order = [g.iloc[0].smiles] + best[best.r_final != 1].smiles.tolist()
        else:
            order = best.smiles.tolist()
        lead += order[0] != L[0]
        moved += order != L[:len(order)]
        out.append(';'.join(order + L[len(order):]))
    sub['smiles'] = out
    sub.to_csv(ROOT / 'submission.csv', index=False)
    print(f'[rr5] {{len(sub)}} lists, {{moved}} re-ordered in the top {{RR5_CFG["k"]}}, {{lead}} new leaders, '
          f'margin {{RR5_CFG["margin"]}}, {{time.time() - t0:.0f}}s')

if globals().get('PIPELINE_DONE'):
    try:
        _apex_rr5()
    except Exception:
        traceback.print_exc()
        if (ROOT / 'submission_before_rr5.csv').is_file():
            shutil.copyfile(ROOT / 'submission_before_rr5.csv', ROOT / 'submission.csv')
        print('[rr5] FAILED: submission restored to the pre-reranker list')
else:
    print('[rr5] skipped: pipeline did not run')
'''
    nb = json.loads(Path(a.notebook).read_text())
    cells = nb['cells']
    src = lambda c: ''.join(c['source'])
    idx = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).lstrip().startswith('# ── X5: our class-3')]
    assert len(idx) == 1, idx
    cells.insert(idx[0], dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                              source=cell.splitlines(keepends=True)))
    for c in cells:
        c['source'] = re.sub('─{4,}', '──', src(c)).splitlines(keepends=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = a.slug.split('/')[1]
    (out / f'{name}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
    meta = json.loads(Path(a.metadata).read_text())
    meta.update(id=a.slug, title=name.replace('-', ' '), code_file=f'{name}.ipynb')
    meta.pop('id_no', None)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print('kernel', out / f'{name}.ipynb', (out / f'{name}.ipynb').stat().st_size, 'bytes; model blob', len(blob))


if __name__ == '__main__':
    main()
