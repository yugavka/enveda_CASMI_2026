"""Cross-validate a LambdaRank re-ordering of the final top K, with a leader-change margin.

Usage: python rerank5/train.py RUN_DIR TEST_PARQUET ANSWERS.csv [RUN_DIR TEST ANSWERS ...] [--k 5] [--final FILE] [--save MODEL]
Each run directory is a kernel output (submission.csv plus the stage files rerank5/features.py reads). Molecules are
split into 5 folds; each fold's lists are re-ordered by a model trained on the other folds, the leader changes only
when the best challenger beats it by more than the margin, and MRR@25 is compared with the unchanged final list.
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import SOURCES, build, feature_columns, lists, key  # noqa: E402

PARAMS = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[1], learning_rate=0.05, num_leaves=7,
              min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=0)
CFG = dict(rounds=200)
MARGINS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 1e9]


def rr(order, truth):
    for i, k in enumerate(order[:25], 1):
        if k == truth:
            return 1.0 / i
    return 0.0


def fit(df, cols):
    df = df.sort_values(['molecule_id', 'r_final'])
    ds = lgb.Dataset(df[cols], df.label, group=df.groupby('molecule_id', sort=False).size().loc[df.molecule_id.unique()])
    return lgb.train(PARAMS, ds, CFG['rounds'])


def reorder(g, margin):
    """g: one molecule's top-K rows with column 'pred'. Returns the new order of k14 for the top K."""
    g = g.sort_values('r_final')
    lead = g.iloc[0]
    best = g.sort_values('pred', ascending=False)
    if best.iloc[0].r_final != 1 and best.iloc[0].pred - lead.pred <= margin:
        # keep the leader, re-order the rest by the model
        rest = best[best.r_final != 1]
        return [lead.k14] + rest.k14.tolist()
    return best.k14.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+'); ap.add_argument('--k', type=int, default=5); ap.add_argument('--save')
    ap.add_argument('--drop', default='pre3', help='comma-separated stage lists left out of the features')
    ap.add_argument('--rounds', type=int, default=CFG['rounds'])
    ap.add_argument('--final', default='submission.csv', help='list to re-order (e.g. the snapshot before the ExtLib overlay)')
    a = ap.parse_args()
    CFG['rounds'] = a.rounds
    for n in filter(None, a.drop.split(',')):
        SOURCES.pop(n)
    assert len(a.runs) % 3 == 0
    frames, finals, truths = [], {}, {}
    for i in range(0, len(a.runs), 3):
        run, test, ans = a.runs[i:i + 3]
        df = build(run, test, a.k, a.final)
        tr = pd.read_csv(ans, dtype=str).set_index('molecule_id').inchikey14
        df['label'] = (df.k14 == df.molecule_id.map(tr)).astype(int)
        df['run'] = i // 3
        df['molecule_id'] = df.run.astype(str) + ':' + df.molecule_id
        frames.append(df)
        for mid, L in lists(Path(run) / a.final).items():
            finals[f'{i // 3}:{mid}'] = [key(s) for s in L]
        truths.update({f'{i // 3}:{m}': t for m, t in tr.items()})
    df = pd.concat(frames, ignore_index=True)
    cols = [c for c in feature_columns(df) if c != 'run']
    mols = np.array(sorted(df.molecule_id.unique()))
    rng = np.random.default_rng(0)
    fold = dict(zip(mols, rng.permutation(len(mols)) % 5))
    df['fold'] = df.molecule_id.map(fold)
    print('molecules', len(mols), 'with truth in top', a.k, int(df.groupby('molecule_id').label.max().sum()),
          'at rank 1', int(df[df.r_final.eq(1)].label.sum()))
    df['pred'] = np.nan
    for f in range(5):
        m = fit(df[df.fold != f], cols)
        df.loc[df.fold == f, 'pred'] = m.predict(df.loc[df.fold == f, cols])
    base = np.array([rr(finals[m], truths[m]) for m in mols])
    for margin in MARGINS:
        new = []
        groups = dict(tuple(df.groupby('molecule_id')))
        for m in mols:
            top = reorder(groups[m], margin) if m in groups else []
            order = top + [x for x in finals[m] if x not in top]
            new.append(rr(order, truths[m]))
        new = np.array(new)
        d = new - base
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f'margin {margin:>6}: MRR {base.mean():.4f} -> {new.mean():.4f}  delta {d.mean():+.4f} '
              f'[{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]  up {(d > 0).sum()} down {(d < 0).sum()}'
              f'  leader changes {int(((new != base) & ((new == 1) | (base == 1))).sum())}')
    m = fit(df, cols)
    imp = pd.Series(m.feature_importance('gain'), cols).sort_values(ascending=False)
    print('gain', imp.head(12).round(0).to_dict())
    if a.save:
        m.save_model(a.save)
        print('saved', a.save)


if __name__ == '__main__':
    main()
