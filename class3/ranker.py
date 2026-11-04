"""Learned ranker for generated class-3 candidates (LightGBM LambdaRank).

Trains on the candidate rows that class3/bench.py dumps for one query set and evaluates on a disjoint set against
the hand-made neural + fragment + parent ranking. A query is one (structure, threshold) pair; queries without the
truth among their candidates count as reciprocal rank 0 for every method.

    .venv/bin/python -I class3/ranker.py --train class3/results_rank_train --eval class3/results_rank_eval
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidates as C  # noqa: E402

NUMERIC = ['frag', 'neural', 'parent_sim', 'parent_rank', 'z_frag', 'z_neural', 'z_parent', 'rank_frag', 'rank_neural',
           'support', 'n_steps', 'tan_parent', 'heavy', 'heavy_parent', 'n_cands'] + C.QUERY_FEATURES
CATEGORICAL = ['rule1', 'rule2']
# the notebook inserts our top 3 at ranks 3-5, so the lambda gradients stop at rank 5 and early stopping looks at NDCG@3
PARAMS = dict(objective='lambdarank', metric='ndcg', eval_at=[3], lambdarank_truncation_level=5, learning_rate=0.05,
              num_leaves=15, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, verbose=-1, seed=0)


def load(d):
    c = pd.read_parquet(Path(d) / 'candidates.parquet')
    q = pd.read_csv(Path(d) / 'per_query.csv')
    q['qid'] = q.ik + '|' + q.thr.astype(str)
    c['qid'] = c.ik + '|' + c.thr.astype(str)
    groups = c.groupby('qid', sort=False).smiles.apply(list)
    with ProcessPoolExecutor() as pool:
        cons = dict(zip(groups.index, pool.map(C.consensus, groups, chunksize=8)))
    return C.add_query_features(c, cons), q


def matrix(c, cats):
    x = c[NUMERIC + CATEGORICAL].copy()
    for col in CATEGORICAL:
        x[col] = pd.Categorical(x[col], categories=cats[col])
    return x


def ranks(c, score):
    """Rank of the label in each qid under `score` (tie block middle); qids without the label are left out."""
    c = c.assign(s=score)
    out = {}
    for qid, g in c.groupby('qid', sort=False):
        if g.label.any():
            s, t = g.s.to_numpy(), g.s[g.label == 1].iloc[0]
            out[qid] = 1 + (s > t).sum() + ((s == t).sum() - 1) / 2
    return pd.Series(out)


def rr25(c, score):
    """Reciprocal rank (tie block middle, 0 beyond 25) of the label in each qid, under `score`."""
    c = c.assign(s=score)
    out = {}
    for qid, g in c.groupby('qid', sort=False):
        if not g.label.any():
            continue
        s, t = g.s.to_numpy(), g.s[g.label == 1].iloc[0]
        r = 1 + (s > t).sum() + ((s == t).sum() - 1) / 2
        out[qid] = 1.0 / r if r <= 25 else 0.0
    return pd.Series(out)


def compact(text):
    """LightGBM model text without what prediction does not read (tree byte sizes, per-node counts and weights,
    internal values, importances, parameters): about half the size, identical predictions. Keeps pandas_categorical."""
    drop = ('tree_sizes=', 'leaf_weight=', 'leaf_count=', 'internal_value=', 'internal_weight=', 'internal_count=')
    head, tail = text.split('end of trees', 1)
    cats = [ln for ln in tail.splitlines() if ln.startswith('pandas_categorical:')]
    return '\n'.join(ln for ln in head.split('\n') if not ln.startswith(drop)) + 'end of trees\n\n' + '\n'.join(cats) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='class3/results_rank_train')
    ap.add_argument('--eval', default='class3/results_rank_eval')
    ap.add_argument('--out', default='class3/ranker')
    ap.add_argument('--rounds', type=int, default=2000)
    ap.add_argument('--compare', default='', help='eval_rr.csv of an earlier ranker for a paired difference')
    a = ap.parse_args()
    tr, _ = load(a.train)
    ev, evq = load(a.eval)
    cats = {col: sorted(set(tr[col]) | set(ev[col])) for col in CATEGORICAL}

    # train only on queries whose truth was generated; early-stop on 20% of the training structures
    tr = tr[tr.groupby('qid').label.transform('max') == 1].sort_values('qid', kind='stable')
    iks = np.array(sorted(tr.ik.unique()))
    rng = np.random.default_rng(0)
    inner = set(rng.choice(iks, size=len(iks) // 5, replace=False))
    fit, val = tr[~tr.ik.isin(inner)], tr[tr.ik.isin(inner)]
    group = lambda d: d.groupby('qid', sort=False).size().to_numpy()
    dfit = lgb.Dataset(matrix(fit, cats), fit.label, group=group(fit), categorical_feature=CATEGORICAL)
    dval = lgb.Dataset(matrix(val, cats), val.label, group=group(val), categorical_feature=CATEGORICAL, reference=dfit)
    model = lgb.train(PARAMS, dfit, a.rounds, valid_sets=[dval],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    print(f'train queries with truth: {tr.qid.nunique()} ({fit.qid.nunique()} fit / {val.qid.nunique()} early-stop), '
          f'best iteration {model.best_iteration}')

    # evaluate: every eval query counts; no truth generated -> 0
    scores = {'frag': ev.frag, 'neural+frag+parent': ev.z_neural + ev.z_frag + 0.5 * ev.z_parent,
              'ranker': model.predict(matrix(ev, cats), num_iteration=model.best_iteration)}
    base = pd.Series(0.0, index=evq.qid)
    res = pd.DataFrame({k: base.add(rr25(ev, v), fill_value=0).reindex(evq.qid).fillna(0.0) for k, v in scores.items()})
    res['thr'] = evq.set_index('qid').thr.reindex(res.index).to_numpy()
    res['ik'] = evq.set_index('qid').ik.reindex(res.index).to_numpy()
    summary = res.groupby('thr')[list(scores)].mean()
    print('MRR@25 on the eval queries (all queries; not generated = 0):')
    print(summary.round(4).to_string())
    top1 = {k: rr25(ev, v).pipe(lambda s: float((s == 1).mean())) for k, v in scores.items()}
    print('rank 1 when generated:', {k: round(v, 3) for k, v in top1.items()})
    # what the notebook gets: our top 3 at ranks 3-5, so a truth at our rank r <= 3 scores 1 / (r + 2)
    for k, v in scores.items():
        r = ranks(ev, v).reindex(res.index)
        res[f'ins3_{k}'] = np.where(r <= 3, 1 / (r + 2), 0.0)
        res[f'hit3_{k}'] = (r <= 3).astype(float)
    print('insertion score (1/(r+2) for our rank r <= 3) and hit@3:')
    print(res.groupby('thr')[[f'{p}_{k}' for p in ('ins3', 'hit3') for k in scores]].mean().round(4).to_string())

    # paired bootstrap over structures (all thresholds of a structure resampled together)
    per_ik = res.groupby('ik')[list(scores)].mean()
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(per_ik), (4000, len(per_ik)))
    for other in ('neural+frag+parent', 'frag'):
        d = (per_ik['ranker'] - per_ik[other]).to_numpy()
        m = d[idx].mean(1)
        print(f'ranker - {other}: {d.mean():+.4f} [{np.quantile(m, .025):+.4f}, {np.quantile(m, .975):+.4f}]')
    if a.compare:  # paired against an earlier run's eval_rr.csv (same eval queries)
        old = pd.read_csv(a.compare, index_col=0)
        for col in ('ranker', 'ins3_ranker'):
            if col in old:
                d = (res[col] - old[col].reindex(res.index).fillna(0.0)).groupby(res.ik).mean().to_numpy()
                m = d[idx].mean(1)
                print(f'{col} - {a.compare}: {d.mean():+.4f} [{np.quantile(m, .025):+.4f}, {np.quantile(m, .975):+.4f}]')

    imp = pd.Series(model.feature_importance('gain'), index=NUMERIC + CATEGORICAL).sort_values(ascending=False)
    print('feature gain:', (imp / imp.sum()).round(3).to_dict())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = compact(model.model_to_string(num_iteration=model.best_iteration))
    x = matrix(ev, cats)
    assert np.allclose(lgb.Booster(model_str=text).predict(x), model.predict(x, num_iteration=model.best_iteration))
    (out / 'ranker.txt').write_text(text)
    summary.to_csv(out / 'eval_summary.csv')
    res.to_csv(out / 'eval_rr.csv')  # per-query reciprocal ranks, for paired comparisons between runs
    (out / 'meta.json').write_text(json.dumps(dict(numeric=NUMERIC, categorical=CATEGORICAL, categories=cats,
                                                   params=PARAMS, best_iteration=model.best_iteration), indent=2))


if __name__ == '__main__':
    main()
