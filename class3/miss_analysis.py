"""Why class-3 generation misses: how the truth differs from its spectral neighbours when no rule plan rebuilt it.

For the queries of a bench run (its per_query.csv says which ones were missed at --thr), recompute the K spectral
neighbours exactly as class3/bench.py does, take the neighbour structurally closest to the truth (Morgan Tanimoto) and
record the formula difference truth - neighbour and whether any 1..2-step rule plan matches its mass. The commonest
uncovered differences are the rules worth adding; covered ones point at SMARTS that are too narrow.

    .venv/bin/python -I class3/miss_analysis.py --bench class3/results_rank_train --out class3/results_miss
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdMolDescriptors

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'frag')]
import candidates as C  # noqa: E402
import library as L  # noqa: E402
import transforms as T  # noqa: E402
from bench import load_queries  # noqa: E402


def formula_counts(m):
    return Counter({el: int(n or 1) for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', rdMolDescriptors.CalcMolFormula(m))})


def delta_label(a, b):
    """Formula of a - b, e.g. '+C2H4O' or '-CH2+O'; '0' for isomers."""
    d = Counter(a)
    d.subtract(b)
    plus = ''.join(f'{el}{n if n > 1 else ""}' for el, n in sorted(d.items()) if n > 0)
    minus = ''.join(f'{el}{-n if n < -1 else ""}' for el, n in sorted(d.items()) if n < 0)
    return (f'+{plus}' if plus else '') + (f'-{minus}' if minus else '') or '0'


def _reach(args):
    nb, mass, ik = args
    hit = lambda d: next((p for c, p in d.items() if C.k14(c) == ik), None)
    capped = hit(T.generate_plans(nb, mass, max_steps=2, cap=C.CAP_PER_NEIGHBOUR))
    full = capped or hit(T.generate_plans(nb, mass, max_steps=2, cap=20000))
    return capped is not None, full is not None, '+'.join(full) if full else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='class3/results_rank_train')
    ap.add_argument('--data', default='data/train.parquet')
    ap.add_argument('--cache', default='data/cache')
    ap.add_argument('--out', default='class3/results_miss')
    ap.add_argument('--thr', type=float, default=0.85)
    a = ap.parse_args()
    t0 = time.time()
    cfg = json.loads((Path(a.bench) / 'config.json').read_text())
    pq = pd.read_csv(Path(a.bench) / 'per_query.csv')
    pq = pq[np.isclose(pq.thr, a.thr)].set_index('ik')
    meta, frag_m, nl_m = L.load(Path(a.cache))
    structs = meta.drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles
    mols = [Chem.MolFromSmiles(s) for s in structs]
    ok = np.array([m is not None for m in mols])
    structs, mols = structs[ok], [m for m in mols if m is not None]
    fps = [C.FPG.GetFingerprint(m) for m in mols]
    exclude = set(pd.read_csv(cfg['exclude']).ik) if cfg.get('exclude') else set()
    queries = load_queries(a.data, cfg['source'], cfg['n'], cfg['seed'], cfg['model'], exclude, not cfg['no_np_first'])
    print(f'{len(queries)} queries, {int((~pq.generated).sum())} missed at thr {a.thr} ({time.time() - t0:.0f}s)', flush=True)

    rows = []
    for n, q in enumerate(queries, 1):
        if q['ik'] not in pq.index:
            continue
        tm = Chem.MolFromSmiles(q['smiles'])
        tan = np.array(DataStructs.BulkTanimotoSimilarity(C.FPG.GetFingerprint(tm), fps))
        sims = C.neighbour_scores(q, meta, frag_m, nl_m).reindex(structs.index).fillna(0.0).to_numpy()
        keep = (tan < a.thr) & (structs.index != q['ik'])
        idx = np.flatnonzero(keep)[np.argsort(-sims[keep], kind='stable')[:cfg['k']]]
        best = idx[np.argmax(tan[idx])]
        nm = mols[best]
        dmass = q['mass'] - Descriptors.ExactMolWt(nm)
        tol = max(0.003, 10e-6 * q['mass'])
        rows.append(dict(ik=q['ik'], lib=q['lib'], generated=bool(pq.generated[q['ik']]),
                         best_tan=float(tan[best]), best_spec_rank=int(np.flatnonzero(idx == best)[0]) + 1,
                         delta=delta_label(formula_counts(tm), formula_counts(nm)), dmass=dmass,
                         covered=bool(T.plans(dmass, tol, 2)), heavy_diff=tm.GetNumHeavyAtoms() - nm.GetNumHeavyAtoms(),
                         truth_smiles=q['smiles'], nb_smiles=structs.iloc[best], mass=q['mass']))
        if n % 200 == 0:
            print(f'{n}/{len(queries)} ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    # reachability from the closest neighbour: with the bench's per-neighbour cap and without it
    todo = df.index[~df.generated & df.covered & (df.best_tan >= 0.5)]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(_reach, [(df.nb_smiles[i], df.mass[i], df.ik[i]) for i in todo], chunksize=4))
    for col in ('reach_cap', 'reach_full', 'plan_full'):
        df[col] = None
    for i, r in zip(todo, res):
        df.loc[i, ['reach_cap', 'reach_full', 'plan_full']] = r
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'per_query.csv', index=False)
    miss = df[~df.generated]
    print(f'\nmissed {len(miss)} / {len(df)}; best neighbour Tanimoto median {miss.best_tan.median():.2f}; '
          f'its formula difference covered by a rule plan: {miss.covered.mean():.2f}')
    top = (miss.groupby('delta').agg(n=('ik', 'size'), covered=('covered', 'mean'), dmass=('dmass', 'median'),
                                     tan=('best_tan', 'median'))
           .sort_values('n', ascending=False))
    top.to_csv(out / 'deltas.csv')
    near = miss[miss.covered & (miss.best_tan >= 0.5)]
    print(f'near misses (tan >= 0.5, delta covered): {len(near)}; reachable from the closest neighbour with the cap '
          f'{near.reach_cap.mean():.2f}, without {near.reach_full.mean():.2f}')
    print(near[near.reach_full == True].plan_full.value_counts().head(15).to_string())
    print(top.head(40).round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
