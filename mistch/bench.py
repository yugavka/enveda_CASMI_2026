"""Bench MIST msg_noaug on enveda-180 timsTOF spectra: rank the true structure among same-formula train structures.

Per sampled structure: up to 3 positive [M+H]+ / [M+Na]+ spectra of one adduct (test-like), the true formula, the
predicted fingerprint, cosine to every same-formula structure of train.parquet (InChIKey-14 unique). Prints MRR@25,
top-1 and the truth's cosine, by pool size. Writes per-structure ranks to OUT.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import featurize as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--train', default='data/train.parquet')
ap.add_argument('--ckpt', default='ext/mist_ckpt/mist_msg_noaug.ckpt')
ap.add_argument('--n', type=int, default=600)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='mistch/bench_ranks.csv')
a = ap.parse_args()

t0 = time.time()
cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
e = pq.read_table(a.train, columns=cols, filters=[('ingest_lib', '=', 'enveda-180'),
                                                  ('adduct', 'in', ['[M+H]+', '[M+Na]+'])]).to_pandas()
e = e[(e.precursor_mz > 245) & (e.precursor_mz < 460)]
rng = np.random.default_rng(a.seed)
keys = rng.choice(e.inchikey14.unique(), a.n, replace=False)
e = e[e.inchikey14.isin(set(keys))]
print('sampled', len(keys), 'structures', len(e), 'spectra', '%.0fs' % (time.time() - t0), flush=True)

pool = pq.read_table(a.train, columns=['inchikey14', 'normalized_smiles', 'molecular_formula']).to_pandas()
pool = pool[pool.molecular_formula.isin(set(e.molecular_formula))].drop_duplicates('inchikey14')
by_f = {f: g for f, g in pool.groupby('molecular_formula')}
print('pool rows', len(pool), '%.0fs' % (time.time() - t0), flush=True)

rows, meta = [], []
for k, g in e.groupby('inchikey14'):
    ad = '[M+H]+' if (g.adduct == '[M+H]+').any() else '[M+Na]+'
    g = g[g.adduct == ad].head(3)
    pre = float(g.precursor_mz.median())
    merged = F.merge(list(zip(g.ms2_mzs, g.ms2_normalized_intensities)), pre)
    r = F.featurize(merged, g.molecular_formula.iloc[0], ad)
    if r is None:
        continue
    rows.append(r)
    meta.append((k, g.molecular_formula.iloc[0], g.normalized_smiles.iloc[0], ad, len(g), r['num_peaks'] - 1))

dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = F.load_model(a.ckpt, dev)
P = F.predict(model, rows, dev)
print('predicted', len(P), '%.0fs' % (time.time() - t0), flush=True)

out = []
fpc = {}
for (k, f, smi, ad, ns, npk), p in zip(meta, P):
    g = by_f[f]
    fps, ks = [], []
    for kk, s in zip(g.inchikey14, g.normalized_smiles):
        if s not in fpc:
            fpc[s] = F.fingerprint(s)
        if fpc[s] is not None:
            fps.append(fpc[s]); ks.append(kk)
    c = F.cosine(p, np.stack(fps))
    order = np.argsort(-c)
    rank = int(np.where(np.asarray(ks)[order] == k)[0][0]) + 1 if k in ks else 0
    out.append(dict(ik=k, formula=f, adduct=ad, spectra=ns, peaks=npk, pool=len(ks), rank=rank,
                    cos_true=float(c[ks.index(k)]) if k in ks else np.nan, cos_top=float(c[order[0]])))
d = pd.DataFrame(out)
d.to_csv(a.out, index=False)
d['rr'] = np.where((d['rank'] > 0) & (d['rank'] <= 25), 1 / d['rank'].clip(lower=1), 0)
d['rand'] = np.minimum(1.0, np.array([sum(1 / i for i in range(1, min(n, 25) + 1)) / n for n in d.pool]))
print('structures', len(d), 'MRR@25 %.3f  top1 %.3f  random MRR %.3f' % (d.rr.mean(), (d['rank'] == 1).mean(), d.rand.mean()))
d['bin'] = pd.cut(d.pool, [0, 1, 5, 25, 100, 1e9], labels=['1', '2-5', '6-25', '26-100', '>100'])
print(d.groupby('bin', observed=True).agg(n=('rr', 'size'), mrr=('rr', 'mean'), top1=('rank', lambda r: (r == 1).mean()),
                                          rand=('rand', 'mean'), cos_true=('cos_true', 'mean')).round(3))
print('peaks assigned median', d.peaks.median(), ' %.0fs' % (time.time() - t0))
