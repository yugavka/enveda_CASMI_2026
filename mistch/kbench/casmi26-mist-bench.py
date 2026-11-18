# MIST vs the pipeline's neural scorers on enveda-180 timsTOF spectra of structures the scorers held out.
# Task: rank the true structure among same-formula train structures (cap 300 per pool, truth always in).
# Scorers: sanpier casmi-spectrum-model-v1 best_validation_model.pt, v80 best_validation_model.pt (if found),
# MIST msg_aug and canopus_aug (borisbezmenov/casmi26-mist). Prints MRR@25 for each and for z-score blends.
import glob, os, subprocess, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq

T0 = time.time()
whl = sorted(glob.glob('/kaggle/input/**/rdkit-2026.3.3-cp%d%d-*.whl' % sys.version_info[:2], recursive=True))
try:
    import rdkit  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', whl[0]], check=True)
import torch
MD = os.path.dirname(sorted(glob.glob('/kaggle/input/**/mist_featurize.py', recursive=True))[0])
sys.path.insert(0, os.path.join(MD, 'mist_pkg')); sys.path.insert(0, MD)
import mist_featurize as F

COMP = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)[0])
SAN = os.path.dirname(sorted(glob.glob('/kaggle/input/**/casmi_spectrum_model_v1/inference.py', recursive=True))[0])
man = pd.read_parquet(os.path.join(SAN, 'spectrum_split_manifest.parquet'), columns=['key', 'split'])
val = set(man.loc[man.split.eq('validation'), 'key'].astype(str))
print('validation keys', len(val), 'sanpier', SAN, flush=True)

cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
        'ms2_normalized_intensities', 'collision_energy_ev', 'instrument_type']
e = pq.read_table(os.path.join(COMP, 'train.parquet'), columns=cols,
                  filters=[('ingest_lib', '=', 'enveda-180'), ('adduct', 'in', ['[M+H]+', '[M+Na]+'])]).to_pandas()
e = e[e.inchikey14.isin(val) & (e.instrument_type == 'timsTOF') & (e.precursor_mz > 245) & (e.precursor_mz < 460)]
rng = np.random.default_rng(0)
keys = rng.choice(np.array(sorted(e.inchikey14.unique())), min(800, e.inchikey14.nunique()), replace=False)
e = e[e.inchikey14.isin(set(keys))]
pool = pq.read_table(os.path.join(COMP, 'train.parquet'), columns=['inchikey14', 'normalized_smiles', 'molecular_formula']).to_pandas()
pool = pool[pool.molecular_formula.isin(set(e.molecular_formula))].drop_duplicates('inchikey14')
by_f = {f: g for f, g in pool.groupby('molecular_formula')}
print('structures', len(keys), 'spectra', len(e), 'pool', len(pool), '%.0fs' % (time.time() - T0), flush=True)

items = []
for k, g in e.groupby('inchikey14'):
    ad = '[M+H]+' if (g.adduct == '[M+H]+').any() else '[M+Na]+'
    g = g[g.adduct == ad].head(3)
    f = g.molecular_formula.iloc[0]
    p = by_f[f]
    others = p[p.inchikey14 != k]
    if len(others) > 299:
        others = others.sample(299, random_state=0)
    cand = [g.normalized_smiles.iloc[0]] + list(others.normalized_smiles)
    items.append(dict(k=k, f=f, ad=ad, g=g, cand=cand))

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
S = {}
sys.path.insert(0, SAN)
from inference import Scorer  # noqa: E402
scorers = [('sanpier', SAN)]
for p in sorted(glob.glob('/kaggle/input/**/best_validation_model.pt', recursive=True)):
    d = os.path.dirname(p)
    if d != SAN and os.path.exists(os.path.join(d, 'config.json')) and 'v80' not in dict(scorers):
        scorers.append(('v80', d))
for name, d in scorers:
    try:
        sc = Scorer(d, checkpoint='best_validation_model.pt', device=dev)
        out = []
        for it in items:
            spec = [dict(mzs=m, intensities=i, precursor_mz=pm, adduct=it['ad'], ionization_mode='positive', collision_energy=ce)
                    for m, i, pm, ce in zip(it['g'].ms2_mzs, it['g'].ms2_normalized_intensities, it['g'].precursor_mz,
                                            it['g'].collision_energy_ev)]
            out.append(np.asarray(sc.score_candidates(spec, it['cand']), float))
        S[name] = out
        print(name, 'done', d, '%.0fs' % (time.time() - T0), flush=True)
    except Exception as exc:
        print(name, 'failed', repr(exc)[:300], flush=True)

fpc = {}
def fps(cand):
    rows = []
    for s in cand:
        if s not in fpc:
            fpc[s] = F.fingerprint(s)
        rows.append(fpc[s] if fpc[s] is not None else np.zeros(4096, np.uint8))
    return np.stack(rows)
rows = []
for it in items:
    pm = float(it['g'].precursor_mz.median())
    rows.append(F.featurize(F.merge(list(zip(it['g'].ms2_mzs, it['g'].ms2_normalized_intensities)), pm), it['f'], it['ad']))
for ck in ('mist_msg_aug', 'mist_canopus_aug'):
    m = F.load_model(os.path.join(MD, ck + '.ckpt'), dev)
    ok = [r is not None for r in rows]
    P = F.predict(m, [r for r in rows if r is not None], torch.device(dev))
    out, j = [], 0
    for it, o in zip(items, ok):
        if o:
            out.append(F.cosine(P[j], fps(it['cand']))); j += 1
        else:
            out.append(np.zeros(len(it['cand'])))
    S[ck] = out
    del m
    print(ck, 'done', '%.0fs' % (time.time() - T0), flush=True)

def z(x):
    x = np.where(np.isfinite(x), x, np.nan)
    return np.nan_to_num((x - np.nanmean(x)) / (np.nanstd(x) + 1e-9), nan=-10)
def mrr(score_lists):
    rr = []
    for s in score_lists:
        r = 1 + int(np.sum(s[1:] > s[0])) + 0.5 * int(np.sum(s[1:] == s[0]))
        rr.append(1 / r if r <= 25 else 0)
    return float(np.mean(rr))
n = np.array([len(it['cand']) for it in items])
print('\nstructures', len(items), 'pool median', int(np.median(n)), 'pools of 1:', int((n == 1).sum()))
print('random MRR %.3f' % np.mean([sum(1 / i for i in range(1, min(k, 25) + 1)) / k for k in n]))
for name in S:
    print('%-18s MRR@25 %.3f' % (name, mrr(S[name])))
base = [z(a) + (z(b) if 'v80' in S else 0) for a, b in zip(S['sanpier'], S.get('v80', S['sanpier']))]
print('%-18s MRR@25 %.3f' % ('neural blend', mrr(base)))
for ck in ('mist_msg_aug', 'mist_canopus_aug'):
    for w in (0.25, 0.5, 1.0, 2.0):
        print('neural + %.2f x z(%s) MRR@25 %.3f' % (w, ck, mrr([b + w * (1 + ('v80' in S)) * z(m) for b, m in zip(base, S[ck])])))
both = [z(a) + z(b) for a, b in zip(S['mist_msg_aug'], S['mist_canopus_aug'])]
print('%-18s MRR@25 %.3f' % ('mist both', mrr(both)))
for w in (0.5, 1.0):
    print('neural + %.2f x mist both MRR@25 %.3f' % (w, mrr([b + w * (1 + ('v80' in S)) * m / 2 for b, m in zip(base, both)])))
big = n > 25
for name, L in [('neural blend', base), ('mist_msg_aug', S['mist_msg_aug']),
                ('neural+1.0 msg', [b + (1 + ('v80' in S)) * z(m) for b, m in zip(base, S['mist_msg_aug'])])]:
    print('pools>25 %-16s %.3f   pools<=25 %.3f' % (name, mrr([x for x, b in zip(L, big) if b]), mrr([x for x, b in zip(L, big) if not b])))
pd.DataFrame(dict(k=[it['k'] for it in items], n=n, **{name: [float(s[0]) for s in S[name]] for name in S})).to_csv('bench_true_scores.csv', index=False)
print('total %.0fs' % (time.time() - T0))
