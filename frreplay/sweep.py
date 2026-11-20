"""Sweep FR blend settings on holdout lists using replayed FR scores. Usage: sweep.py HOLDOUT_DIR SCRATCH"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from score import key
S = sys.argv[2]
FR = pd.read_parquet(f'{S}/frout/fr_scores.parquet')
mcols = [c for c in FR.columns if c.startswith('fr')]
FR['fr'] = FR[mcols].mean(1) if len(mcols) == 1 else FR[mcols].mean(1)
SETS = {'hx22': ('hx22/stage_17.csv', 'hans'), 'tx5': ('tx5/submission.csv', 'tans')}

def z(v):
    v = np.asarray(v, float); ok = ~np.isnan(v); out = np.zeros_like(v)
    if ok.sum() and v[ok].std() > 1e-8: out[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
    return out

def blend(lst, sc, w, keep, nz=None, wn=0.0):
    zz = z(sc) * w + (z(nz) * wn if nz is not None else 0)
    tail = sorted(range(keep, len(lst)), key=lambda j: -(-(j + 1) + zz[j]))
    return lst[:keep] + [lst[j] for j in tail]

def run(tag):
    fn, an = SETS[tag]
    sub = pd.read_csv(f'{S}/{fn}', dtype=str, keep_default_na=False)
    ans = pd.read_csv(f'{S}/{an}/answers.csv'); ans['k'] = ans.smiles.map(key); A = ans.set_index('molecule_id')
    f = FR[FR.set == tag]; fs = {(m, s): v for m, s, v in zip(f.molecule_id, f.smiles, f.fr)}
    npk = f.groupby('molecule_id').npk.max().to_dict()
    nf = pd.read_parquet(f'{S}/{tag if tag=="tx5" else "hx22"}/neural_candidate_features.parquet', columns=['molecule_id', 'smiles', 'neural_score', 'library_max'])
    lib = nf.groupby('molecule_id').library_max.max().fillna(0).to_dict()
    ns = {(m, s): v for m, s, v in zip(nf.molecule_id, nf.smiles, nf.neural_score)}
    data = []
    for m, s in zip(sub.molecule_id, sub.smiles):
        lst = s.split(';'); kk = [key(x) for x in lst]
        sc = np.array([fs.get((m, x), np.nan) for x in lst], float)
        nv = np.array([ns.get((m, x), np.nan) for x in lst], float)
        data.append((m, lst, kk, sc, nv, npk.get(m, 0) >= 3, lib.get(m, 0.0)))
    def score(params):
        out = {'negative': [], 'positive': []}
        for m, lst, kk, sc, nv, ok, lb in data:
            idx = list(range(len(lst)))
            keep = params['keep'] if lb < params.get('libtau', 9) else max(params['keep'], 1)
            if ok and len(lst) > keep + 1 and np.isfinite(sc).any():
                o = blend(idx, sc, params['w'], keep, nv, params.get('wn', 0))
                if params.get('swap') is not None and len(o) > 1:
                    zf, zn = z(sc), z(nv)
                    a, b = o[0], o[1]
                    if zf[b] - zf[a] >= params['swap'] and (params.get('nagree') is None or (np.isfinite(nv[[a, b]]).all() and zn[b] - zn[a] >= params['nagree'])):
                        o = [b, a] + o[2:]
            else:
                o = idx
            t = A.k.get(m); r = next((i + 1 for i, j in enumerate(o) if kk[j] == t), 0)
            out[A.ionization_mode[m]].append(1 / r if r else 0)
        return {k: (np.mean(v), np.array(v)) for k, v in out.items()}
    return score

base = dict(w=3.0, keep=2)
grid = [dict(w=w, keep=0) for w in (2.5, 3, 4, 5, 6, 8)] + [dict(w=w, keep=1) for w in (4, 5, 6, 8)] + \
       [dict(w=w, keep=0, libtau=t) for w in (3, 4, 5) for t in (0.5, 0.7, 0.85)] + [dict(w=3.0, keep=2, swap=1.5, libtau=0.7)]
for tag in [t for t in SETS if (FR.set == t).any()]:
    sc = run(tag); b = sc(base)
    print(f'\n== {tag}  base neg {b["negative"][0]:.4f} pos {b["positive"][0]:.4f}')
    for p in grid:
        r = sc(p); line = f'{str(p):55s}'
        for md in ('negative', 'positive'):
            d = r[md][1] - b[md][1]
            line += f' | {md[:3]} {r[md][0]:.4f} d={d.mean():+.4f} up={int((d>0).sum())} dn={int((d<0).sum())}'
        print(line)
