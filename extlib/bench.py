"""Offline bench for the external-library overlay: Enveda timsTOF spectra of train (known structures) against ExtLib
references, i.e. the same cross-instrument match the overlay makes on the hidden test. enveda-np-examples (250 natural
products, 30% of them in ExtLib) is the test-like set; enveda-180 has almost no structure in ExtLib (13 of 183k).

For a sample of train molecules it writes one row per (molecule, reference structure) with several match scores, so
rules (threshold, peaks, margin, precursor handling, merged spectra) can be compared by true/false rank-1 promotions.

Usage: python extlib/bench.py EXTLIB_DIR OUT.parquet [--n 6000] [--seed 0] [--massbank spectra.parquet]
"""
import argparse

import numpy as np
import pandas as pd

TEST_ADDUCTS = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']
TOL = 0.015


def cosine(qm, qa, rm, ra):
    """Greedy one-to-one sqrt-intensity cosine (the overlay's): returns (cosine, matched peaks)."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa = qa / (np.linalg.norm(qa) + 1e-12); ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - TOL, 'left'); j1 = np.searchsorted(rm, qm + TOL, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += p; n += 1
    return float(s), n


def clean(mz, it, prec, drop_prec=False):
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    ok = (mz > 0) & (it > 0) & (mz <= prec + 0.5)
    if drop_prec:
        ok &= mz < prec - 1.5
    mz, it = mz[ok], it[ok]
    o = np.argsort(mz)
    return mz[o], np.sqrt(it[o])


def merge(specs):
    """Union of peaks over spectra (max sqrt-intensity within TOL)."""
    if not specs:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate([s[0] for s in specs]); a = np.concatenate([s[1] / (s[1].max() + 1e-12) for s in specs])
    o = np.argsort(mz); mz, a = mz[o], a[o]
    om, oa = [], []
    for m, v in zip(mz, a):
        if om and m - om[-1] <= TOL:
            if v > oa[-1]:
                oa[-1] = v
        else:
            om.append(m); oa.append(v)
    return np.array(om), np.array(oa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ext'); ap.add_argument('out')
    ap.add_argument('--n', type=int, default=100000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train', default='data/train.parquet'); ap.add_argument('--lib', default='enveda-np-examples'); ap.add_argument('--max-spectra', type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    meta = pd.read_parquet(f'{a.ext}/ext_meta.parquet')
    mzs = np.load(f'{a.ext}/ext_mz.npy', mmap_mode='r'); ins = np.load(f'{a.ext}/ext_in.npy', mmap_mode='r')
    meta['row'] = np.arange(len(meta))
    meta['mode'] = np.where(meta.ionization_mode.str.lower().str.startswith('pos'), 1, -1)
    meta = meta.sort_values('precursor_mz').reset_index(drop=True)
    P = meta.precursor_mz.to_numpy(float)
    ext_keys = set(meta.inchikey14.astype(str))

    cols = ['ingest_lib', 'inchikey14', 'ionization_mode', 'adduct', 'precursor_mz', 'ms2_mzs',
            'ms2_normalized_intensities', 'num_peaks']
    tr = pd.read_parquet(a.train, columns=cols, filters=[('ingest_lib', '==', a.lib)])
    tr = tr[tr.adduct.isin(TEST_ADDUCTS) & (tr.num_peaks >= 5)]
    keys = tr.inchikey14.drop_duplicates().to_numpy()
    pick = set(rng.choice(keys, min(a.n, len(keys)), replace=False))
    tr = tr[tr.inchikey14.isin(pick)]
    print('molecules', len(pick), 'in ExtLib', sum(k in ext_keys for k in pick), 'spectra', len(tr), flush=True)

    ref_cache = {}

    def ref(i, drop):
        k = (i, drop)
        if k not in ref_cache:
            r = meta.row.iat[i]
            ref_cache[k] = clean(mzs[r], ins[r] ** 2, P[i], drop)   # ExtLib stores sqrt intensities
        return ref_cache[k]

    rows = []
    for n_done, (k14, g) in enumerate(tr.groupby('inchikey14', sort=False)):
        # one ion mode per molecule, a few spectra, as in the test
        mode_s = g.ionization_mode.iloc[rng.integers(len(g))]
        g = g[g.ionization_mode == mode_s]
        g = g.sample(min(len(g), a.max_spectra), random_state=int(rng.integers(1 << 31)))
        mode = 1 if mode_s.startswith('pos') else -1
        per = {}
        qs, qs_np, refs_by_struct = [], [], {}
        for r in g.itertuples(index=False):
            prec = float(r.precursor_mz)
            q = clean(r.ms2_mzs, r.ms2_normalized_intensities, prec)
            qn = clean(r.ms2_mzs, r.ms2_normalized_intensities, prec, True)
            qs.append(q); qs_np.append(qn)
            tol = prec * 10e-6 + 0.002
            lo, hi = np.searchsorted(P, prec - tol, 'left'), np.searchsorted(P, prec + tol, 'right')
            for i in range(lo, hi):
                if meta['mode'].iat[i] != mode:
                    continue
                sk = str(meta.inchikey14.iat[i])
                c, n = cosine(*q, *ref(i, False))
                cn, nn = cosine(*qn, *ref(i, True))
                d = per.setdefault(sk, dict(cos=0.0, k=0, cos_np=0.0, k_np=0, n_ref=set(), cos4=0.0, cosnp4=0.0,
                                            ppm=99.0, all=[]))
                d['n_ref'].add(i); d['all'].append(c)
                d['ppm'] = min(d['ppm'], abs(prec - P[i]) / prec * 1e6)
                if c > d['cos']:
                    d['cos'], d['k'] = c, n
                if n >= 4 and c > d['cos4']:
                    d['cos4'] = c
                if cn > d['cos_np']:
                    d['cos_np'], d['k_np'] = cn, nn
                if nn >= 4 and cn > d['cosnp4']:
                    d['cosnp4'] = cn
                refs_by_struct.setdefault(sk, set()).add(i)
        if not per:
            rows.append(dict(mol=k14, struct='', truth=False, in_ext=k14 in ext_keys, mode=mode, n_q=len(g)))
            continue
        qm = merge(qs); qmn = merge(qs_np)
        for sk, d in per.items():
            rm = merge([ref(i, False) for i in refs_by_struct[sk]])
            rmn = merge([ref(i, True) for i in refs_by_struct[sk]])
            cm, km = cosine(*qm, *rm); cmn, kmn = cosine(*qmn, *rmn)
            al = sorted(d['all'], reverse=True)
            rows.append(dict(mol=k14, struct=sk, truth=sk == k14, in_ext=k14 in ext_keys, mode=mode, n_q=len(g),
                             cos=d['cos'], k=d['k'], cos4=d['cos4'], cos_np=d['cos_np'], k_np=d['k_np'],
                             cosnp4=d['cosnp4'], n_ref=len(d['n_ref']), ppm=d['ppm'], cos_merged=cm, k_merged=km,
                             cosnp_merged=cmn, k_np_merged=kmn, cos_mean2=float(np.mean(al[:2])),
                             cos_med=float(np.median(al))))
        if (n_done + 1) % 500 == 0:
            print(n_done + 1, flush=True)
    pd.DataFrame(rows).to_parquet(a.out, index=False)
    print('rows', len(rows))


if __name__ == '__main__':
    main()
