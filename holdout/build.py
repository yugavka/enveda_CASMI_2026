"""Build a holdout test set from takumuhata/casmi26-extlib (CC0) for full-pipeline experiments.

The visible test.parquet is a placeholder made from train spectra, so it cannot rank pipeline variants. Every model in
the pipeline was trained on train.parquet, and its spectral library is train.parquet, so an honest holdout needs
structures that are not in train. ExtLib holds 151k structures (GNPS + MassBank + MoNA, mostly Orbitrap), 145k of
them absent from train (by inchikey14).

Output (in OUT):
  test.parquet            same schema as the competition's test.parquet; collision energy unknown (as GNPS rows in
                          train), base_peak_intensity missing, the library's own instrument string
  sample_submission.csv   molecule_id, smiles placeholder
  answers.csv             molecule_id, smiles, inchikey14 under the metric identity
                          (RemoveStereochemistry -> TautomerEnumerator.Canonicalize -> InChIKey[:14])

Usage: python holdout/build.py EXTLIB_DIR OUT [--n 400] [--seed 0]
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
TEST_ADDUCTS = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']
NEG_SHARE = 0.23            # enveda-180 spectra in negative mode
MAX_SPECTRA = 4             # test molecules carry 1-9 spectra, median 3
MZ_RANGE = (235.0, 1000.0)  # enveda-180 precursor range
PREC_PPM = 10.0             # precursor must match structure + adduct (drops mixtures, wrong adducts, nominal-mass rows)
ADDUCT_DELTA = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
                '[M+K]+': 38.963158, '[M+Cl]-': 34.969402, '[M+CH2O2-H]-': 44.998201}
_TAUT = rdMolStandardize.TautomerEnumerator()


def metric_key(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14] or None


def neutral_mass(smiles):
    m = Chem.MolFromSmiles(smiles) if '.' not in smiles else None
    return ExactMolWt(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ext'); ap.add_argument('out')
    ap.add_argument('--n', type=int, default=400); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train', default='data/train.parquet'); ap.add_argument('--schema', default='data/test.parquet')
    a = ap.parse_args()
    ext, out = Path(a.ext), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    meta = pd.read_parquet(ext / 'ext_meta.parquet')
    mz = np.load(ext / 'ext_mz.npy', mmap_mode='r', allow_pickle=False)
    it = np.load(ext / 'ext_in.npy', mmap_mode='r', allow_pickle=False)
    assert len(meta) == mz.shape[0] == it.shape[0]
    meta['row'] = np.arange(len(meta))
    meta['n_peaks'] = (np.asarray(it) > 0).sum(1)
    train_k14 = set(pd.read_parquet(a.train, columns=['inchikey14']).inchikey14.astype(str))
    ok = (~meta.inchikey14.isin(train_k14) & meta.adduct.isin(TEST_ADDUCTS) & (meta.n_peaks >= 5)
          & meta.precursor_mz.between(*MZ_RANGE))
    meta = meta[ok].copy()
    meta['neg'] = meta.ionization_mode.str.lower().str.startswith('neg')
    print('eligible spectra', len(meta), 'structures', meta.inchikey14.nunique())

    # one ion mode per structure, as most test molecules; negative share as in enveda-180
    by_k = meta.groupby('inchikey14').neg.agg(['any', 'all'])
    neg_pool = by_k.index[by_k['any']].to_numpy()
    pos_pool = by_k.index[~by_k['all']].to_numpy()
    n_neg = int(round(a.n * NEG_SHARE))
    picked, rows = [], []
    for pool, neg, n in ((neg_pool, True, n_neg), (pos_pool, False, a.n - n_neg)):
        rng.shuffle(pool)
        for k in pool:
            if len([p for p in picked if p[1] == neg]) >= n:
                break
            if k in {p[0] for p in picked}:
                continue
            g = meta[(meta.inchikey14 == k) & (meta.neg == neg)]
            key = metric_key(g.normalized_smiles.iat[0])
            mass = neutral_mass(g.normalized_smiles.iat[0])
            if key is None or mass is None:
                continue
            want = mass + g.adduct.map(ADDUCT_DELTA)
            g = g[((g.precursor_mz - want).abs() / want * 1e6) <= PREC_PPM]
            if g.empty:
                continue
            picked.append((k, neg, key, g.normalized_smiles.iat[0]))
            take = g.sample(min(len(g), MAX_SPECTRA), random_state=int(rng.integers(1 << 31)))
            rows.append(take)
    assert len(picked) == a.n, len(picked)
    sel = pd.concat(rows)

    mids = {k: 'h_' + hashlib.md5(f'{a.seed}:{k}'.encode()).hexdigest()[:6] for k, *_ in picked}
    assert len(set(mids.values())) == len(mids)
    recs = []
    for r in sel.itertuples(index=False):
        n = int(r.n_peaks)
        m = np.asarray(mz[r.row, :n], dtype=np.float64); v = np.asarray(it[r.row, :n], dtype=np.float64)
        good = np.isfinite(m) & np.isfinite(v) & (m > 0) & (v > 0)
        m, v = m[good], v[good]
        # ExtLib stores sqrt intensities: squared, its quantiles match MassBank/MSnLib rows of train, and on 20 spectra
        # present in both it matches sqrt(train) (median |diff| 0.045) better than train itself (0.12)
        v = v ** 2
        o = np.argsort(m); m, v = m[o], v[o] / v.max()
        recs.append(dict(molecule_id=mids[r.inchikey14],
                         spectrum_id='hs_' + hashlib.md5(f'{a.seed}:{r.row}'.encode()).hexdigest()[:8],
                         ms2_mzs=m.tolist(), ms2_normalized_intensities=v.tolist(), base_peak_intensity=None,
                         adduct=r.adduct, ionization_mode='negative' if r.neg else 'positive',
                         instrument_type=r.instrument_type or 'unknown', precursor_mz=float(r.precursor_mz),
                         collision_energy_orig=None, collision_energy_ev=None, collision_energy_orig_units='unknown'))
    te = pd.DataFrame(recs).sort_values(['molecule_id', 'spectrum_id']).reset_index(drop=True)
    schema = pq.read_schema(a.schema).remove_metadata()
    pq.write_table(pa.Table.from_pandas(te, schema=schema, preserve_index=False), out / 'test.parquet')
    ids = sorted(te.molecule_id.unique())
    pd.DataFrame({'molecule_id': ids, 'smiles': 'CCO'}).to_csv(out / 'sample_submission.csv', index=False)
    ans = pd.DataFrame([dict(molecule_id=mids[k], smiles=s, inchikey14=key, ionization_mode='negative' if neg else 'positive')
                        for k, neg, key, s in picked]).sort_values('molecule_id')
    ans.to_csv(out / 'answers.csv', index=False)
    print('molecules', len(ids), 'spectra', len(te), 'negative molecules', int(ans.ionization_mode.eq('negative').sum()),
          'spectra per molecule', te.groupby('molecule_id').size().describe().round(2).to_dict())


if __name__ == '__main__':
    main()
