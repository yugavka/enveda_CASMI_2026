"""Build a test-like holdout from train: enveda-180 timsTOF spectra of structures both neural scorers held out.

Both scorers of the pipeline (sanpier/casmi-spectrum-model-v1 and the v80 retrain, bgunshui/casmi26-scorer-v2-model)
ran the same training kit with seed 20261023, so they share one validation split (spectrum_split_manifest.parquet,
split == 'validation'), and each has a best_validation_model.pt that never saw those structures. The holdout kernel
(make_kernel.py --train-holdout) removes every train row of the picked structures before the pipeline reads
train.parquet and redirects final_model.pt loads to best_validation_model.pt. Other models of the pipeline (Engine 1
FPNet and rankers, rr8, class-3 library) were trained on all of train, so lists can still be more confident than on
the hidden test; compare the holdout MRR with the LB before trusting it.

Output (in OUT):
  test.parquet            competition test schema, 1-4 timsTOF spectra of one ion mode per molecule
  sample_submission.csv   molecule_id, smiles placeholder
  answers.csv             molecule_id, smiles, inchikey14 (metric identity), ionization_mode
  holdout_keys.txt        train inchikey14 values to drop from train.parquet (one per line)

Usage: python holdout/build_train.py MANIFEST OUT [--n 500] [--seed 0]
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from build import metric_key

TEST_ADDUCTS = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']
MAX_SPECTRA = 4
COLS = ['inchikey14', 'normalized_smiles', 'ingest_lib', 'instrument_type', 'ionization_mode', 'adduct', 'precursor_mz',
        'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'collision_energy_orig', 'collision_energy_ev',
        'collision_energy_orig_units']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest'); ap.add_argument('out')
    ap.add_argument('--n', type=int, default=500); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train', default='data/train.parquet'); ap.add_argument('--schema', default='data/test.parquet')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    man = pd.read_parquet(a.manifest, columns=['key', 'split'])
    val = set(man.loc[man.split.eq('validation'), 'key'].astype(str))
    tr = pq.read_table(a.train, columns=COLS, filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas()
    tr = tr[tr.inchikey14.isin(val) & tr.instrument_type.eq('timsTOF') & tr.adduct.isin(TEST_ADDUCTS)]
    print('enveda-180 validation spectra', len(tr), 'structures', tr.inchikey14.nunique())

    # the hidden test has one ion mode per molecule; pick the mode at random in proportion to the spectra
    keys = np.array(sorted(tr.inchikey14.unique()))
    rng.shuffle(keys)
    groups = dict(tuple(tr.groupby('inchikey14')))
    picked, rows = [], []
    for k in keys:
        if len(picked) >= a.n:
            break
        g = groups[k]
        mode = g.ionization_mode.iat[int(rng.integers(len(g)))]
        g = g[g.ionization_mode.eq(mode)]
        key = metric_key(g.normalized_smiles.iat[0])
        if key is None:
            continue
        picked.append((k, mode, key, g.normalized_smiles.iat[0]))
        rows.append(g.sample(min(len(g), MAX_SPECTRA), random_state=int(rng.integers(1 << 31))))
    assert len(picked) == a.n, len(picked)
    sel = pd.concat(rows)

    mids = {k: 't_' + hashlib.md5(f'{a.seed}:{k}'.encode()).hexdigest()[:6] for k, *_ in picked}
    assert len(set(mids.values())) == len(mids)
    sel['molecule_id'] = sel.inchikey14.map(mids)
    sel['spectrum_id'] = ['ts_' + hashlib.md5(f'{a.seed}:{i}'.encode()).hexdigest()[:8] for i in sel.index]
    schema = pq.read_schema(a.schema).remove_metadata()
    te = sel[schema.names].sort_values(['molecule_id', 'spectrum_id']).reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(te, schema=schema, preserve_index=False), out / 'test.parquet')
    ids = sorted(te.molecule_id.unique())
    pd.DataFrame({'molecule_id': ids, 'smiles': 'CCO'}).to_csv(out / 'sample_submission.csv', index=False)
    pd.DataFrame([dict(molecule_id=mids[k], smiles=s, inchikey14=key, ionization_mode=mode)
                  for k, mode, key, s in picked]).sort_values('molecule_id').to_csv(out / 'answers.csv', index=False)
    (out / 'holdout_keys.txt').write_text('\n'.join(sorted(mids)) + '\n')
    ans = pd.read_csv(out / 'answers.csv')
    print('molecules', len(ids), 'spectra', len(te), 'negative', int(ans.ionization_mode.eq('negative').sum()),
          'spectra per molecule', te.groupby('molecule_id').size().describe().round(2).to_dict(),
          'adducts', te.adduct.value_counts().to_dict())


if __name__ == '__main__':
    main()
