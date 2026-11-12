"""Features for re-ordering the top K of the final answer list with the pipeline's own intermediate lists.

The notebook writes a submission-format file after each stage (baseline 0.465, public 0.466, variants V0-V4 and CUSTOM,
the V2 control, before mass rule / rr8 / class-3). A candidate's rank in each of them, how many of them put it first,
and its precursor mass error are known at test time, so the same features are built inside the kernel.

build(run_dir, test_parquet, k, final) -> DataFrame, one row per (molecule_id, candidate in the final top k).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
FINAL = 'submission.csv'
SOURCES = {
    'b465': 'submission_baseline0465.csv',
    'p466': 'submission_public0466.csv',
    'v0': 'variants/submission_V0.csv', 'v1': 'variants/submission_V1.csv', 'v2': 'variants/submission_V2.csv',
    'v3': 'variants/submission_V3.csv', 'v4': 'variants/submission_V4.csv', 'cus': 'variants/submission_CUSTOM.csv',
    'ctl': 'submission_control_V2.csv', 'e004': 'submission_e004_control.csv', 'e006': 'submission_e006_control.csv',
    'ref': 'submission_reference.csv',
    'vm': 'submission_before_mass_lead.csv', 'mass': 'submission_before_rr8.csv', 'pre3': 'submission_before_class3.csv',
}
ABSENT = 30
ADDUCT_DELTA = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
                '[M+K]+': 38.963158, '[M+Cl]-': 34.969402, '[M+CH2O2-H]-': 44.998201}


@lru_cache(maxsize=None)
def key(smiles):
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14] or None
    except Exception:
        return None


@lru_cache(maxsize=None)
def mass(smiles):
    m = Chem.MolFromSmiles(smiles)
    return ExactMolWt(m) if m is not None else np.nan


def lists(path):
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {r.molecule_id: [s for s in str(r.smiles).split(';')[:25] if s] for r in sub.itertuples(index=False)}


def neutral_masses(test_parquet):
    te = pd.read_parquet(test_parquet, columns=['molecule_id', 'adduct', 'precursor_mz', 'ionization_mode'])
    te['m'] = te.precursor_mz - te.adduct.map(ADDUCT_DELTA)
    g = te.groupby('molecule_id')
    return g.m.median(), g.ionization_mode.first().eq('negative').astype(int), g.size()


def build(run_dir, test_parquet, k=5, final=FINAL):
    run_dir = Path(run_dir)
    final = lists(run_dir / final)
    src = {n: lists(run_dir / f) for n, f in SOURCES.items() if (run_dir / f).is_file()}
    nm, neg, nspec = neutral_masses(test_parquet)
    rows = []
    for mid, cands in final.items():
        srank = {n: {key(s): i for i, s in reversed(list(enumerate(L.get(mid, []), 1)))} for n, L in src.items()}
        for r, smi in enumerate(cands[:k], 1):
            kk = key(smi)
            row = dict(molecule_id=mid, smiles=smi, k14=kk, r_final=r, neg=int(neg.get(mid, 0)),
                       nspec=int(nspec.get(mid, 1)), list_len=len(cands))
            ranks = []
            for n in SOURCES:
                v = srank[n].get(kk, ABSENT) if n in srank else np.nan
                row['r_' + n] = v
                if n in srank:
                    ranks.append(v)
            ranks = np.array(ranks, float)
            row['n_top1'] = int((ranks == 1).sum()); row['n_top3'] = int((ranks <= 3).sum())
            row['r_min'] = ranks.min(); row['r_mean'] = ranks.mean(); row['r_med'] = np.median(ranks)
            ppm = (mass(smi) - nm.get(mid, np.nan)) / nm.get(mid, np.nan) * 1e6
            row['ppm'] = ppm; row['abs_ppm'] = abs(ppm)
            rows.append(row)
    df = pd.DataFrame(rows)
    # relative to the current leader of the same molecule
    lead = df[df.r_final.eq(1)].set_index('molecule_id')
    for c in ('abs_ppm', 'n_top1', 'n_top3', 'r_mean', 'r_v2', 'r_b465', 'r_cus'):
        if c in df:
            df['d_' + c] = df[c] - df.molecule_id.map(lead[c])
    return df


def feature_columns(df):
    return [c for c in df.columns if c not in ('molecule_id', 'smiles', 'k14', 'label')]
