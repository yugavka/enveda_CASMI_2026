"""Score holdout answer files: MRR@25 under the metric identity, plus top-1 and recall@25, with bootstrap CIs.

Usage:
  python holdout/score.py ANSWERS.csv FILE.csv [FILE.csv ...]        score each file
  python holdout/score.py ANSWERS.csv --stages KERNEL_OUTPUT_DIR      every stage file the notebook writes, in order
  add --vs FILE.csv to report each file's paired difference against FILE (bootstrap over molecules)
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
STAGES = ['submission_baseline0465.csv', 'variants/submission_V1.csv', 'variants/submission_V2.csv',
          'variants/submission_CUSTOM.csv', 'submission_control_V2.csv', 'submission_physical0472_control.csv',
          'submission_before_class3.csv', 'submission_before_exclusive.csv', 'submission_before_mass_lead.csv',
          'submission.csv']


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


def ranks(answers, path):
    sub = pd.read_csv(path, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    out = {}
    for mid, truth in answers.items():
        r = 0
        for i, s in enumerate(str(sub.get(mid, '')).split(';')[:25], 1):
            if s and key(s) == truth:
                r = i
                break
        out[mid] = r
    return pd.Series(out)


def summary(r, n_boot=2000, seed=0):
    rr = np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)
    rng = np.random.default_rng(seed)
    boot = rr[rng.integers(0, len(rr), (n_boot, len(rr)))].mean(1)
    return dict(mrr=rr.mean(), lo=np.quantile(boot, .025), hi=np.quantile(boot, .975), top1=(r == 1).mean(),
                recall25=(r > 0).mean(), n=len(rr))


def paired(r, base, n_boot=2000, seed=0):
    d = np.where(r > 0, 1.0 / np.maximum(r, 1), 0) - np.where(base > 0, 1.0 / np.maximum(base, 1), 0)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return d.mean(), np.quantile(boot, .025), np.quantile(boot, .975), int((d > 0).sum()), int((d < 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('answers'); ap.add_argument('files', nargs='*')
    ap.add_argument('--stages'); ap.add_argument('--vs')
    a = ap.parse_args()
    ans = pd.read_csv(a.answers, dtype=str).set_index('molecule_id').inchikey14
    files = [Path(f) for f in a.files]
    if a.stages:
        files += [Path(a.stages) / s for s in STAGES if (Path(a.stages) / s).is_file()]
        files += sorted(Path(a.stages).glob('stage_*.csv'))   # holdout kernels snapshot every cell
    base = ranks(ans, a.vs) if a.vs else None
    for f in files:
        r = ranks(ans, f)
        s = summary(r.to_numpy())
        line = (f"{str(f)[-60:]:60s} MRR {s['mrr']:.4f} [{s['lo']:.4f}, {s['hi']:.4f}]  top1 {s['top1']:.3f}  "
                f"recall@25 {s['recall25']:.3f}")
        if base is not None:
            d, lo, hi, up, down = paired(r.reindex(base.index).to_numpy(), base.to_numpy())
            line += f"  vs base {d:+.4f} [{lo:+.4f}, {hi:+.4f}] ({up} up / {down} down)"
        print(line)


if __name__ == '__main__':
    main()
