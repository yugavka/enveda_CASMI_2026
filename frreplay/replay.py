# FR replay: score every candidate of holdout lists with the X21/X24 FR model; dump per-candidate scores.
import glob, json, os, subprocess, sys, time, traceback
from pathlib import Path
try:
    import rdkit  # noqa
except ImportError:
    tag = f'cp{sys.version_info[0]}{sys.version_info[1]}'
    whl = sorted(glob.glob(f'/kaggle/input/**/rdkit*{tag}*.whl', recursive=True))
    print('wheels', whl[:3], flush=True)
    if whl:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', whl[0]], check=True)
    else:
        dirs = sorted(glob.glob('/kaggle/input/**/rdkit/__init__.py', recursive=True))
        print('rdkit dirs', dirs[:5], flush=True)
        sys.path.insert(0, os.path.dirname(os.path.dirname(dirs[0])))
    import rdkit
print('rdkit', rdkit.__version__, flush=True)
import pandas as pd

INPUT = Path('/kaggle/input'); ROOT = Path('/kaggle/working/frwork'); ROOT.mkdir(parents=True, exist_ok=True)
src = next(Path(p) for p in glob.glob('/kaggle/input/**/x21_fr325.py', recursive=True))
print('fr cell', src, flush=True)
(ROOT / 'submission.csv').write_text('molecule_id,smiles\nm0,C;CC;CCC;CCCC\n')
PIPELINE_DONE = False
_f3_audit = {}
g = globals()
exec(compile(src.read_text(), str(src), 'exec'), g)
print('loaded', _f3_audit.get('model'), _f3_audit.get('selftest'), flush=True)
import torch
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
try:
    for n in _f3_nets: n.to(dev)
except Exception:
    dev = 'cpu'
print('device', dev, flush=True)

def find(name, must):
    c = [p for p in glob.glob(f'/kaggle/input/**/{name}', recursive=True) if must in p]
    print(name, must, c[:3], flush=True)
    return Path(c[0])

jobs = []
for tag, kslug in (('hx22', 'holdout-x22'), ('tx5', 'trainhold-x5')):
    try:
        test = find('test.parquet', kslug)
        lists = {}
        for fn in (['stage_17.csv', 'submission.csv'] if tag == 'hx22' else ['submission.csv', 'submission_before_mass_lead.csv']):
            try:
                df = pd.read_csv(find(fn, kslug), dtype=str, keep_default_na=False)
                for m, s in zip(df.molecule_id, df.smiles):
                    lists.setdefault(m, [])
                    for x in s.split(';'):
                        if x and x not in lists[m]:
                            lists[m].append(x)
            except Exception:
                traceback.print_exc()
        jobs.append((tag, test, lists))
    except Exception:
        traceback.print_exc()

rows = []
for tag, test, lists in jobs:
    t = pd.read_parquet(test, columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode', 'precursor_mz'])
    specs = _f3_spectra(t)
    t0 = time.time(); err = 0
    for i, (m, lst) in enumerate(lists.items()):
        try:
            per, npk, e = _f3_score_list(_f3_ff, _f3_nets, specs.get(m), lst, dev)
            for j, s in enumerate(lst):
                rows.append((tag, m, s, npk, *[float(p[j]) for p in per]))
        except Exception:
            err += 1
            if err < 3: traceback.print_exc()
        if i % 100 == 0: print(tag, i, len(lists), round(time.time() - t0), flush=True)
    print(tag, 'done', len(lists), 'errors', err, round(time.time() - t0), flush=True)
nm = max(len(r) for r in rows) - 4
out = pd.DataFrame(rows, columns=['set', 'molecule_id', 'smiles', 'npk'] + [f'fr{k}' for k in range(nm)])
out.to_parquet('/kaggle/working/fr_scores.parquet', index=False)
print('wrote', out.shape, flush=True)
