"""Kaggle kernel: train our own copy of Saner Turhaner's spectrum-candidate model as the second ensemble scorer.

Runs the public training code that ships with the dataset sanpier/casmi-spectrum-model-v1 (prepare.py, train.py,
model.py, features.py; Apache-2.0) on the competition train.parquet only, with our seed and schedule. The output folder
holds final_model.pt next to config_used.json, which is what the main notebook's _swap_to_ours looks for. It replaces
bgunshui's casmi26-scorer-train-public, whose source is no longer public.

Schedule: SCHEDULE below; 'base' repeats the published 16 x 500 steps, 'long' runs 32 x 1000.
"""
import glob
import json
import shutil
import sys
import time
from pathlib import Path

SCHEDULE = 'long'
SCHEDULES = {
    'base': dict(seed=20261104, epochs=16, steps_per_epoch=500, patience=4, holdout_hours=3.0, refit_hours=3.0),
    'long': dict(seed=20261105, epochs=32, steps_per_epoch=1000, patience=5, holdout_hours=4.5, refit_hours=4.5),
}

t0 = time.time()
# The Kaggle image has no RDKit and the kernel runs offline: install the scorer's version from metric's wheel dataset
import subprocess  # noqa: E402
_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
_wheel = sorted(glob.glob(f'/kaggle/input/**/rdkit-2026.3.3-{_tag}-{_tag}-*.whl', recursive=True))
assert _wheel, f'attach metric/rdkit-2026-3-3-wheel ({_tag} wheel not found)'
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', _wheel[0]], check=True)
kit =Path(sorted(glob.glob('/kaggle/input/**/casmi_spectrum_model_v1/train.py', recursive=True))[0]).parent
train = sorted(glob.glob('/kaggle/input/**/enveda-CASMI26-molecule-id-mass-spectra/train.parquet', recursive=True))[0]
code = Path('/kaggle/working/scorer_code')
code.mkdir(parents=True, exist_ok=True)
for name in ('prepare.py', 'train.py', 'model.py', 'features.py', 'inference.py', 'config.json'):
    shutil.copy2(kit / name, code / name)
sys.path.insert(0, str(code))

cfg = json.loads((kit / 'config.json').read_text())
cfg.update(SCHEDULES[SCHEDULE])
out = Path('/kaggle/working/scorer_ours')
cfg.update(output=str(out), work='/kaggle/working/scorer_cache', train_path=train, external_paths=[])
out.mkdir(parents=True, exist_ok=True)
print('KIT', kit, '| TRAIN', train, '| SCHEDULE', SCHEDULE, json.dumps(SCHEDULES[SCHEDULE]), flush=True)

import prepare  # noqa: E402
import train as trainer  # noqa: E402

# train.parquet names its structure column normalized_smiles, which prepare.py's aliases do not list
prepare.ALIASES['smiles'] = prepare.ALIASES['smiles'] + ['normalized_smiles']
prepare.prepare(cfg)
print(f'prepared in {time.time() - t0:.0f}s', flush=True)
result = trainer.run(cfg)
for name in ('model.py', 'features.py', 'inference.py', 'config.json'):
    shutil.copy2(code / name, out / name)
(out / 'config_used.json').write_text(json.dumps(cfg, indent=2))
shutil.rmtree(cfg['work'], ignore_errors=True)
print('RESULT', json.dumps(result), f'| total {time.time() - t0:.0f}s', flush=True)
