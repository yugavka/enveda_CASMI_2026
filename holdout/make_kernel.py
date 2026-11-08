"""Turn the submission notebook into a holdout kernel: same code, test data from borisbezmenov/casmi26-holdout-extlib.

The notebook and the pinned 0.465 pipeline both switch to a full run when test.parquet differs from the visible
placeholder (spectrum-id signature), so the holdout runs every stage. Three patches point them at the holdout:
  * notebook session cell: build /kaggle/working/hold_comp (holdout test.parquet and sample_submission.csv, the
    competition's train.parquet linked) and export CASMI_DATA_DIR before COMP is resolved;
  * pinned pipeline: locate_data_dir() and COMP honour CASMI_DATA_DIR, the preflight accepts it;
  * the pinned pipeline's SHA-256 in the notebook is replaced by the patched one.
The output is an experiment kernel, never a submission.

Usage: python holdout/make_kernel.py NOTEBOOK.ipynb KERNEL_METADATA.json OUTDIR SLUG [--set NAME=VALUE ...]
  --set replaces a top-level assignment in the configuration cell (e.g. --set "EXCLUSIVE=False").
"""
import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

HOLD_SLUG = 'borisbezmenov/casmi26-holdout-extlib'
SESSION_ANCHOR = "# Run mode: the commit run sees the visible format example; the scoring rerun sees the hidden test.\n"
SESSION_PATCH = '''# HOLDOUT KERNEL: test data from the ExtLib holdout dataset, train.parquet from the competition
_hold = sorted(p for p in INPUT.rglob('test.parquet') if 'holdout' in str(p))
assert _hold, 'attach borisbezmenov/casmi26-holdout-extlib'
_real = next(p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',
                         INPUT / 'enveda-CASMI26-molecule-id-mass-spectra') if (p / 'train.parquet').is_file())
HOLD_COMP = ROOT / 'hold_comp'
HOLD_COMP.mkdir(exist_ok=True)
for _n in ('test.parquet', 'sample_submission.csv'):
    shutil.copyfile(_hold[0].parent / _n, HOLD_COMP / _n)
if not (HOLD_COMP / 'train.parquet').exists():
    (HOLD_COMP / 'train.parquet').symlink_to(_real / 'train.parquet')
os.environ['CASMI_DATA_DIR'] = str(HOLD_COMP)
print('HOLDOUT data dir', HOLD_COMP, 'from', _hold[0].parent)
'''
COMP_OLD = "COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',"
COMP_NEW = "COMP = next((p for p in (HOLD_COMP, INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',"
FROZEN_PATCHES = [
    (4, 'candidates = [\n',
     'candidates = ([Path(os.environ["CASMI_DATA_DIR"])] if os.environ.get("CASMI_DATA_DIR") else []) + [\n'),
    (26, "COMP = os.path.dirname(find('test.parquet'))",
     "COMP = os.environ.get('CASMI_DATA_DIR') or os.path.dirname(find('test.parquet'))"),
    (28, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}",
     "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'} or os.environ.get('CASMI_DATA_DIR')"),
]


def replace_once(text, old, new, what):
    assert text.count(old) == 1, (what, text.count(old))
    return text.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook'); ap.add_argument('metadata'); ap.add_argument('out'); ap.add_argument('slug')
    ap.add_argument('--set', action='append', default=[])
    a = ap.parse_args()
    nb = json.loads(Path(a.notebook).read_text())
    cells = nb['cells']
    src = lambda i: ''.join(cells[i]['source'])
    put = lambda i, s: cells[i].__setitem__('source', s.splitlines(keepends=True))

    cfg = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(i).startswith('# ── Configuration'))
    s = src(cfg)
    for item in a.set:
        name, value = item.split('=', 1)
        s, n = re.subn(rf'^{re.escape(name)} = .*$', f'{name} = {value}   # holdout override', s, count=1, flags=re.M)
        assert n == 1, item
    put(cfg, s)

    ses = next(i for i, c in enumerate(cells) if SESSION_ANCHOR in src(i))
    s = replace_once(src(ses), SESSION_ANCHOR, SESSION_PATCH + SESSION_ANCHOR, 'session anchor')
    put(ses, replace_once(s, COMP_OLD, COMP_NEW, 'COMP'))

    pin = next(i for i, c in enumerate(cells) if 'FROZEN_B64 = ' in src(i))
    s = src(pin)
    b64 = re.search(r"FROZEN_B64 = '([^']+)'", s).group(1)
    sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", s).group(1)
    raw = base64.b64decode(b64)
    assert hashlib.sha256(raw).hexdigest() == sha
    frozen = json.loads(raw)
    for i, old, new in FROZEN_PATCHES:
        frozen['cells'][i]['source'] = replace_once(''.join(frozen['cells'][i]['source']), old, new,
                                                    f'frozen {i}').splitlines(keepends=True)
    raw2 = json.dumps(frozen).encode()
    sha2 = hashlib.sha256(raw2).hexdigest()
    s = s.replace(b64, base64.b64encode(raw2).decode()).replace(sha, sha2)
    put(pin, s)
    # other cells may assert the pinned hash (receipts); point them at the patched one too
    for i, c in enumerate(cells):
        if sha in src(i):
            put(i, src(i).replace(sha, sha2))

    # snapshot submission.csv after every code cell, so each stage can be scored and the final layer replayed
    snap = ("\ntry:\n    if (ROOT / 'submission.csv').is_file():\n"
            "        shutil.copyfile(ROOT / 'submission.csv', ROOT / 'stage_{:02d}.csv')\nexcept Exception:\n    pass\n")
    for i, c in enumerate(cells):
        if i > ses and c['cell_type'] == 'code' and len(src(i)) < 200000:
            put(i, src(i) + snap.format(i))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = a.slug.split('/')[1]
    (out / f'{name}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
    meta = json.loads(Path(a.metadata).read_text())
    meta.update(id=a.slug, title=name.replace('-', ' '), code_file=f'{name}.ipynb')
    meta.pop('id_no', None)
    meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + [HOLD_SLUG]))
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print('holdout kernel', out, 'pipeline sha', sha2[:12], 'overrides', a.set)


if __name__ == '__main__':
    main()
