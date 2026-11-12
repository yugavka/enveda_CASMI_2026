"""Turn the submission notebook into a holdout kernel: same code, test data from borisbezmenov/casmi26-holdout-extlib.

The notebook and the pinned 0.465 pipeline both switch to a full run when test.parquet differs from the visible
placeholder (spectrum-id signature), so the holdout runs every stage. Three patches point them at the holdout:
  * notebook session cell: build /kaggle/working/hold_comp (holdout test.parquet and sample_submission.csv, the
    competition's train.parquet linked) and export CASMI_DATA_DIR before COMP is resolved;
  * pinned pipeline: locate_data_dir() and COMP honour CASMI_DATA_DIR, the preflight accepts it;
  * the pinned pipeline's SHA-256 in the notebook is replaced by the patched one.
The output is an experiment kernel, never a submission.

Usage: python holdout/make_kernel.py NOTEBOOK.ipynb KERNEL_METADATA.json OUTDIR SLUG [--set NAME=VALUE ...] [--no-extlib-overlay]
                                      [--train-holdout]
  --set replaces a top-level assignment in the configuration cell (e.g. --set "EXCLUSIVE=False").
  --train-holdout uses borisbezmenov/casmi26-trainhold (holdout/build_train.py): test spectra are enveda-180 timsTOF
  spectra of structures in the scorers' validation split; the kernel writes train.parquet without those structures
  and redirects every final_model.pt load to the matching best_validation_model.pt (the v80 one ships in the dataset).
"""
import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

HOLD_SLUG = 'borisbezmenov/casmi26-holdout-extlib'
TRAIN_HOLD_SLUG = 'borisbezmenov/casmi26-trainhold'
REDIRECT = '''import os, sys
def _th_map(f):
    p = os.fspath(f)
    if not p.endswith('final_model.pt'):
        return f
    d = os.path.dirname(p)
    alt = os.path.join(d, 'best_validation_model.pt')
    if not os.path.isfile(alt):
        alt = os.environ.get('TH_V80_BESTVAL', '')
    if alt and os.path.isfile(alt):
        print('[trainhold] torch.load', p, '->', alt, file=sys.stderr, flush=True)
        return alt
    print('[trainhold] torch.load NOT redirected', p, file=sys.stderr, flush=True)
    return f
def _th_wrap(torch):
    if getattr(torch.load, '_th', False):
        return
    orig = torch.load
    def load(f, *a, **k):
        if isinstance(f, (str, os.PathLike)):
            f = _th_map(f)
        return orig(f, *a, **k)
    load._th = True
    torch.load = load
if 'torch' in sys.modules:
    _th_wrap(sys.modules['torch'])
else:
    import importlib.abc, importlib.machinery
    class _THFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != 'torch':
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module
            def exec_module(m):
                run(m)
                _th_wrap(m)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, _THFinder())
'''
TRAIN_SESSION_PATCH = '''# TRAIN-HOLDOUT KERNEL: enveda-180 validation-split spectra as test, train.parquet without those structures,
# final_model.pt loads redirected to best_validation_model.pt (in this process and in every child python)
_hold = sorted(p for p in INPUT.rglob('test.parquet') if 'trainhold' in str(p))
assert _hold, 'attach borisbezmenov/casmi26-trainhold'
_real = next(p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',
                         INPUT / 'enveda-CASMI26-molecule-id-mass-spectra') if (p / 'train.parquet').is_file())
HOLD_COMP = Path('/tmp/hold_comp')   # filtered train (3 GB) stays out of the output
HOLD_COMP.mkdir(parents=True, exist_ok=True)
for _n in ('test.parquet', 'sample_submission.csv'):
    shutil.copyfile(_hold[0].parent / _n, HOLD_COMP / _n)
if not (HOLD_COMP / 'train.parquet').exists():
    import pyarrow.parquet as _pq, pyarrow.compute as _pc, pyarrow as _pa
    _drop = _pa.array(sorted(set((_hold[0].parent / 'holdout_keys.txt').read_text().split())))
    _src = _pq.ParquetFile(_real / 'train.parquet')
    _w, _kept, _gone = None, 0, 0
    for _rg in range(_src.num_row_groups):
        _t = _src.read_row_group(_rg)
        _m = _pc.invert(_pc.is_in(_t['inchikey14'], value_set=_drop))
        _f = _t.filter(_m)
        _kept += _f.num_rows; _gone += _t.num_rows - _f.num_rows
        if _w is None:
            _w = _pq.ParquetWriter(HOLD_COMP / 'train.parquet', _t.schema)
        _w.write_table(_f)
        del _t, _f
    _w.close()
    print('TRAINHOLD train.parquet kept', _kept, 'dropped', _gone)
_v80 = sorted(INPUT.rglob('v80_bestval/best_validation_model.pt'))
assert _v80, 'v80 best_validation_model.pt missing from casmi26-trainhold'
os.environ['TH_V80_BESTVAL'] = str(_v80[0])
_th_src = ROOT / 'th_redirect.py'
_th_src.write_text(TH_REDIRECT)
import site as _site
for _sp in _site.getsitepackages():
    try:
        Path(_sp, 'zz_th_redirect.pth').write_text(f'import sys; sys.path.insert(0, {str(ROOT)!r}); import th_redirect\\n')
        print('TRAINHOLD redirect hook in', _sp)
        break
    except OSError:
        continue
else:
    raise AssertionError('no writable site-packages for the redirect hook')
exec(compile(TH_REDIRECT, str(_th_src), 'exec'))
os.environ['CASMI_DATA_DIR'] = str(HOLD_COMP)
print('TRAINHOLD data dir', HOLD_COMP, 'from', _hold[0].parent)
'''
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
    ap.add_argument('--train-holdout', action='store_true')
    ap.add_argument('--no-extlib-overlay', action='store_true',
                    help='skip the external-library rank-1 overlay (it would look up the holdout answers in ExtLib)')
    a = ap.parse_args()
    nb = json.loads(Path(a.notebook).read_text())
    cells = nb['cells']
    src = lambda i: ''.join(cells[i]['source'])
    put = lambda i, s: cells[i].__setitem__('source', s.splitlines(keepends=True))

    cfg = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code' and 'Configuration' in src(i)[:200])
    s = src(cfg)
    for item in a.set:
        name, value = item.split('=', 1)
        s, n = re.subn(rf'^{re.escape(name)} = .*$', f'{name} = {value}   # holdout override', s, count=1, flags=re.M)
        assert n == 1, item
    put(cfg, s)

    if a.no_extlib_overlay:
        call = '\n    _apex_extlib_overlay()\n'
        ov = [i for i, c in enumerate(cells) if call in src(i)]
        assert len(ov) == 1, ov
        put(ov[0], src(ov[0]).replace(call, "\n    print('[apex-extlib] HOLDOUT: overlay off (ExtLib holds the answers)')\n"))

    ses = next(i for i, c in enumerate(cells) if SESSION_ANCHOR in src(i))
    patch = (f'TH_REDIRECT = {REDIRECT!r}\n' + TRAIN_SESSION_PATCH) if a.train_holdout else SESSION_PATCH
    s = replace_once(src(ses), SESSION_ANCHOR, patch + SESSION_ANCHOR, 'session anchor')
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
    raw2 = json.dumps(frozen, separators=(',', ':')).encode()   # compact, as the pinned original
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

    # Kaggle rejects notebooks much over 1 MB: drop markdown and figure-only cells, repair mojibake rules
    keep = []
    for i, c in enumerate(cells):
        t = src(i)
        if c['cell_type'] == 'markdown' or t.startswith('# What each layer did in this run'):
            continue
        t = re.sub('─{4,}', '──', t.replace('в”Ђ', '─'))   # rules of box chars cost 3 bytes each
        c['source'] = t.splitlines(keepends=True)
        keep.append(c)
    nb['cells'] = keep

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = a.slug.split('/')[1]
    (out / f'{name}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
    meta = json.loads(Path(a.metadata).read_text())
    meta.update(id=a.slug, title=name.replace('-', ' '), code_file=f'{name}.ipynb')
    meta.pop('id_no', None)
    meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + [TRAIN_HOLD_SLUG if a.train_holdout else HOLD_SLUG]))
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print('holdout kernel', out, 'pipeline sha', sha2[:12], 'overrides', a.set)


if __name__ == '__main__':
    main()
