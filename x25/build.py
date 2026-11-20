"""X25 = X24 with FR allowed to reorder rank 1 (keep 0, W 4) except library-confirmed or ExtLib-overlay leaders (keep 1).
Usage: python x25/build.py SLUG W LIBTAU"""
import json, sys
from pathlib import Path
slug, W, TAU = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
src = Path('notebooks/casmi26-x24-nop5'); dst = Path(f'notebooks/{slug}'); dst.mkdir(exist_ok=True)
nb = json.loads((src / 'casmi26-x24-nop5.ipynb').read_text())
i = len(nb['cells']) - 1
old = ''.join(nb['cells'][i]['source'])
assert "_x21_src('x21_fr325.py')" in old, old[:300]
CELL = f'''# ===== X25: FR rerank with rank 1 unlocked (W {W}); rank 1 kept for library-confirmed (>= {TAU}) and ExtLib-overlay leaders
try:
    _x25_txt = _x21_src('x21_fr325.py')
    _x25_rep = [
        ("_F3_W = float('3.0')", "_F3_W = float('{W}')"),
        ("        lst = raw[m].split(';')\\n        out[m] = raw[m]\\n",
         "        lst = raw[m].split(';')\\n        out[m] = raw[m]\\n        globals()['_F3_KEEP'] = _x25_keep(m)\\n"),
        ("        for _f3_m in _f3_ids:\\n            assert _f3_same(",
         "        globals()['_F3_KEEP'] = 0\\n        for _f3_m in _f3_ids:\\n            assert _f3_same("),
    ]
    for _a, _b in _x25_rep:
        assert _x25_txt.count(_a) == 1, ('x25 patch anchor', _a[:60])
        _x25_txt = _x25_txt.replace(_a, _b)
    _x25_lib, _x25_ovl, _x25_n = {{}}, set(), {{'keep1_lib': 0, 'keep1_overlay': 0, 'keep0': 0}}
    try:
        import pandas as _x25_pd
        _x25_nf = _x25_pd.read_parquet(ROOT / 'neural_candidate_features.parquet', columns=['molecule_id', 'library_max'])
        _x25_lib = {{str(k): float(v) for k, v in _x25_nf.groupby('molecule_id').library_max.max().fillna(0).items()}}
        _x25_a = _x25_pd.read_csv(ROOT / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False)
        _x25_b = _x25_pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _x25_a = dict(zip(_x25_a.molecule_id, _x25_a.smiles.str.split(';').str[0]))
        _x25_ovl = {{m for m, s in zip(_x25_b.molecule_id, _x25_b.smiles.str.split(';').str[0]) if m in _x25_a and _x25_a[m] != s}}
    except Exception as _x25_e:
        print('[x25] gate inputs missing -> rank 1 kept everywhere:', repr(_x25_e)[:200])
        _x25_lib = None
    def _x25_keep(m):
        if _x25_lib is None:
            return 2
        if _x25_lib.get(str(m), 0.0) >= {TAU}:
            _x25_n['keep1_lib'] += 1; return 1
        if str(m) in _x25_ovl:
            _x25_n['keep1_overlay'] += 1; return 1
        _x25_n['keep0'] += 1; return 0
    exec(compile(_x25_txt, 'x25_fr', 'exec'), globals())
    print('[x25]', {{'W': {W}, 'libtau': {TAU}, 'overlay_leaders': len(_x25_ovl), **_x25_n}})
except Exception:
    import traceback; traceback.print_exc()
    print('[x25] FAILED before FR ran')
'''
nb['cells'][i]['source'] = CELL.splitlines(keepends=True)
(dst / f'{slug}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1))
m = json.loads((src / 'kernel-metadata.json').read_text())
m.update(id=f'borisbezmenov/{slug}', title=slug.replace('-', ' '), code_file=f'{slug}.ipynb', is_private=True); m.pop('id_no', None)
(dst / 'kernel-metadata.json').write_text(json.dumps(m, indent=2))
print(dst, (dst / f'{slug}.ipynb').stat().st_size)
