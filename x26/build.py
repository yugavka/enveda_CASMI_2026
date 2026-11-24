"""X26 = X24 with FR keep 1 (rank 1 locked, FR may reorder ranks 2-25), W given.
Usage: python x26/build.py SLUG W"""
import json, sys
from pathlib import Path
slug, W = sys.argv[1], float(sys.argv[2])
src = Path('notebooks/casmi26-x24-nop5'); dst = Path(f'notebooks/{slug}'); dst.mkdir(exist_ok=True)
nb = json.loads((src / 'casmi26-x24-nop5.ipynb').read_text())
i = len(nb['cells']) - 1
assert "_x21_src('x21_fr325.py')" in ''.join(nb['cells'][i]['source'])
CELL = f'''# ===== X26: FR rerank with rank 1 locked only (keep 1), W {W}
try:
    _x26_txt = _x21_src('x21_fr325.py')
    for _a, _b in [("_F3_W = float('3.0')", "_F3_W = float('{W}')"), ("_F3_KEEP = 2 ", "_F3_KEEP = 1 ")]:
        assert _x26_txt.count(_a) == 1, ('x26 patch anchor', _a)
        _x26_txt = _x26_txt.replace(_a, _b)
    exec(compile(_x26_txt, 'x26_fr', 'exec'), globals())
    print('[x26] FR keep', _F3_KEEP, 'W', _F3_W)
except Exception:
    import traceback; traceback.print_exc()
    print('[x26] FAILED before FR ran')
'''
nb['cells'][i]['source'] = CELL.splitlines(keepends=True)
(dst / f'{slug}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1))
m = json.loads((src / 'kernel-metadata.json').read_text())
m.update(id=f'borisbezmenov/{slug}', title=slug.replace('-', ' '), code_file=f'{slug}.ipynb', is_private=True); m.pop('id_no', None)
(dst / 'kernel-metadata.json').write_text(json.dumps(m, indent=2))
print(dst, (dst / f'{slug}.ipynb').stat().st_size)
