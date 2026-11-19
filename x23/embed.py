"""Append the X23 rank-1 consensus swap (x23/cell.py) as the last cell of a notebook that ends with the P5 tail cell.

Usage: python x23/embed.py SRC_DIR SLUG --mn 1.0 --mf 1.0 --lib 0.7
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('slug')
ap.add_argument('--mn', type=float, default=1.0); ap.add_argument('--mf', type=float, default=1.0)
ap.add_argument('--lib', type=float, default=0.7)
a = ap.parse_args()
cell = (HERE / 'cell.py').read_text()
for k, v in (('__MN__', a.mn), ('__MF__', a.mf), ('__LIB__', a.lib)):
    assert cell.count(k) == 1, k
    cell = cell.replace(k, repr(v))
compile(cell, 'x23', 'exec')
src = Path(a.src)
nb = json.loads((src / f'{src.name}.ipynb').read_text())
assert 'x21_p5tail.py' in ''.join(nb['cells'][-1]['source']), 'last cell must be the P5 tail loader'
nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
name = a.slug.split('/')[1]
out = Path('notebooks') / name; out.mkdir(parents=True, exist_ok=True)
(out / f'{name}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
meta = json.loads((src / 'kernel-metadata.json').read_text())
meta.update(id=a.slug, title=name.replace('-', ' '), code_file=f'{name}.ipynb')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print('kernel', out / f'{name}.ipynb', (out / f'{name}.ipynb').stat().st_size, 'bytes')
