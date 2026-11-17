"""Append the rank-2 hedge cell (hedge/cell.py) as the last code cell of a notebook and write kernel metadata.

Usage: python hedge/embed.py NOTEBOOK METADATA OUTDIR SLUG
"""
import json
import sys
from pathlib import Path

nb_path, meta_path, outdir, slug = sys.argv[1:5]
nb = json.loads(Path(nb_path).read_text())
src = (Path(__file__).parent / 'cell.py').read_text()
assert not any('_rank2_hedge' in ''.join(c['source']) for c in nb['cells']), 'hedge already present'
nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                        source=src.splitlines(keepends=True)))
out = Path(outdir)
out.mkdir(parents=True, exist_ok=True)
(out / f'{slug}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1))
meta = json.loads(Path(meta_path).read_text())
meta.update(id=f'borisbezmenov/{slug}', title=slug.replace('-', ' '), code_file=f'{slug}.ipynb')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print(out / f'{slug}.ipynb', (out / f'{slug}.ipynb').stat().st_size, 'bytes')
