"""Insert the public N-1c test-set network rerank (n1c/cell.py) into a submission notebook, before its class-3 cell.

Usage: python n1c/embed.py NOTEBOOK METADATA OUTDIR SLUG --lam 0.35
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook'); ap.add_argument('metadata'); ap.add_argument('out'); ap.add_argument('slug')
    ap.add_argument('--lam', type=float, required=True)
    a = ap.parse_args()
    cell = (HERE / 'cell.py').read_text()
    assert cell.count('__LAM__') == 1
    cell = cell.replace('__LAM__', repr(a.lam))
    compile(cell, 'n1c', 'exec')
    nb = json.loads(Path(a.notebook).read_text())
    cells = nb['cells']
    src = lambda c: ''.join(c['source'])
    idx = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).lstrip().startswith('# ── X5: our class-3')]
    assert len(idx) == 1, idx
    cells.insert(idx[0], dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                              source=cell.splitlines(keepends=True)))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = a.slug.split('/')[1]
    (out / f'{name}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
    meta = json.loads(Path(a.metadata).read_text())
    meta.update(id=a.slug, title=name.replace('-', ' '), code_file=f'{name}.ipynb')
    meta.pop('id_no', None)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print('kernel', out / f'{name}.ipynb', (out / f'{name}.ipynb').stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
