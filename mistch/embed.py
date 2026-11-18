"""Insert the MIST channel (mistch/cell.py) into a submission notebook before its class-3 cell (after N-1c),
attach borisbezmenov/casmi26-mist and write kernel metadata.

Usage: python mistch/embed.py NOTEBOOK METADATA OUTDIR SLUG --w 0.5 [--ckpts mist_msg_aug.ckpt mist_canopus_aug.ckpt]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook'); ap.add_argument('metadata'); ap.add_argument('out'); ap.add_argument('slug')
    ap.add_argument('--w', type=float, required=True)
    ap.add_argument('--ckpts', nargs='+', default=['mist_msg_aug.ckpt', 'mist_canopus_aug.ckpt'])
    a = ap.parse_args()
    cell = (HERE / 'cell.py').read_text()
    for k in ('__W__', '__CKPTLIST__', '__CKPTS__'):
        assert cell.count(k) == 1, k
    cell = (cell.replace('__W__', repr(a.w)).replace('__CKPTLIST__', repr(tuple(a.ckpts)))
            .replace('__CKPTS__', ' + '.join(c.replace('mist_', '').replace('.ckpt', '') for c in a.ckpts)))
    compile(cell, 'mist', 'exec')
    nb = json.loads(Path(a.notebook).read_text())
    cells = nb['cells']
    src = lambda c: ''.join(c['source'])
    assert not any('_mist_channel' in src(c) for c in cells)
    idx = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).lstrip().startswith('# ── X5: our class-3')]
    assert len(idx) == 1, idx
    assert '_n1c' in src(cells[idx[0] - 1]), 'expected the N-1c cell right before class-3'
    cells.insert(idx[0], dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                              source=cell.splitlines(keepends=True)))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = a.slug.split('/')[1]
    (out / f'{name}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
    meta = json.loads(Path(a.metadata).read_text())
    meta.update(id=a.slug, title=name.replace('-', ' '), code_file=f'{name}.ipynb')
    meta.pop('id_no', None)
    if 'borisbezmenov/casmi26-mist' not in meta['dataset_sources']:
        meta['dataset_sources'].append('borisbezmenov/casmi26-mist')
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print('kernel', out / f'{name}.ipynb', (out / f'{name}.ipynb').stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
