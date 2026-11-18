"""Build X21 from X15: N-1c cell -> D-L1 network (fallback: our plain N-1c), then FR 3-25 and P5 tail after the overlay.

The three layers are taeyangg4's public cells, read at run time from borisbezmenov/casmi26-x21-layers (x21/ds).
Usage: python x21/embed.py NOTEBOOK METADATA OUTDIR SLUG
"""
import argparse
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).parent

LOADER = '''def _x21_src(name):
    import glob
    hits = sorted(glob.glob('/kaggle/input/**/' + name, recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(name + ' (dataset borisbezmenov/casmi26-x21-layers)')
    return open(hits[0], encoding='utf-8').read()
'''


def cell(text):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=text.splitlines(keepends=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook'); ap.add_argument('metadata'); ap.add_argument('out'); ap.add_argument('slug')
    a = ap.parse_args()
    nb = json.loads(Path(a.notebook).read_text())
    cells = nb['cells']
    src = lambda c: ''.join(c['source'])
    i14 = [i for i, c in enumerate(cells) if src(c).lstrip().startswith('# ===== N-1c')]
    assert len(i14) == 1, i14
    n1c = src(cells[i14[0]])
    assert (HERE / 'n1c_fallback.py').read_text() == n1c, 'N-1c cell differs from x21/n1c_fallback.py'
    net = ('# ===== X21: N-1c D-L1 network (taeyangg4, public 0.495; base N-1c analyticaobscura) from casmi26-x21-layers.\n'
           '# If it does not apply (fast commit, error, time or memory guard), our plain N-1c below runs instead. =====\n'
           + LOADER +
           "try:\n"
           "    _NNET_NOTEBOOK = True\n"
           "    exec(compile(_x21_src('x21_nnet_dl1.py'), 'x21_nnet_dl1', 'exec'), globals())\n"
           "    _x21_dl1 = str(globals().get('_nnet_audit', {}).get('status'))\n"
           "except Exception as _x21_e:\n"
           "    _x21_dl1 = 'load failed: ' + repr(_x21_e)[:300]\n"
           "print('[x21] D-L1 status:', _x21_dl1, flush=True)\n"
           "if _x21_dl1 != 'applied':\n"
           + textwrap.indent(n1c, '    ', lambda l: True))
    compile(net, 'net', 'exec')
    cells[i14[0]] = cell(net)
    assert src(cells[-1]).lstrip().startswith('# ===== 0.500 APEX OVERLAY'), 'overlay must be the last cell'
    for name, label in (('x21_fr325.py', 'FR 3-25 learned fragment re-ranker, ranks 1-2 locked'),
                        ('x21_p5tail.py', 'P5 tail, new Engine 1 candidates on ranks 3-25')):
        c = (f'# ===== X21: {label} (taeyangg4, public 0.495), read from casmi26-x21-layers. Fails closed. =====\n'
             f"try:\n    exec(compile(_x21_src('{name}'), '{name[:-3]}', 'exec'), globals())\n"
             f"except Exception as _x21_e:\n    import traceback; traceback.print_exc(); print('[x21] {name} FAILED, file unchanged', flush=True)\n")
        compile(c, name, 'exec')
        cells.append(cell(c))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = a.slug.split('/')[1]
    (out / f'{name}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
    meta = json.loads(Path(a.metadata).read_text())
    meta.update(id=a.slug, title=name.replace('-', ' '), code_file=f'{name}.ipynb')
    meta.pop('id_no', None)
    for d in ('borisbezmenov/casmi26-x21-layers', 'taeyangg4/casmi26-fr3to25-clean'):
        if d not in meta['dataset_sources']:
            meta['dataset_sources'].append(d)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print('kernel', out / f'{name}.ipynb', (out / f'{name}.ipynb').stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
