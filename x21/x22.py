"""X22 = X21 with the ExtLib overlay on taeyangg4/casmi26-extlib-gnps-full (per-row provenance) instead of
takumuhata/casmi26-extlib, dropping rows whose source_library mentions NIST (GNPS-NIST14-MATCHES).

Usage: python x21/x22.py   (reads notebooks/casmi26-x21-dl1-fr-p5, writes notebooks/casmi26-x22-extprov)
"""
import json
from pathlib import Path

SRC = Path('notebooks/casmi26-x21-dl1-fr-p5')
OUT = Path('notebooks/casmi26-x22-extprov')
SLUG = 'borisbezmenov/casmi26-x22-extprov'
OLD = "            mass_df = pd.read_parquet(mass_hits[0]) if mass_hits else None\n"
NEW = OLD + (
    "            if 'source_library' in meta_df.columns:   # X22: provenance library, NIST-annotated rows dropped\n"
    "                _nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False)\n"
    "                print(f'[apex-extlib] X22: dropping {int(_nist.sum())} NIST-annotated rows of {len(meta_df)}')\n"
    "                meta_df = meta_df[~_nist]\n")

nb = json.loads((SRC / f'{SRC.name}.ipynb').read_text())
cells = [c for c in nb['cells'] if '_apex_extlib_overlay' in ''.join(c['source'])]
assert len(cells) == 1
s = ''.join(cells[0]['source'])
assert s.count(OLD) == 1
s = s.replace(OLD, NEW)
compile(s, 'overlay', 'exec')
cells[0]['source'] = s.splitlines(keepends=True)
OUT.mkdir(parents=True, exist_ok=True)
name = SLUG.split('/')[1]
(OUT / f'{name}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
meta = json.loads((SRC / 'kernel-metadata.json').read_text())
meta.update(id=SLUG, title=name.replace('-', ' '), code_file=f'{name}.ipynb')
ds = meta['dataset_sources']
ds[ds.index('takumuhata/casmi26-extlib')] = 'taeyangg4/casmi26-extlib-gnps-full'
(OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print('kernel', OUT / f'{name}.ipynb', (OUT / f'{name}.ipynb').stat().st_size, 'bytes')
