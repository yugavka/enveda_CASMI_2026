# ── H-A-111 s2c follow-up: FR 3-25 rerank, own weights (W = 3.0): learned fragment re-ranker on ranks 3-25 only, ranks 1-2 locked ──
# Appended after the parent's last cell by scripts/build_fr325_clean_v1.py (cell template fr3to25_cell_clean_v1.py 1.0.0).
# Same scoring as scripts/fr2to25_cell_v3.py 3.0.0 (the W 3.0 FR 2-25 kernel casmi26-487-fr2to25own-w300): FRNet fragment
# re-ranker (architecture model.py and features fragfeat.py of the public FR code, unchanged) with weight files trained by
# our own code (fr_train_clean_v1.py, shipped with the weights) on the competition train set (spectra and true structures;
# negatives also from public structure databases); every file is SHA-256 pinned. Features once per list, every model scores the same batch (one model: raw
# logits). The only change from the v3 cell: ranks 1 AND 2 are locked; per list the score is z-scored over the WHOLE list
# (ranks 1..n, as in v3) and ranks 3..n are re-ordered by key = -rank + W * z (stable, unscored -> z 0); no slot rule is
# needed because rank 3 is the best rank a moved candidate can reach. No candidate is added or dropped, and any problem
# keeps the parent's list: per molecule on a scoring error, for the whole file on a load/self-test/check failure. CPU
# fp32. In a fast commit (no pipeline answer) the cell only loads, self-tests and times a short dry run; submission.csv is
# left byte-identical. Names use the prefix _f3_ so the cell never collides with a FR 2-25 cell.
import csv as _f3_csv, glob as _f3_glob, hashlib as _f3_hashlib, importlib.util as _f3_ilu, json as _f3_json
import math as _f3_math, os as _f3_os, shutil as _f3_shutil, sys as _f3_sys, tempfile as _f3_tempfile, time as _f3_time
import traceback as _f3_tb
from collections import Counter as _F3_Counter
from pathlib import Path as _F3_Path
import numpy as _f3_np
import pandas as _f3_pd

_F3_VERSION = '1.0.0'
_F3_W = float('3.0')
_F3_MAX_W = max(1.0, _F3_W)     # W is used as given (H-A-111 s2c measured W above the author's 1.0 clamp locally)
_F3_KEEP = 2                    # parent ranks 1 and 2 never move
_F3_MIN_PEAKS = 3               # merged peaks needed before FR may reorder
_F3_MAX_CAND = 25
_F3_BUDGET_S = 2400.0           # scoring stops after this many seconds; later molecules keep the parent list
_F3_DATASET_SLUG = 'casmi26-fr3to25-clean'
_F3_PIN = {'fragfeat.py': '7b54023d89617fafebbd052e500dba30a7825d8e6893e8bf6567fe11ab7f8ecf',
           'model.py': 'b6276a285903181455df40bfe1215788f31f3ed6466066152efa68d2f21f596d'}
_F3_MODELS = (('fr_model.pt', '4888123625bfff8b56ee631b4048a402c5620ab5e7d403132de39814687443df'),)


def _f3_sha(path):
    h = _f3_hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _f3_find_assets(inp):
    """Folder under /kaggle/input holding the pinned code files and every pinned model file (our private dataset)."""
    inp = _F3_Path(inp)
    first = _F3_MODELS[0][0]
    fixed = [inp / 'datasets/taeyangg4' / _F3_DATASET_SLUG, inp / _F3_DATASET_SLUG]
    cands = [p for p in fixed if (p / first).is_file()]
    cands += sorted(_F3_Path(p).parent for p in _f3_glob.glob(str(inp / '**' / first), recursive=True))
    need = list(_F3_PIN.items()) + [tuple(x) for x in _F3_MODELS]
    for d in cands:
        if all((d / n).is_file() and _f3_sha(d / n) == s for n, s in need):
            return d
    raise FileNotFoundError('fr3to25: no input folder with the pinned fragfeat.py, model.py and model files')


def _f3_load(asset_dir, device='cpu'):
    """Import the pinned modules from a private temp copy (numba cache stays out of /kaggle/working) and load every
    pinned checkpoint with torch.load(weights_only=True)."""
    import torch
    code = _F3_Path(_f3_tempfile.mkdtemp(prefix='fr3to25_code_'))
    mods = {}
    for n in ('fragfeat.py', 'model.py'):
        _f3_shutil.copyfile(_F3_Path(asset_dir) / n, code / n)
        assert _f3_sha(code / n) == _F3_PIN[n], n
        name = 'fr3to25_' + n[:-3]
        spec = _f3_ilu.spec_from_file_location(name, code / n)
        m = _f3_ilu.module_from_spec(spec)
        _f3_sys.modules[name] = m
        spec.loader.exec_module(m)
        mods[n[:-3]] = m
    ff, md = mods['fragfeat'], mods['model']
    if not ff.HAVE_NUMBA:
        raise RuntimeError('fr3to25: numba unavailable (pure-Python fragment enumeration is too slow)')
    nets, info = [], []
    for n, s in _F3_MODELS:
        p = _F3_Path(asset_dir) / n
        assert _f3_sha(p) == s, n
        ck = torch.load(p, map_location='cpu', weights_only=True)
        a = ck.get('args', {})
        net = md.FRNet(d=int(a.get('d', 128)), layers=int(a.get('layers', 5)), no_frag=bool(a.get('no_frag', False)))
        net.load_state_dict(ck['state'])
        net.to(device).eval()
        nets.append(net)
        info.append(dict(file=n, seed=a.get('seed'), epoch=ck.get('ep'), params=int(sum(q.numel() for q in net.parameters()))))
    assert ff.warmup(), 'fr3to25: fragfeat warmup failed'
    return ff, nets, dict(models=info, n_models=len(nets), code_dir=str(code))


def _f3_spectra(test_df):
    """molecule_id -> list of spectrum dicts in fragfeat.merge_spectra's format (base peak = 1 in the competition data)."""
    out = {}
    for r in test_df.itertuples(index=False):
        add = str(r.adduct)
        ion = str(getattr(r, 'ionization_mode', '') or '').lower()
        mode = 1 if ion.startswith('pos') else (-1 if ion.startswith('neg') else (1 if add.endswith('+') else -1))
        out.setdefault(str(r.molecule_id), []).append(dict(
            mz=_f3_np.asarray(r.ms2_mzs, _f3_np.float64), it=_f3_np.asarray(r.ms2_normalized_intensities, _f3_np.float64),
            adduct=add, mode=mode, prec=float(r.precursor_mz)))
    return out


def _f3_batch(feats, device='cpu'):
    """agentili FRNetScorer._build_batch, unchanged in effect (graphs of the featurised candidates packed in order)."""
    import torch
    fs = [f for f in feats if f is not None]
    nn_ = _f3_np.array([f['node_cat'].shape[0] for f in fs], dtype=_f3_np.int32)
    ne = _f3_np.array([f['edge'].shape[0] for f in fs], dtype=_f3_np.int32)
    npk = _f3_np.array([f['peak_x'].shape[0] for f in fs], dtype=_f3_np.int32)
    node_shift = _f3_np.concatenate([[0], _f3_np.cumsum(nn_)[:-1]])
    edge = _f3_np.concatenate([f['edge'] for f in fs], axis=0).astype(_f3_np.int64)
    edge = edge + _f3_np.repeat(node_shift, ne)[:, None]
    P = int(npk.max())
    peak_x = _f3_np.zeros((len(fs), P, 7), dtype=_f3_np.float32)
    peak_mask = _f3_np.zeros((len(fs), P), dtype=bool)
    rr = _f3_np.repeat(_f3_np.arange(len(fs)), npk)
    cc = _f3_np.arange(int(npk.sum())) - _f3_np.repeat(_f3_np.concatenate([[0], _f3_np.cumsum(npk[:-1])]), npk)
    peak_x[rr, cc] = _f3_np.concatenate([f['peak_x'] for f in fs], axis=0)
    peak_mask[rr, cc] = True

    def t(a, dt=torch.float32):
        return torch.as_tensor(_f3_np.ascontiguousarray(a)).to(device, dt)
    return dict(node_cat=t(_f3_np.concatenate([f['node_cat'] for f in fs]).astype(_f3_np.int64), torch.long),
                node_x=t(_f3_np.concatenate([f['node_x'] for f in fs]).astype(_f3_np.float32)),
                edge=t(edge, torch.long),
                edge_cat=t(_f3_np.concatenate([f['edge_cat'] for f in fs]).astype(_f3_np.int64), torch.long),
                edge_x=t(_f3_np.concatenate([f['edge_x'] for f in fs]).astype(_f3_np.float32)),
                peak_x=t(peak_x), peak_mask=t(peak_mask, torch.bool),
                glob_x=t(_f3_np.stack([f['glob_x'] for f in fs]).astype(_f3_np.float32)),
                graph=t(_f3_np.repeat(_f3_np.arange(len(fs)), nn_).astype(_f3_np.int64), torch.long), n_graphs=len(fs))


def _f3_score_list(ff, nets, spectra, smiles_list, device='cpu'):
    """Per-model FR logits aligned with smiles_list (NaN = not scored), features computed once:
    ([scores of model 1, ...], n_peaks, n_feat_errors)."""
    import torch
    out = [[float('nan')] * len(smiles_list) for _ in nets]
    spec = ff.merge_spectra(spectra) if spectra else None
    npk = 0 if spec is None else int(len(spec['mz']))
    if spec is None or npk < _F3_MIN_PEAKS:
        return out, npk, 0
    qtab = ff.query_table(spec)
    feats, errs = [], 0
    for s in smiles_list:
        try:
            feats.append(ff.featurize(spec, qtab, s) if isinstance(s, str) and s else None)
        except Exception:
            feats.append(None)
            errs += 1
    pos = [i for i, f in enumerate(feats) if f is not None]
    if not pos:
        return out, npk, errs
    with torch.no_grad():
        b = _f3_batch(feats, device)
        for k, net in enumerate(nets):
            logits = net(b).float().cpu().numpy()
            for i, v in zip(pos, logits):
                out[k][i] = float(v) if _f3_math.isfinite(float(v)) else float('nan')
    return out, npk, errs


def _f3_z(scores):
    """Within-list z of the finite scores (population std; std < 1e-8 -> 0); NaN stays NaN."""
    sc = _f3_np.array([float(s) for s in scores], dtype=_f3_np.float64)
    ok = ~_f3_np.isnan(sc)
    z = _f3_np.full_like(sc, _f3_np.nan)
    if ok.any():
        v = sc[ok]
        mu, sd = float(_f3_np.mean(v)), float(_f3_np.std(v))
        z[ok] = 0.0 if sd < 1e-8 else (v - mu) / sd
    return z


def _f3_ens(per_model):
    """Ensemble score per candidate: one model -> its raw logits (identical to the single-model cell); several models ->
    mean of the finite per-model within-list z values (NaN if no model scored the candidate)."""
    if len(per_model) == 1:
        return [float(x) for x in per_model[0]]
    zs = _f3_np.vstack([_f3_z(s) for s in per_model])
    ok = ~_f3_np.isnan(zs)
    cnt = ok.sum(0)
    tot = _f3_np.where(ok, zs, 0.0).sum(0)
    return [float(t / c) if c > 0 else float('nan') for t, c in zip(tot, cnt)]


def _f3_blend(lst, scores, w, clamp=True):
    """Ranks 1-2 locked; ranks 3..n re-ordered by key = -rank + W * z, stable (ties keep the parent order). z = within-list
    z of the finite scores over the WHOLE list (ranks 1..n; population std; std < 1e-8 -> 0; unscored -> 0), computed
    exactly as in the v3 cell's _fr_blend. Returns the new order (same items)."""
    w = float(max(0.0, min(_F3_MAX_W, w))) if clamp else float(w)
    if len(lst) <= _F3_KEEP + 1:
        return list(lst)
    sc = _f3_np.array([float(s) for s in scores[:len(lst)]], dtype=_f3_np.float64)
    ok = ~_f3_np.isnan(sc)
    if not ok.any():
        return list(lst)
    z = _f3_np.zeros_like(sc)
    v = sc[ok]
    mu, sd = float(_f3_np.mean(v)), float(_f3_np.std(v))
    z[ok] = 0.0 if sd < 1e-8 else (v - mu) / sd
    tail = [(-float(j + 1) + w * float(z[j]), j) for j in range(_F3_KEEP, len(lst))]
    tail.sort(key=lambda x: x[0], reverse=True)
    return list(lst[:_F3_KEEP]) + [lst[j] for _k, j in tail]


def _f3_same(old, new):
    return (len(new) == len(old) and new[:_F3_KEEP] == old[:_F3_KEEP] and _F3_Counter(new) == _F3_Counter(old)
            and len(new) <= _F3_MAX_CAND)


def _f3_read(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(_f3_csv.DictReader(f))
    assert rows and list(rows[0]) == ['molecule_id', 'smiles'], 'fr3to25: unexpected submission columns'
    ids = [r['molecule_id'] for r in rows]
    assert len(ids) == len(set(ids)), 'fr3to25: duplicate molecule_id'
    return ids, {r['molecule_id']: r['smiles'] for r in rows}


def _f3_write(path, ids, lists):
    tmp = str(path) + '.fr'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        wr = _f3_csv.writer(f, lineterminator='\n')
        wr.writerow(['molecule_id', 'smiles'])
        for m in ids:
            wr.writerow([m, lists[m]])
    _f3_os.replace(tmp, path)


def _f3_rerank(ids, raw, spectra, ff, nets, w, budget_s=_F3_BUDGET_S, device='cpu', score_store=None):
    """New semicolon lists for every molecule (parent list where FR did not run); audit counters."""
    t0 = _f3_time.monotonic()
    out, n = {}, _F3_Counter()
    for m in ids:
        lst = raw[m].split(';')
        out[m] = raw[m]
        if _f3_time.monotonic() - t0 > budget_s:
            n['skipped_budget'] += 1
            continue
        if len(lst) <= _F3_KEEP + 1 or not all(lst):
            n['skipped_short_or_empty'] += 1
            continue
        try:
            per, npk, errs = _f3_score_list(ff, nets, spectra.get(m), lst, device)
            n['feature_errors'] += errs
            if score_store is not None:
                score_store[m] = per
            sc = _f3_ens(per)
            if not any(_f3_math.isfinite(x) for x in sc):
                n['skipped_no_scores' if npk >= _F3_MIN_PEAKS else 'skipped_few_peaks'] += 1
                continue
            new = _f3_blend(lst, sc, w)
            if not _f3_same(lst, new):
                n['check_failed'] += 1
                continue
            n['scored'] += 1
            if new != lst:
                n['changed'] += 1
                n['moved_candidates'] += sum(a != b for a, b in zip(lst, new))
                n['rank3_changed'] += int(new[_F3_KEEP] != lst[_F3_KEEP])
                out[m] = ';'.join(new)
        except Exception:
            n['molecule_errors'] += 1
    n['seconds'] = round(_f3_time.monotonic() - t0, 1)
    return out, dict(n)


def _f3_selftest(ff=None, nets=None):
    """Lock and blend invariants on fixed score vectors; optional model smoke on a toy spectrum."""
    nan = float('nan')
    lst = ['L', 'a', 'b', 'c', 'd', 'e']
    assert _f3_blend(lst, [0.0] * 6, 3.0) == lst                           # constant scores: no change
    assert _f3_blend(lst, [nan] * 6, 3.0) == lst                           # no scores: no change
    assert _f3_blend(lst, [0, 9, -9, 1, 2, 3], 0.0) == lst                 # W = 0: no change
    assert _f3_blend(lst, [0, -3.0, 3.0, 0, 0, 0], 3.0)[:2] == ['L', 'a']   # rank 3 outscores rank 2: rank 2 stays
    up = _f3_blend(lst, [9.0, -1, -1, -1, -1, 5.0], 3.0, clamp=False)      # big score at rank 6 -> rank 3
    assert up == ['L', 'a', 'e', 'b', 'c', 'd'], up
    lo = _f3_blend(lst, [9.0, -1, -1, -1, -1, 5.0], 1.0, clamp=False)      # W 1: key -6 + 0.845 is below -4.676
    assert lo == ['L', 'a', 'b', 'c', 'e', 'd'], lo
    st = _f3_blend(['L', 'a', 'b', 'c', 'd'], [0, 5.0, nan, 1.0, 1.0], 3.0) # ties and unscored keep the parent order
    assert st[:2] == ['L', 'a'] and sorted(st) == sorted(['L', 'a', 'b', 'c', 'd']), st
    assert _f3_blend(['L', 'a', 'b'], [0, 1, 9], 3.0) == ['L', 'a', 'b']   # 3-lists cannot change
    big = _f3_blend(lst, [9.0, -1, -1, -1, -1, 5.0], 50.0, clamp=True)     # clamp to _F3_MAX_W
    assert big == _f3_blend(lst, [9.0, -1, -1, -1, -1, 5.0], _F3_MAX_W, clamp=False), big
    assert _f3_same(lst, up) and not _f3_same(lst, ['a', 'L', 'b', 'c', 'd', 'e']) and not _f3_same(lst, ['L', 'b', 'a', 'c', 'd', 'e'])
    v = [0.3, -1.0, 2.0, nan, 0.5, -0.2]
    assert _f3_ens([v])[:3] == v[:3] and _f3_math.isnan(_f3_ens([v])[3])  # one model: raw scores
    res = dict(lock_checks='passed', blend_checks='passed', max_w=_F3_MAX_W, keep=_F3_KEEP)
    if ff is not None and nets is not None:
        spec = [dict(mz=_f3_np.array([77.0386, 105.0335, 121.0284]), it=_f3_np.array([0.4, 1.0, 0.6]), adduct='[M+H]+',
                     mode=1, prec=167.0703)]
        per, npk, errs = _f3_score_list(ff, nets, spec, ['COC(=O)c1ccccc1O', 'CCOC(=O)c1ccccc1', 'CC(=O)Oc1ccccc1'])
        assert npk == 3 and errs == 0 and len(per) == len(nets) and all(_f3_math.isfinite(x) for sc in per for x in sc), (per, npk, errs)
        res['toy_scores'] = [[round(x, 4) for x in sc] for sc in per]
    return res


# ---- run (everything above is definitions) ----
_f3_audit = dict(item='H-A-111 s2c follow-up FR 3-25 rerank (own weights, ranks 1-2 locked)', cell_version=_F3_VERSION, w=_F3_W,
                 keep=_F3_KEEP, n_models=len(_F3_MODELS), status='not started')
globals().pop('_f3_parent_bytes', None)
try:
    _f3_t0 = _f3_time.monotonic()
    _f3_work = _F3_Path(globals().get('ROOT', '/kaggle/working'))
    _f3_inp = _F3_Path(globals().get('INPUT', '/kaggle/input'))
    _f3_dir = _f3_find_assets(_f3_inp)
    _f3_ff, _f3_nets, _f3_audit['model'] = _f3_load(_f3_dir)
    _f3_audit.update(assets=str(_f3_dir), selftest=_f3_selftest(_f3_ff, _f3_nets), load_s=round(_f3_time.monotonic() - _f3_t0, 1))
    _f3_sub = _f3_work / 'submission.csv'
    _f3_ids, _f3_raw = _f3_read(_f3_sub)
    _f3_comp = _F3_Path(globals()['COMP']) if 'COMP' in globals() else next(
        _F3_Path(p).parent for p in _f3_glob.glob(str(_f3_inp / '**/test.parquet'), recursive=True))
    _f3_test = _f3_pd.read_parquet(_f3_comp / 'test.parquet', columns=[
        'molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode', 'precursor_mz'])
    _f3_specs = _f3_spectra(_f3_test)
    if globals().get('PIPELINE_DONE'):
        _f3_parent_bytes = _f3_sub.read_bytes()
        _f3_audit['input_sha256'] = _f3_hashlib.sha256(_f3_parent_bytes).hexdigest()
        _f3_new, _f3_audit['counts'] = _f3_rerank(_f3_ids, _f3_raw, _f3_specs, _f3_ff, _f3_nets, _F3_W)
        for _f3_m in _f3_ids:
            assert _f3_same(_f3_raw[_f3_m].split(';'), _f3_new[_f3_m].split(';')), _f3_m
        if any(_f3_new[_f3_m] != _f3_raw[_f3_m] for _f3_m in _f3_ids):
            _f3_write(_f3_sub, _f3_ids, _f3_new)
            _f3_ids2, _f3_back = _f3_read(_f3_sub)
            assert _f3_ids2 == _f3_ids and _f3_back == _f3_new, 'fr3to25: written file differs'
        _f3_audit.update(status='applied', output_sha256=_f3_sha(_f3_sub))
    else:
        _f3_dry = _f3_ids[:20]
        _f3_new, _f3_audit['dry_counts'] = _f3_rerank(_f3_dry, _f3_raw, _f3_specs, _f3_ff, _f3_nets, _F3_W, budget_s=300)
        _f3_audit['status'] = 'fast commit: dry run only, submission.csv unchanged'
except Exception as _f3_exc:
    _f3_tb.print_exc()
    _f3_audit.update(status='parent list kept after an error', exception=repr(_f3_exc)[:500])
    try:  # restore the parent's exact bytes if anything was written before the failure
        if '_f3_parent_bytes' in globals() and _f3_sub.read_bytes() != _f3_parent_bytes:
            _f3_sub.write_bytes(_f3_parent_bytes)
            _f3_audit['restored_parent_bytes'] = True
    except Exception as _f3_exc2:
        _f3_audit['restore_error'] = repr(_f3_exc2)[:300]
_f3_audit['total_s'] = round(_f3_time.monotonic() - _f3_t0, 1) if '_f3_t0' in globals() else None
try:
    (_F3_Path(globals().get('ROOT', '/kaggle/working')) / 'fr3to25_audit.json').write_text(
        _f3_json.dumps(_f3_audit, indent=1, default=str), encoding='utf-8')
except Exception:
    pass
print('[fr3to25]', _f3_json.dumps({k: _f3_audit.get(k) for k in ('status', 'w', 'keep', 'n_models', 'counts', 'dry_counts', 'total_s', 'exception')}, default=str))
