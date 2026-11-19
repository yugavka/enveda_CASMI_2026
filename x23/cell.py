# ===== X23 (ours): rank-1 consensus swap, last cell. Ranks 1 and 2 trade places only when two signals that did not
# pick the leader both prefer rank 2 by a clear margin: the neural ensemble (0.5 z public + 0.5 z v80, which the
# leader-safe consensus weights only 0.25 at rank 1) and the FR fragment re-ranker (which never touches ranks 1-2).
# Margins are within-list z differences over the top 25. Lists whose leader is library-confirmed (library_max >= LIB)
# or was promoted by the ExtLib overlay are never touched. Any error leaves submission.csv unchanged. =====
def _x23_decide(nz, fz, mn, mf):
    """Swap ranks 1-2? nz, fz: within-list z (index 0 = rank 1); NaN means not scored."""
    import math
    a, b, c, d = nz[0], nz[1], fz[0], fz[1]
    if any(not math.isfinite(v) for v in (a, b, c, d)):
        return False
    return (b - a) >= mn and (d - c) >= mf


def _x23_z(v):
    import numpy as np
    v = np.asarray(v, float); ok = np.isfinite(v); z = np.full(len(v), np.nan)
    if ok.sum() >= 2:
        sd = v[ok].std(); z[ok] = 0.0 if sd < 1e-8 else (v[ok] - v[ok].mean()) / sd
    return z


def _x23_swap(work='/kaggle/working', MN=__MN__, MF=__MF__, LIB=__LIB__, BUDGET=1500.0):
    import os, json, time, shutil
    import numpy as np, pandas as pd
    t0 = time.time(); sp = os.path.join(work, 'submission.csv')
    audit = dict(mn=MN, mf=MF, lib=LIB, status='started')
    if not globals().get('PIPELINE_DONE'):
        audit['status'] = 'fast commit: skipped'; print('[x23]', audit); return audit
    for k in ('_f3_score_list', '_f3_ens', '_f3_ff', '_f3_nets', '_f3_specs'):
        if k not in globals():
            audit['status'] = 'FR objects missing: ' + k; print('[x23]', audit); return audit
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    nf = pd.read_parquet(os.path.join(work, 'neural_candidate_features.parquet'), columns=['molecule_id', 'smiles', 'neural_score'])
    NS = {(str(m), s): float(v) for m, s, v in zip(nf.molecule_id, nf.smiles, nf.neural_score)}
    lib = {}
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.exists(ev):
        e = pd.read_parquet(ev, columns=['molecule_id', 'library_max'])
        lib = e.assign(molecule_id=e.molecule_id.astype(str)).groupby('molecule_id').library_max.max().to_dict()
    pre = {}
    pa = os.path.join(work, 'submission_pre_apex_extlib.csv')
    if os.path.exists(pa):
        p = pd.read_csv(pa, dtype=str, keep_default_na=False)
        pre = {str(m): s.split(';')[0] for m, s in zip(p.molecule_id, p.smiles)}
    n = dict(lists=len(L), eligible=0, scored=0, swapped=0, lib_confirmed=0, extlib_leader=0, no_neural=0, errors=0)
    margins, out = [], []
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = L[m]
        if len(lst) < 3 or time.time() - t0 > BUDGET:
            out.append(s); continue
        if float(lib.get(m, 0.0) or 0.0) >= LIB:
            n['lib_confirmed'] += 1; out.append(s); continue
        if m in pre and pre[m] != lst[0]:
            n['extlib_leader'] += 1; out.append(s); continue
        top = lst[:25]
        nv = [NS.get((m, c), np.nan) for c in top]
        if not (np.isfinite(nv[0]) and np.isfinite(nv[1])):
            n['no_neural'] += 1; out.append(s); continue
        n['eligible'] += 1
        try:
            per, npk, _ = _f3_score_list(_f3_ff, _f3_nets, _f3_specs.get(m), top)
            fz = _x23_z(_f3_ens(per)); nz = _x23_z(nv)
        except Exception:
            n['errors'] += 1; out.append(s); continue
        if not (np.isfinite(fz[0]) and np.isfinite(fz[1])):
            out.append(s); continue
        n['scored'] += 1
        margins.append((float(nz[1] - nz[0]), float(fz[1] - fz[0])))
        if _x23_decide(nz, fz, MN, MF):
            n['swapped'] += 1; out.append(';'.join([lst[1], lst[0]] + lst[2:]))
        else:
            out.append(s)
    M = np.array(margins) if margins else np.zeros((0, 2))
    audit.update(counts=n, would_swap={f'{a}/{b}': int(((M[:, 0] >= a) & (M[:, 1] >= b)).sum())
                                       for a in (0.5, 1.0, 1.5) for b in (0.5, 1.0, 1.5)}, seconds=round(time.time() - t0, 1))
    if n['swapped']:
        shutil.copy(sp, os.path.join(work, 'submission_pre_x23.csv'))
        new = sub.assign(smiles=out)
        assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(sub.smiles, new.smiles))
        new.to_csv(sp + '.tmp', index=False); os.replace(sp + '.tmp', sp)
    audit['status'] = 'applied'
    json.dump(audit, open(os.path.join(work, 'x23_audit.json'), 'w'), indent=1)
    print('[x23]', json.dumps(audit), flush=True)
    return audit


try:
    _x23_audit = _x23_swap()
except Exception:
    import traceback, shutil as _sh, os as _os
    traceback.print_exc()
    if _os.path.exists('/kaggle/working/submission_pre_x23.csv'):
        _sh.copy('/kaggle/working/submission_pre_x23.csv', '/kaggle/working/submission.csv')
    print('[x23] FAILED -> submission unchanged', flush=True)
