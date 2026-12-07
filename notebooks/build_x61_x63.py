"""Build X61 (cross-polarity swap), X62 (neural-gated AN2) and X63 (analog rank-1 swap) from X59 (sanpier 0.531).

Each variant changes one thing on top of X59. The packed e160 cell (zlib + base64) is decoded, patched as text and
re-encoded; the swap cell (plain source) is patched in place. Nothing here executes notebook code.
"""
import base64
import json
import os
import re
import zlib

BASE = 'casmi26-x59-san531'
HERE = os.path.dirname(os.path.abspath(__file__))


def cell_src(c):
    return c['source'] if isinstance(c['source'], str) else ''.join(c['source'])


def sub1(s, old, new):
    n = s.count(old)
    assert n == 1, (old[:80], n)
    return s.replace(old, new)


def e160_get(nb):
    idx = [i for i, c in enumerate(nb['cells']) if '_E160_CELL35_Z' in cell_src(c)]
    assert len(idx) == 1
    s = cell_src(nb['cells'][idx[0]])
    m = re.search(r"_E160_CELL35_Z = '([^']+)'", s)
    return idx[0], s, m, zlib.decompress(base64.b64decode(m.group(1))).decode('utf-8')


def e160_put(nb, idx, s, m, body):
    compile(body, 'e160', 'exec')
    enc = base64.b64encode(zlib.compress(body.encode('utf-8'), 9)).decode('ascii')
    nb['cells'][idx]['source'] = s[:m.start(1)] + enc + s[m.end(1):]


def swap_get(nb):
    idx = [i for i, c in enumerate(nb['cells']) if 'def _c2_run(' in cell_src(c)]
    assert len(idx) == 1
    return idx[0], cell_src(nb['cells'][idx[0]])


def export_more(body, names):
    old = "'_ice_cands_by_mid', '_top25_by_mid')"
    return sub1(body, old, "'_ice_cands_by_mid', '_top25_by_mid', " + ', '.join(repr(n) for n in names) + ")")


# ---------- X61: per-polarity V10 / V9 scores + swap arm p (dual-polarity lists, agreement in both modes) ----------
def patch_e160_polar(body):
    body = sub1(body, "        _v10_accum = {}\n", "        _v10_accum = {}\n        _v10_pol, _v9_pol = {}, {}   # X61: per-polarity scores\n")
    body = sub1(body, "_sc10_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp10 = 0",
                "_sc10_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp10 = 0; "
                "_sc10_pp = {1: _ig_np.zeros(_K), -1: _ig_np.zeros(_K)}; _nsp10_pp = {1: 0, -1: 0}")
    body = sub1(body, "_sc10_tot[_ci] += _c75\n", "_sc10_tot[_ci] += _c75; _sc10_pp[_pol_i][_ci] += _c75\n")
    body = sub1(body, "_nsp10 += 1\n", "_nsp10 += 1; _nsp10_pp[_pol_i] += 1\n")
    body = sub1(body, "_acc[_s] = _acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(_v10_ckpts)\n",
                "_acc[_s] = _acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(_v10_ckpts)\n"
                "                                for _pp in (1, -1):\n"
                "                                    if _nsp10_pp[_pp] > 0:\n"
                "                                        _dpp = _v10_pol.setdefault(_mid, {}).setdefault(_pp, {})\n"
                "                                        _dpp[_s] = _dpp.get(_s, 0.0) + float(_sc10_pp[_pp][_i] / _nsp10_pp[_pp]) / len(_v10_ckpts)\n")
    body = sub1(body, "_sc9_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp9 = 0",
                "_sc9_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp9 = 0; "
                "_sc9_pp = {1: _ig_np.zeros(_K), -1: _ig_np.zeros(_K)}; _nsp9_pp = {1: 0, -1: 0}")
    body = sub1(body, "_sc9_tot[_ci] += _c75\n", "_sc9_tot[_ci] += _c75; _sc9_pp[_pol_i][_ci] += _c75\n")
    body = sub1(body, "_nsp9 += 1\n", "_nsp9 += 1; _nsp9_pp[_pol_i] += 1\n")
    old = "_v9_out[_mid] = {_s: (float(_sc9_tot[_i] / _nsp9) if _vg[_i] else None) for _i, _s in enumerate(_cs)}\n"
    body = sub1(body, old, old.rstrip('\n') + "; _v9_pol[_mid] = {_pp: {_s: (float(_sc9_pp[_pp][_i] / _nsp9_pp[_pp]) if _vg[_i] else None) "
                "for _i, _s in enumerate(_cs)} for _pp in (1, -1) if _nsp9_pp[_pp] > 0}\n")
    return export_more(body, ['_v10_pol', '_v9_pol'])


ARM_P = '''

C2_CAP_P = 8   # X61: dual-polarity lists that may change


def _c2_polar(final, S, lib, guard, formula, key, deadline, skip):
    """X61 arm p: molecules with spectra in both ion modes. A same-formula challenger takes rank 1 only if V10 and V9,
    scored separately on the positive and on the negative spectra, CrossPhys and V11 (pooled), and ICEBERG / GLACIER
    when they scored the list, ALL rank it above the leader. Lists ranked by the weakest z-margin of those views."""
    P10, P9 = S.get('_v10_pol') or {}, S.get('_v9_pol') or {}
    cp, v11 = S.get('_cp_out') or {}, S.get('_v11_out') or {}
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    st, out = _c2c.Counter(), []
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in arm p')
        if mid in skip:
            continue
        p10, p9 = P10.get(mid) or {}, P9.get(mid) or {}
        if not all(p10.get(p) and p9.get(p) for p in (1, -1)):
            continue
        st['dual'] += 1
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        lead = L[0]
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st['no_isomer'] += 1
            continue
        views = [p10[1], p10[-1], p9[1], p9[-1], cp.get(mid) or {}, v11.get(mid) or {}]
        for d in (ice.get(mid) or {}, gl.get(mid) or {}):
            if any(v is not None for v in d.values()):
                views.append(d)
        rl = [_c2_f(d.get(lead)) for d in views]
        if not all(_c2m.isfinite(x) for x in rl):
            st['leader_unscored'] += 1
            continue
        Z = None
        cands = []
        for c in same:
            rc = [_c2_f(d.get(c)) for d in views]
            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            if Z is None:
                Z = [_c2_z(L, d) for d in views]
            agreed = min(z[c] - z[lead] for z in Z)
            if _c2m.isfinite(agreed):
                cands.append((agreed, c))
        if not cands:
            st['no_agreement'] += 1
            continue
        kl = key(lead)
        cands.sort(key=lambda t: (-t[0], L.index(t[1])))
        pick = next(((m, c) for m, c in cands if kl is not None and key(c) is not None and key(c) != kl), None)
        if pick is None:
            st['same_key_only'] += 1
            continue
        m1, c = pick
        st['eligible'] += 1
        out.append(dict(mid=mid, lead=lead, chal=c, rank=L.index(c) + 1, metric=round(m1, 6), second=0.0,
                        n_agree=len(cands), lib=round(lib.get(mid, 0.0), 4), n_views=len(views), branch='polar'))
    out.sort(key=lambda e: (-e['metric'], e['mid']))
    return out, st
'''

ARM_D = '''

C2_CAP_D = 8   # X63: analog lists that may change


def _c2_analog(final, S, lib, guard, key, deadline, skip):
    """X63 arm d: the analog channel's structure (the AN2 pick, already scored by the four neural scorers) takes rank 1
    when V10, V9, CrossPhys and V11 ALL rank it above the leader. Library-matched lists skipped. Ranked by the weakest
    z-margin over the final top 25."""
    A = S.get('_an2_chosen') or {}
    N = [S.get(n) or {} for n in _C2_NEURAL]
    st, out = _c2c.Counter(chosen=len(A)), []
    for mid, v in A.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in arm d')
        if mid in skip:
            continue
        sa = v[1]
        L = list(dict.fromkeys((final.get(mid) or [])[:25]))
        if len(L) < 2 or sa not in L or L[0] == sa or L[0] in _C2_BAD or sa in _C2_BAD:
            st['not_in_list'] += 1
            continue
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        N4 = [d.get(mid) or {} for d in N]
        if not all(N4):
            st['neural_missing'] += 1
            continue
        lead = L[0]
        rl = [_c2_f(d.get(lead)) for d in N4]
        rc = [_c2_f(d.get(sa)) for d in N4]
        if not all(_c2m.isfinite(x) for x in rl + rc):
            st['unscored'] += 1
            continue
        if not all(x > y for x, y in zip(rc, rl)):
            st['no_agreement'] += 1
            continue
        Z = [_c2_z(L, d) for d in N4]
        agreed = min(z[sa] - z[lead] for z in Z)
        kl, kc = key(lead), key(sa)
        if not _c2m.isfinite(agreed) or kl is None or kc is None or kl == kc:
            st['same_key'] += 1
            continue
        st['eligible'] += 1
        out.append(dict(mid=mid, lead=lead, chal=sa, rank=L.index(sa) + 1, metric=round(agreed, 6), second=round(float(v[2]), 6),
                        n_agree=1, lib=round(lib.get(mid, 0.0), 4), branch='analog'))
    out.sort(key=lambda e: (-e['metric'], e['mid']))
    return out, st
'''


def extra_arm_call(fn_call, tag, cap):
    return (
        "        try:   # %s\n"
        "            _ex_e, _ex_s = %s\n"
        "        except _C2Abort:\n"
        "            raise\n"
        "        except Exception as ex:\n"
        "            if not rerun:\n"
        "                raise\n"
        "            _ex_e, _ex_s = [], {'error': repr(ex)[:200]}\n"
        "        fires['%s'], stats['%s'] = _ex_e[:%s], dict(_ex_s, eligible=len(_ex_e), fired=min(len(_ex_e), %s))\n"
    ) % (tag, fn_call, tag, tag, cap, cap)


def patch_swap_extra(s, arm_src, call, tag, cap):
    s = sub1(s, "\n\ndef _c2_run(", arm_src + "\n\ndef _c2_run(")
    anchor = "        try:\n            wk = set(g['_weak_group'](work))"
    s = sub1(s, anchor, extra_arm_call(call, tag, cap) + anchor)
    s = sub1(s, "        sel = fires[C2_ARM]\n",
             "        sel = fires['a'] + [e for e in fires['%s'] if e['mid'] not in {x['mid'] for x in fires['a']}]   # %s\n" % (tag, tag))
    s = sub1(s, "            raise _C2Abort(f'arm {C2_ARM}: no molecule fired')", "            raise _C2Abort('arms a+%s: no molecule fired')" % tag)
    compile(s, 'swap', 'exec')
    return s


# ---------- X62: AN2 analog inserted at rank 2 only when the neural scorers rate it at least as high as rank 2 ----------
def patch_e160_an2gate(body):
    body = sub1(body, "for _pra, _mid_a, _ka, _sa in _an2_elig[:int(round(0.5 * len(_an2_elig)))]:",
                "for _pra, _mid_a, _ka, _sa in _an2_elig:   # X62: every eligible analog is scored; the neural gate below decides")
    old = "                        _an2_out = ([_lst[0], _sa_use] + _lst[1:])[:25]\n"
    new = ("                        _zl = list(_top25_by_mid.get(_mid, []))   # X62 neural gate: analog vs the current rank 2\n"
           "                        _zf = (0.48 * _zscore_dict(_zl, _v10_out.get(_mid, {})) + 0.22 * _zscore_dict(_zl, _v9_out.get(_mid, {}))\n"
           "                               + 0.16 * _zscore_dict(_zl, _cp_out.get(_mid, {})) + 0.14 * _zscore_dict(_zl, _v11_out.get(_mid, {})))\n"
           "                        _zm = dict(zip(_zl, (float(x) for x in _zf)))\n"
           "                        _an2_gate = (len(_lst) >= 2 and _sa_use in _zm and _lst[1] in _zm\n"
           "                                     and (_v10_out.get(_mid, {}) or {}).get(_sa_use) is not None\n"
           "                                     and _zm[_sa_use] >= _zm[_lst[1]])\n"
           "                        _an2_audit['gate_pass' if _an2_gate else 'gate_block'] = _an2_audit.get('gate_pass' if _an2_gate else 'gate_block', 0) + 1\n"
           + old)
    body = sub1(body, old, new)
    body = sub1(body, "                        if _is_rerun:\n                            _ranked = _an2_out + _ranked[25:]\n",
                "                        if _is_rerun and _an2_gate:\n                            _ranked = _an2_out + _ranked[25:]\n")
    return body


def build(slug, fn):
    nb = json.load(open(os.path.join(HERE, BASE, BASE + '.ipynb')))
    meta = json.load(open(os.path.join(HERE, BASE, 'kernel-metadata.json')))
    fn(nb)
    os.makedirs(os.path.join(HERE, slug), exist_ok=True)
    out = os.path.join(HERE, slug, slug + '.ipynb')
    json.dump(nb, open(out, 'w'), separators=(',', ':'))
    json.dump(dict(meta, id='borisbezmenov/' + slug, title=slug, code_file=slug + '.ipynb'),
              open(os.path.join(HERE, slug, 'kernel-metadata.json'), 'w'), indent=2)
    print(slug, os.path.getsize(out))
    assert os.path.getsize(out) < 1_000_000


def x61(nb):
    i, s, m, body = e160_get(nb)
    e160_put(nb, i, s, m, patch_e160_polar(body))
    j, w = swap_get(nb)
    nb['cells'][j]['source'] = patch_swap_extra(w, ARM_P, "_c2_polar(final, S, lib, guard, formula, key, deadline, {x['mid'] for x in fires['a']})", 'p', 'C2_CAP_P')


def x62(nb):
    i, s, m, body = e160_get(nb)
    e160_put(nb, i, s, m, patch_e160_an2gate(body))


def x63(nb):
    i, s, m, body = e160_get(nb)
    e160_put(nb, i, s, m, export_more(body, ['_an2_chosen']))
    j, w = swap_get(nb)
    nb['cells'][j]['source'] = patch_swap_extra(w, ARM_D, "_c2_analog(final, S, lib, guard, key, deadline, {x['mid'] for x in fires['a']})", 'd', 'C2_CAP_D')


if __name__ == '__main__':
    build('casmi26-x61-polar-swap', x61)
    build('casmi26-x62-an2-gate', x62)
    build('casmi26-x63-analog-r1', x63)
