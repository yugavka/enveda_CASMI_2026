"""Patch a zz3-style notebook's ExtLib overlay: structure-level matching with silver tiers.

The public overlay keeps only the single best reference spectrum and acts only when its cosine reaches TAU (rank 1).
This patch keeps the best cosine per distinct reference structure (InChIKey-14), then
  * gold (unchanged rule): best structure with cos >= TAU and >= K peaks goes to rank 1;
  * silver (new): up to SILVER_N further structures with cos >= SILVER_TAU, >= K peaks and precursor <= SILVER_PPM go
    right after rank 1 (rank 1 itself is never displaced by silver);
  * a structure already in the list (same InChIKey-14 under another SMILES) is moved, not duplicated.
Usage: python tools/extlib_tiers.py NOTEBOOK.ipynb OUT.ipynb SILVER_TAU SILVER_N [SILVER_PPM]
"""
import json
import sys

OLD_LOOP_START = "            best_match = (0.0, 0, None)  # (cosine, n_peaks, smi)\n"
OLD_LOOP_END = "        except Exception as exc:\n            new_smis = smis\n"
NEW_LOOP = '''            per = {}  # structure key -> (cosine, n_peaks, smiles, ppm)
            for q in q_list:
                q_mode, q_prec = q['mode'], q['prec']
                q_mz, q_it = q['mz'], q['it']
                tol = q_prec * 10e-6 + 0.002
                idx_lo = np.searchsorted(prec_array, q_prec - tol, 'left')
                idx_hi = np.searchsorted(prec_array, q_prec + tol, 'right')
                for ri in range(idx_lo, idx_hi):
                    ref = sorted_refs[ri]
                    if ref[0] != q_mode:
                        continue
                    cos, n_matched = calc_cosine(q_mz, q_it, ref[2], ref[3])
                    if n_matched < K_PEAKS:
                        continue
                    rk = _k14(ref[5], ref[4])
                    if rk and cos > per.get(rk, (0.0,))[0]:
                        per[rk] = (cos, n_matched, ref[5], abs(q_prec - ref[1]) / q_prec * 1e6)
            ranked = sorted(per.items(), key=lambda kv: -kv[1][0])
            keys = [_k14(s) for s in smis]
            def _place(lst, lkeys, rk, smi, pos):
                if rk in lkeys:
                    j = lkeys.index(rk)
                    if j <= pos:
                        return lst, lkeys, False
                    item = lst.pop(j); lkeys.pop(j)
                else:
                    item = smi
                lst.insert(pos, item); lkeys.insert(pos, rk)
                return lst[:25], lkeys[:25], True
            gold = bool(ranked) and ranked[0][1][0] >= TAU
            if gold:
                hits_count += 1
                rk, (cos, k, smi, ppm) = ranked[0]
                if rk in keys and keys.index(rk) == 0:
                    pass
                else:
                    if rk in keys:
                        j = keys.index(rk); item = new_smis.pop(j); keys.pop(j)
                    else:
                        item = smi
                    new_smis.insert(0, item); keys.insert(0, rk)
                    new_smis, keys = new_smis[:25], keys[:25]
                    promoted_count += 1
            pos = 1
            for rk, (cos, k, smi, ppm) in ranked[1 if gold else 0:]:
                if pos > SILVER_N or cos < SILVER_TAU:
                    break
                if ppm > SILVER_PPM:
                    continue
                new_smis, keys, moved = _place(new_smis, keys, rk, smi, pos)
                silver_count += int(moved)
                pos += 1
            assert len(set(new_smis)) == len(new_smis)

'''
HELPERS = '''    SILVER_TAU, SILVER_N, SILVER_PPM = {tau}, {n}, {ppm}
    silver_count = 0
    from functools import lru_cache
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    @lru_cache(maxsize=200000)
    def _k14(smi, fallback=''):
        try:
            m = Chem.MolFromSmiles(smi)
            return Chem.MolToInchiKey(m)[:14] if m is not None else (fallback or smi)
        except Exception:
            return fallback or smi

'''
ANCHOR = "    hits_count = 0\n"
AUDIT_OLD = "audit = dict(molecules=len(sub), hits=hits_count, promoted=promoted_count, elapsed_s=elapsed)"
AUDIT_NEW = "audit = dict(molecules=len(sub), hits=hits_count, promoted=promoted_count, silver=silver_count, elapsed_s=elapsed)"
PRINT_OLD = "'{promoted_count} Rank-1 promotions applied in {elapsed}s.')"
PRINT_NEW = "'{promoted_count} Rank-1 promotions, {silver_count} silver placements in {elapsed}s.')"


def main():
    src_nb, out, tau, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    ppm = float(sys.argv[5]) if len(sys.argv) > 5 else 5.0
    nb = json.load(open(src_nb))
    cells = [c for c in nb['cells'] if '_apex_extlib_overlay()' in ''.join(c['source'])]
    assert len(cells) == 1
    s = ''.join(cells[0]['source'])
    a, b = s.index(OLD_LOOP_START), s.index(OLD_LOOP_END)
    s = s[:a] + NEW_LOOP + s[b:]
    assert s.count(ANCHOR) == 1 and AUDIT_OLD in s and PRINT_OLD in s
    s = s.replace(ANCHOR, HELPERS.format(tau=tau, n=n, ppm=ppm) + ANCHOR)
    s = s.replace(AUDIT_OLD, AUDIT_NEW).replace(PRINT_OLD, PRINT_NEW)
    s = "# PATCHED (tools/extlib_tiers.py): structure-level ExtLib match, silver tier %.2f x%d <= %.1f ppm\n" % (tau, n, ppm) + s
    cells[0]['source'] = s.splitlines(keepends=True)
    open(out, 'w').write(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
