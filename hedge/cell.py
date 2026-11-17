# ===== X18: rank-2 hedge for the displaced Variant M leader (idea: zz3t3rn41 peaks-to-structures-v3) =====
# Reference leader = rank 1 of submission_before_mass_lead.csv (Variant M + neural ensemble, before the mass rule,
# N-1c, class-3 and the ExtLib overlay). If the final rank 1 differs from it (InChIKey first block) and the old leader
# is not at rank 2, the old leader goes to rank 2 (moved up from rank 3+, or inserted with the last entry dropped).
# Rank 1 is never changed. Any error leaves submission.csv as it was.
def _rank2_hedge(work='/kaggle/working'):
    import os, shutil, time
    import pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    sp = os.path.join(work, 'submission.csv')
    ref = os.path.join(work, 'submission_before_mass_lead.csv')
    if not (os.path.exists(sp) and os.path.exists(ref)):
        print('[hedge] skipped: submission or reference file missing')
        return
    kc = {}

    def k14(s):
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s)
                kc[s] = Chem.MolToInchiKey(m)[:14] if m is not None else s
            except Exception:
                kc[s] = s
        return kc[s]

    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    rf = pd.read_csv(ref, dtype=str, keep_default_na=False)
    lead = {str(m): s.split(';')[0] for m, s in zip(rf.molecule_id, rf.smiles) if s}
    out, stat = [], dict(same_rank1=0, at_rank2=0, moved_up=0, inserted=0, no_ref=0)
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        L = [x for x in s.split(';') if x]
        o = lead.get(m)
        if not o or not L:
            stat['no_ref'] += 1
            out.append(s)
            continue
        ks = [k14(x) for x in L]
        ko = k14(o)
        if ks[0] == ko:
            stat['same_rank1'] += 1
        elif len(ks) > 1 and ks[1] == ko:
            stat['at_rank2'] += 1
        elif ko in ks:
            i = ks.index(ko)
            L = [L[0], L[i]] + [x for j, x in enumerate(L) if j not in (0, i)]
            stat['moved_up'] += 1
        else:
            L = ([L[0], o] + L[1:])[:25]
            stat['inserted'] += 1
        out.append(';'.join(L))
    for s in out:
        p = s.split(';')
        assert 1 <= len(p) <= 25 and len(set(p)) == len(p), 'bad list'
    assert len(out) == len(sub)
    shutil.copy(sp, os.path.join(work, 'submission_pre_hedge.csv'))
    sub['smiles'] = out
    sub.to_csv(sp + '.tmp', index=False)
    os.replace(sp + '.tmp', sp)
    print('[hedge]', stat, '%.1fs' % (time.time() - t0))


try:
    _rank2_hedge()
except Exception as _exc:
    print('[hedge] failed; submission unchanged:', repr(_exc)[:300])
