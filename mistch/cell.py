# ===== X19: MIST fingerprint channel on ranks 2-25 (ours; MIST = coleygroup/MIST, MIT, Goldman et al. 2023) =====
# For every molecule with positive-mode spectra: the spectra of its most frequent supported adduct are merged (MIST's
# CANOPUS preprocessing), and for every molecular formula among its top-25 candidates MIST predicts a 4096-bit Morgan
# fingerprint (checkpoints __CKPTS__ from borisbezmenov/casmi26-mist, z-scores averaged). Each candidate gets the cosine
# between that prediction and its own fingerprint. Order of ranks 2-25 = z(-log rank) + W x z(MIST); rank 1 is kept.
# Runs after N-1c, before class-3. Any error leaves submission.csv unchanged.
def _mist_channel(work='/kaggle/working', inp='/kaggle/input', W=__W__, CKPTS=__CKPTLIST__):
    import glob, os, shutil, sys, time
    import numpy as np, pandas as pd, torch
    t0 = time.time()
    sp = os.path.join(work, 'submission.csv')
    hits = sorted(glob.glob(inp + '/**/mist_featurize.py', recursive=True), key=len)
    if not os.path.exists(sp) or not hits:
        print('[mist] skipped: submission or MIST dataset missing'); return
    md = os.path.dirname(hits[0])
    sys.path.insert(0, os.path.join(md, 'mist_pkg')); sys.path.insert(0, md)
    import mist_featurize as F
    from mist.utils import chem_utils
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    tp = sorted(glob.glob(inp + '/**/test.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    te = pd.read_parquet(tp[0]); te['molecule_id'] = te.molecule_id.astype(str)
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    ALIAS = {'[M+NH4]+': '[M+H3N+H]+'}
    fcache = {}
    def formula(s):
        if s not in fcache:
            m = Chem.MolFromSmiles(s)
            fcache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
        return fcache[s]
    jobs, keys = [], []
    for m, g in te[te.ionization_mode.astype(str).str.lower().str.startswith('pos')].groupby('molecule_id'):
        if m not in L:
            continue
        g = g.assign(_ad=g.adduct.astype(str).map(lambda a: ALIAS.get(a, a)))
        g = g[g._ad.isin(chem_utils.ION_LST)]
        if not len(g):
            continue
        ad = g._ad.value_counts().index[0]; g = g[g._ad == ad]
        merged = F.merge(list(zip(g.ms2_mzs, g.ms2_normalized_intensities)), float(np.median(g.precursor_mz.astype(float))))
        for f in sorted({formula(s) for s in L[m][:25]} - {None}):
            r = F.featurize(merged, f, ad)
            if r is not None:
                jobs.append(r); keys.append((m, f))
    if not jobs:
        print('[mist] nothing to score'); return
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    preds = []
    for ck in CKPTS:
        model = F.load_model(os.path.join(md, ck), dev)
        preds.append(F.predict(model, jobs, dev))
        del model
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    P = {k: [p[i] for p in preds] for i, k in enumerate(keys)}
    fpc = {}
    def fp(s):
        if s not in fpc:
            fpc[s] = F.fingerprint(s)
        return fpc[s]
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    shutil.copy(sp, os.path.join(work, 'submission_pre_mist.csv'))
    out, nch, scored = [], 0, 0
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = L[m][:25]
        if len(lst) < 3 or not any((m, formula(c)) in P for c in lst):
            out.append(s); continue
        S = np.zeros((len(CKPTS), len(lst))); ok = np.zeros(len(lst), bool)
        for i, c in enumerate(lst):
            pr, f = P.get((m, formula(c))), fp(c)
            if pr is None or f is None:
                continue
            ok[i] = True
            for j, p in enumerate(pr):
                S[j, i] = float(F.cosine(p, f[None, :])[0])
        if ok.sum() < 3:
            out.append(s); continue
        zm = np.zeros(len(lst))
        for j in range(len(CKPTS)):
            v = S[j].copy(); v[~ok] = v[ok].mean(); zm += z(v) / len(CKPTS)
        tot = z(-np.log(np.arange(1, len(lst) + 1))) + W * zm
        rest = sorted(range(1, len(lst)), key=lambda i: -tot[i])
        nl = [lst[0]] + [lst[i] for i in rest] + L[m][25:]
        scored += 1; nch += nl[:25] != lst
        out.append(';'.join(nl))
    sub['smiles'] = out
    sub.to_csv(sp + '.tmp', index=False); os.replace(sp + '.tmp', sp)
    print(f'[mist] jobs {len(jobs)}, lists scored {scored}, changed {nch}, W {W}, {time.time() - t0:.0f}s', flush=True)


try:
    _mist_channel()
except Exception:
    import traceback, shutil as _sh, os as _os
    traceback.print_exc()
    if _os.path.exists('/kaggle/working/submission_pre_mist.csv'):
        _sh.copy('/kaggle/working/submission_pre_mist.csv', '/kaggle/working/submission.csv')
    print('[mist] FAILED -> submission unchanged', flush=True)
