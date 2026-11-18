"""MIST (coleygroup/MIST, msg_noaug) on CASMI26 spectra: featurize, predict 4096-bit Morgan probabilities, score candidates.

Featurization follows MIST's CANOPUS path (featurizers.merge_ms_spectrum + assign_subformulae): spectra of one molecule
and adduct are max-pooled at 4 decimals, filtered at precursor m/z + 1, sqrt-normalised, top 60 peaks, then subformulae
of the given precursor formula within 20 ppm; the 10 most intense assigned fragments plus the CLS token enter the model.
"""
from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from mist.data.featurizers import assign_subformulae
from mist.models.scaled_mist import ScaledMIST
from mist.utils import chem_utils

MAX_PEAKS = 10
INSTRUMENT = chem_utils.get_instr_idx('Bruker Q-ToF (LCMS)')   # timsTOF -> qtof
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def merge(spectra, precursor_mz):
    """spectra: list of (mz array, intensity array). Returns [n, 2] merged peaks (sqrt-normalised)."""
    peaks = {}
    for mz, it in spectra:
        mz = np.asarray(mz, float)
        it = np.asarray(it, float)
        if len(it) and it.max() > 0:
            it = it / it.max()
        for m, i in zip(mz, it):
            k = round(float(m), 4)
            if k not in peaks:
                peaks[k] = [float(m), float(i)]
            else:
                peaks[k][1] = max(peaks[k][1], float(i))
    a = np.asarray(list(peaks.values()), float).reshape(-1, 2)
    a = a[(a[:, 0] <= precursor_mz + 1) & (a[:, 1] > 0)]
    if not len(a):
        return a
    a[:, 1] = np.sqrt(a[:, 1] / a[:, 1].max())
    a = a[np.argsort(-a[:, 1])[:60]]
    return a[a[:, 1] > 0.001]


def featurize(merged, formula, adduct):
    """One model input row (dict of arrays, width MAX_PEAKS + 1) or None when the formula/adduct is unsupported."""
    if adduct not in chem_utils.ION_LST:
        return None
    try:
        dense = chem_utils.formula_to_dense(formula)
    except Exception:
        return None
    tree = assign_subformulae({'cand_form': formula, 'cand_ion': adduct,
                               'output_tbl': {'mz': merged[:, 0].tolist(), 'ms2_inten': merged[:, 1].tolist()}
                               if len(merged) else None}, 20.0)
    tab = tree['output_tbl']
    frags, ints, ions = [], [], []
    if tab is not None:
        o = np.argsort(np.asarray(tab['ms2_inten'], float))[::-1][:MAX_PEAKS]
        frags = [tab['formula'][i] for i in o]
        ints = [tab['ms2_inten'][i] for i in o]
        ions = [tab['ions'][i] for i in o]
    W = MAX_PEAKS + 1
    n = len(frags) + 1
    form = np.zeros((W, 18), np.float32)
    ion = np.zeros(W, np.int64)
    inten = np.zeros(W, np.float32)
    typ = np.zeros(W, np.int64)
    for j, f in enumerate(frags):
        form[j] = chem_utils.formula_to_dense(f)
        ion[j] = chem_utils.get_ion_idx(ions[j])
        inten[j] = ints[j]
    form[n - 1] = dense
    ion[n - 1] = chem_utils.get_ion_idx(adduct)
    inten[n - 1] = 1.0
    typ[n - 1] = 3
    return dict(form_vec=form, ion_vec=ion, intens=inten, types=typ, num_peaks=n, instruments=INSTRUMENT)


def load_model(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = ScaledMIST(**ck['config']['model'])
    m.load_state_dict(ck['ema_model'], strict=True)
    return m.to(device).eval()


@torch.inference_mode()
def predict(model, rows, device, batch=256):
    out = []
    for s in range(0, len(rows), batch):
        b = rows[s:s + batch]
        t = {k: torch.from_numpy(np.stack([r[k] for r in b])) for k in ('form_vec', 'ion_vec', 'intens', 'types')}
        t['num_peaks'] = torch.tensor([r['num_peaks'] for r in b])
        t['instruments'] = torch.tensor([r['instruments'] for r in b])
        p, _ = model({k: v.to(device) for k, v in t.items()})
        out.append(p.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 4096), np.float32)


def fingerprint(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    a = np.zeros(4096, np.uint8)
    DataStructs.ConvertToNumpyArray(_GEN.GetFingerprint(m), a)
    return a


def cosine(prob, fps):
    """prob [4096], fps [n, 4096] (0/1) -> cosine similarity per candidate."""
    fps = fps.astype(np.float32)
    return fps @ prob / (np.linalg.norm(fps, axis=1) * np.linalg.norm(prob) + 1e-9)
