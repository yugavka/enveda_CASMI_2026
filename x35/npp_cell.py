# ===== ours: NPP - natural-product pathway prior on ranks 2-25 =====
# The 250 enveda-np-examples answers come from the same extracts as the hidden test. Their biosynthetic pathways
# (np_pathway of natural_products.parquet: alkaloids, terpenoids, ...) are not spread like the pathways of the whole
# natural-product table. NPP gives each candidate that the table knows the log enrichment of its pathway among the
# examples (smoothed, clipped to [-2, 2]); candidates the table does not know get 0.
#   ranks 2-25: score = -1.5 ln(rank) + _NPP_W * enrichment, stable sort (the APRIOR / NPX form). Rank 1 never moves.
# Gate: at least 60 examples must have a pathway, otherwise nothing changes. Runs after E180X, before the virtual
# tier (which must stay last). Fails closed: any error keeps submission.csv byte for byte.
_NPP_ON = True
_NPP_W = 0.30
_NPP_VERSION = "1.0.0"


def npp_table(inp):
    import math
    from pathlib import Path
    import pandas as pd
    npt = sorted(Path(inp).rglob("natural_products.parquet"), key=lambda p: len(str(p)))
    if not npt:
        raise FileNotFoundError("natural_products.parquet not found")
    import pyarrow.parquet as pq
    names = pq.ParquetFile(npt[0]).schema.names
    pcol = [c for c in names if c.lower() == "np_pathway"] or [c for c in names if "pathway" in c.lower()]
    kcol = [c for c in names if c.lower() in ("ik14", "inchikey14")]
    if not pcol or not kcol:
        raise KeyError("no pathway/ik14 column in %s: %s" % (npt[0], names[:40]))
    nat = pd.read_parquet(npt[0], columns=[kcol[0], pcol[0]]).dropna()
    nat.columns = ["ik14", "pw"]
    nat["pw"] = nat["pw"].astype(str).str.split(r"[|;,]").str[0].str.strip()
    nat = nat[nat["pw"].str.len() > 0].drop_duplicates("ik14")
    pw_of = dict(zip(nat["ik14"], nat["pw"]))
    train = sorted(Path(inp).rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
    tr = pd.read_parquet(train, columns=["ingest_lib", "inchikey14"])
    ex = tr.loc[tr["ingest_lib"] == "enveda-np-examples", "inchikey14"].dropna().unique()
    ex_pw = [pw_of[k] for k in ex if k in pw_of]
    base = nat["pw"].value_counts()
    K = len(base); N = len(ex_pw); T = float(base.sum())
    exc = pd.Series(ex_pw).value_counts() if N else pd.Series(dtype=float)
    enr = {}
    for p, b in base.items():
        f = (float(exc.get(p, 0)) + 1.0) / (N + K)
        g = (float(b) + 1.0) / (T + K)
        enr[p] = max(-2.0, min(2.0, math.log(f / g)))
    info = dict(path=str(npt[0]), pathway_col=pcol[0], table=len(pw_of), pathways=K, examples=int(len(ex)),
                examples_with_pathway=N, gate_ok=N >= 60,
                top=sorted(((round(v, 2), p, int(exc.get(p, 0))) for p, v in enr.items()), reverse=True)[:8])
    return pw_of, enr, info


def npp_reorder(cands, e, w=None):
    import math
    w = _NPP_W if w is None else w
    if len(cands) < 3:
        return list(cands)
    rest = list(range(1, len(cands)))
    sc = {i: -1.5 * math.log(i + 1) + w * (e[i] or 0.0) for i in rest}
    order = sorted(rest, key=lambda i: -sc[i])     # stable: ties keep the old order
    return [cands[0]] + [cands[i] for i in order]


def npp_run(work, inp, pipeline_done, enabled=True):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_NPP_VERSION, status="started", w=_NPP_W)
    target = Path(work) / "submission.csv"
    try:
        if not enabled:
            audit["status"] = "disabled"
        elif not pipeline_done:
            audit["status"] = "fast commit: original bytes kept"
        else:
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode("utf-8"), newline="")))
            if not rows or rows[0] != ["molecule_id", "smiles"]:
                raise ValueError("invalid submission header")
            lists = {r[0]: r[1].split(";") for r in rows[1:]}
            pw_of, enr, info = npp_table(inp)
            audit.update(info)
            if not info["gate_ok"]:
                audit["status"] = "gate failed: original bytes kept"
            else:
                key = ex_keyer() if "ex_keyer" in globals() else None
                if key is None:
                    from rdkit import Chem
                    def key(s):
                        try:
                            m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m else None
                        except Exception:
                            return None
                K = {}
                output = {}; known = 0
                for mid, cands in lists.items():
                    e = []
                    for s in cands:
                        if s not in K:
                            K[s] = key(s)
                        p = pw_of.get(K[s])
                        e.append(enr.get(p) if p is not None else None)
                    known += sum(x is not None for x in e)
                    output[mid] = npp_reorder(cands, e)
                changed = sum(output[m] != lists[m] for m in lists)
                top1 = sum(output[m][0] != lists[m][0] for m in lists)
                audit.update(molecules=len(lists), changed_lists=changed, top1_changed=top1, candidates_with_pathway=known)
                if top1:
                    raise RuntimeError("rank 1 moved")
                if changed:
                    stream = io.StringIO(newline="")
                    wr = csv.writer(stream, lineterminator="\n")
                    wr.writerow(["molecule_id", "smiles"])
                    wr.writerows((m, ";".join(output[m])) for m in lists)
                    after = stream.getvalue().encode("utf-8")
                    check = {r[0]: r[1].split(";") for r in list(csv.reader(io.StringIO(after.decode("utf-8"), newline="")))[1:]}
                    if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                        raise ValueError("candidate permutation check failed")
                    if target.read_bytes() != before:
                        raise RuntimeError("submission changed concurrently")
                    (Path(work) / "submission_pre_npp.csv").write_bytes(before)
                    tmp = target.with_name("submission.csv.npp_" + uuid.uuid4().hex)
                    with tmp.open("xb") as h:
                        h.write(after); h.flush(); os.fsync(h.fileno())
                    os.replace(tmp, target)
                audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / "npp_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    except Exception:
        pass
    return audit


if "ROOT" in globals():
    import json as _npp_json
    if bool(globals().get("PIPELINE_DONE")):
        _npp_audit = npp_run(str(ROOT), str(INPUT), True, enabled=_NPP_ON)
        print("[npp]", _npp_json.dumps(_npp_audit, default=str), flush=True)
    else:
        try:   # commit: self-test of the re-order, then build the table and report the gate statistics
            assert npp_reorder(list("abc"), [None, None, None]) == list("abc")
            assert npp_reorder(list("abcd"), [None, -2.0, None, 2.0], w=5.0)[0] == "a"
            assert npp_reorder(list("abcd"), [None, -2.0, None, 2.0], w=5.0)[1] == "d"
            _pw, _en, _info = npp_table(INPUT)
            print("[npp] commit dry run ok:", _npp_json.dumps(_info, default=str), flush=True)
        except Exception as _e:
            print("[npp] commit dry run FAILED:", repr(_e)[:400], flush=True)
