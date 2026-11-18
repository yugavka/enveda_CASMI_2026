# ── H-A-130 s5: P5 tail fix - Engine 1 parents "transformable first", new generated candidates on ranks 3-25 only ──
# Appended after the parent's last cell (FR 3-25 re-ranking) by scripts/build_p5tail_v1.py (cell version 1.0.0).
# The parent pipeline above runs unchanged; its final submission.csv is the parent list, and ranks 1-2 stay byte for byte.
# This cell reruns Engine 1 alone in its own process (scripts/p5tail_runner_v1.py, embedded below: the pinned frozen pipeline
# cells 2-38 without Engine 2 / PubChem / the read-only observer, then the unchanged cell 39) with one change: the analog list
# given to the generate step puts first the analogs whose mass gap to the query has a transform combination (H-A-130 s4 arm
# P5; 6 parents and the cap of 150 unchanged; the analog features are not reordered). Engine 1 rows generated from a parent
# outside the parent run's own six parents ("new") are inserted into the parent's final list at their tail rank = 2 + their
# position among the Engine 1 rows whose metric identity is not one of the final top 2 (the H-A-130 s4 tail-only rule, with
# the Engine 1 position used as the final position), only when that rank is <= 25 and the identity is computable and not yet
# in the list. The parent's guesses keep their order; the list is cut at 25.
# Safety: per-molecule checks (ranks 1-2 = parent bytes, parent order kept, inserted = new P5 rows, no duplicate identity), a
# time budget (the rerun's process group is killed at its deadline; the clock is checked again right before the file replace)
# and a session guard; any exception or failed check keeps the parent's submission.csv byte-identical and prints
# 'P5TAIL FAILED'. Fast commit (no pipeline answer): self-test, then the Engine 1 rerun on the pipeline's own 12-molecule smoke
# subset and a dry-run selection against the placeholder; submission.csv unchanged. Audit /kaggle/working/p5tail_audit.json.
# Names use the prefix _p5_.
import csv as _p5_csv, hashlib as _p5_hashlib, json as _p5_json, os as _p5_os, shutil as _p5_shutil, signal as _p5_signal
import subprocess as _p5_sp, sys as _p5_sys, time as _p5_time, traceback as _p5_tb
from pathlib import Path as _P5_Path

_P5_VERSION = '1.0.0'
_P5_RDKIT = '2026.03.3'         # the metric's pinned RDKit (solution key); any other version keeps the parent file
_P5_BUDGET_S = 5400.0           # whole step in the scoring run (rerun + merge); past it the parent file is kept
_P5_FAST_BUDGET_S = 1800.0      # fast commit: rerun on the smoke subset
_P5_SESSION_S = 8.6 * 3600      # session guard (seconds after NB_T0)
_P5_MERGE_S = 900.0             # kept free after the rerun's deadline for the merge and the write
_P5_CAP = 25
_P5_RUNNER = '"""P5 tail runner (H-A-130 s5), version 1.0.0 - the Engine 1 rerun behind the p5tail cell (scripts/build_p5tail_v1.py embeds\nthis file byte for byte; the cell writes it next to the notebook and runs it in its own process).\nIt executes the pinned frozen 0.465 pipeline (the parent\'s p2s_code/frozen_0465.ipynb, sha256 checked) code cells 2..38 in one\nscope from a fresh working directory - skipping cell 28 (read-only observer), 32 (Engine 2 subprocess) and 34 (PubChem\nsubprocess), whose outputs Engine 1 does not read (the H-A-130 s3/s4 replays) - and then the unchanged Engine 1 cell 39 once,\nwith ONE change: the analog list handed to Engine.generate is reordered \'transformable first\' (H-A-130 s4 arm P5 =\nscripts/h130_s4_e1_container_v1.py 1.1.0 reorder): analogs with sim >= gen_min_sim whose mass gap to the query has a\ncasmi.derive.matching_transforms combination (<= 2 steps, tol = max(gen_tol_da, target * ppm_win * 1e-6)) first, then the other\neligible analogs, then the rest, original order kept inside each group. gen_n_analog 6 and gen_max_total 150 are unchanged\n(asserted, config compared before/after) and the analog list used for features is not reordered (the engine keeps its own list).\nOutput (JSON, temp file + replace): per molecule the P5 Engine 1 BASE list (top 60 after the pool-popularity re-rank) as rows\n[smiles, engine key, generated flag (form \'|gen\'), new flag], the P6 parent set (first 6 eligible analogs in the original order),\nthe P5 parents, and the generated products [key, smiles, parent sid]. \'new\' = a BASE row whose key was generated from a parent\noutside the P6 parent set; the P6 generated list is the prefix of the P5 one (H-A-130 s4 verify: 173/173, 400/400), so these\nare exactly the candidates the parent never generated.\nUsage: python -B p5tail_runner.py <frozen.ipynb> <frozen sha256> <fresh work dir> <out.json>\nEnv (local replays only): P5TAIL_THREADS=n sets os.cpu_count and torch threads like the s3/s4 containers.\n"""\nimport hashlib\nimport json\nimport os\nimport sys\nimport time\nfrom pathlib import Path\n\nVERSION = \'1.0.0\'\nSKIP = (28, 32, 34)\nLAST = 39\n\n\ndef p5_order(analogs, min_sim, n_parent, transformable):\n    """\'Transformable first\' order of the analog list (P5). Returns (new list, P6 parents, P5 parents, n transformable)."""\n    el = [a for a in analogs if a[1] >= min_sim]\n    rest = [a for a in analogs if a[1] < min_sim]\n    tr = [bool(transformable(a)) for a in el]\n    new = [a for a, t in zip(el, tr) if t] + [a for a, t in zip(el, tr) if not t] + rest\n    p6 = [int(a[0]) for a in el][:n_parent]\n    p5 = [int(a[0]) for a in new if a[1] >= min_sim][:n_parent]\n    return new, p6, p5, int(sum(tr))\n\n\ndef new_keys(gen, p6):\n    """Keys generated from a parent outside the P6 parent set."""\n    s = set(int(x) for x in p6)\n    return {str(k) for k, _, p in gen if int(p) not in s}\n\n\ndef sha(p):\n    h = hashlib.sha256()\n    with Path(p).open(\'rb\') as f:\n        for b in iter(lambda: f.read(8 << 20), b\'\'):\n            h.update(b)\n    return h.hexdigest()\n\n\ndef main(argv):\n    t_start = time.time()\n    src, expected, wd, out = Path(argv[1]), argv[2], Path(argv[3]), Path(argv[4])\n    assert sha(src) == expected, \'P5TAIL: frozen pipeline source differs\'\n    assert not wd.exists() and not out.exists(), \'P5TAIL: fresh work dir and output required\'\n    threads = os.environ.get(\'P5TAIL_THREADS\')\n    if threads:\n        n_t = int(threads)\n        os.cpu_count = lambda: n_t\n    wd.mkdir(parents=True)\n    os.chdir(wd)\n    import torch\n    if threads:\n        torch.set_num_threads(int(threads))\n    from IPython.display import display\n    scope = {\'__name__\': \'__main__\', \'display\': display}\n    cells = json.loads(src.read_text(encoding=\'utf-8\'))[\'cells\']\n    code39, timings = None, {}\n    for i, c in enumerate(cells):\n        if c[\'cell_type\'] != \'code\' or i > LAST or i in SKIP:\n            continue\n        code = \'\'.join(c[\'source\'])\n        if i == LAST:\n            code39 = code\n            break\n        t = time.time()\n        print(f\'P5TAIL CELL {i} START\', flush=True)\n        exec(compile(code, f\'pipeline_cell_{i}\', \'exec\'), scope)\n        timings[str(i)] = round(time.time() - t, 1)\n        print(f\'P5TAIL CELL {i} DONE {timings[str(i)]}\', flush=True)\n    assert code39 is not None and \'BASE[mid] = (smis, keys, lib_max, scs, forms)\' in code39, \'P5TAIL: Engine 1 cell differs\'\n    import dataclasses\n    E, L, V0 = scope[\'E\'], scope[\'L\'], scope[\'V\']\n    ecfg = E.cfg\n    cfg0 = dataclasses.asdict(ecfg)\n    assert ecfg.generate and (ecfg.gen_n_analog, ecfg.gen_max_total) == (6, 150), (\'P5TAIL: generator setting\', cfg0)\n    from casmi import derive as dmod\n    orig_generate = E.generate\n    G = {}\n\n    def p5_generate(analogs, target, exclude_keys):\n        tol = max(ecfg.gen_tol_da, target * ecfg.ppm_win * 1e-6)\n\n        def transformable(a):\n            return dmod.matching_transforms(target - float(L.struct_mass[a[0]]), tol, 2)\n        new, p6, p5, n_tr = p5_order(analogs, ecfg.gen_min_sim, ecfg.gen_n_analog, transformable)\n        res = orig_generate(new, target, exclude_keys)\n        G.update(called=True, p6=p6, p5=p5, n_tr=n_tr, gen=[[str(g[\'key\']), str(g[\'smiles\']), int(g[\'parent\'])] for g in res])\n        return res\n    E.generate = p5_generate\n    REC = {}\n\n    class _V:\n        """Pass-through around the engine wrapper: same return value, records the generate step of each molecule."""\n        def __init__(self, v):\n            object.__setattr__(self, \'_v\', v)\n\n        def __getattr__(self, n):\n            return getattr(object.__getattribute__(self, \'_v\'), n)\n\n        def run(self, *a, **k):\n            G.clear()\n            try:\n                return object.__getattribute__(self, \'_v\').run(*a, **k)\n            finally:\n                REC[str(scope.get(\'mid\'))] = dict(G)\n    scope[\'V\'] = _V(V0)\n    t = time.time()\n    print(\'P5TAIL CELL 39 START (P5 order)\', flush=True)\n    exec(compile(code39, \'pipeline_cell_39_p5\', \'exec\'), scope)\n    timings[\'39\'] = round(time.time() - t, 1)\n    print(f\'P5TAIL CELL 39 DONE {timings["39"]}\', flush=True)\n    assert dataclasses.asdict(ecfg) == cfg0, \'P5TAIL: engine config changed\'\n    BASE = scope[\'BASE\']\n    mols, n_new_rows, n_changed = {}, 0, 0\n    for mid, v in BASE.items():\n        smis, keys, _, _, forms = v\n        r = REC.get(str(mid), {})\n        nk = new_keys(r.get(\'gen\', []), r.get(\'p6\', []))\n        rows = []\n        for s, k, f in zip(smis, keys, forms):\n            isg = str(f).endswith(\'|gen\')\n            rows.append([str(s), str(k), int(isg), int(str(k) in nk)])\n        n_new_rows += sum(x[3] for x in rows)\n        n_changed += int(r.get(\'p6\', [])[:6] != r.get(\'p5\', [])[:6])\n        mols[str(mid)] = dict(base=rows, p6=r.get(\'p6\', []), p5=r.get(\'p5\', []), n_tr=r.get(\'n_tr\'), gen=r.get(\'gen\', []),\n                              called=bool(r.get(\'called\')))\n    res = dict(version=VERSION, runner_sha256=sha(__file__), frozen_sha256=expected, is_rerun=bool(scope.get(\'IS_RERUN\')),\n               dev=str(scope.get(\'dev\')), n_err=int(scope.get(\'n_err\', -1)), molecules=len(mols), new_rows=n_new_rows,\n               parents_changed=n_changed, timings=timings, wall_s=round(time.time() - t_start, 1),\n               cfg={k: cfg0[k] for k in (\'generate\', \'gen_n_analog\', \'gen_max_total\', \'gen_min_sim\', \'gen_tol_da\', \'ppm_win\')},\n               molecules_data=mols)\n    tmp = Path(str(out) + \'.tmp\')\n    tmp.write_text(json.dumps(res), encoding=\'utf-8\')\n    os.replace(tmp, out)\n    print(\'P5TAIL RUNNER DONE\', json.dumps({k: res[k] for k in (\'molecules\', \'new_rows\', \'parents_changed\', \'n_err\', \'is_rerun\',\n                                                                \'dev\', \'wall_s\')}), flush=True)\n\n\nif __name__ == \'__main__\':\n    main(sys.argv)\n'
_P5_RUNNER_SHA256 = '39c0d4c0271b26c199f4831ec56921c9fbe3f609deade013d631d4ab4ed81df2'
_p5_ids = {}                    # stripped guess -> metric identity or None (cache)


def _p5_rdkit():
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    if rdkit.__version__ != _P5_RDKIT:
        raise RuntimeError(f'p5tail: RDKit {rdkit.__version__} is not the metric version {_P5_RDKIT}')
    return Chem, rdMolStandardize.TautomerEnumerator(), rdkit.__version__


def _p5_identity(s, chem, taut):
    """Metric identity of one guess: (heavy-atom composition, InChIKey14 after stereo removal and RDKit tautomer
    canonicalisation) - the key-hygiene logic of the dedup cell (D-A-457, D-A-542); None when it cannot be computed."""
    s = s.strip()
    if s in _p5_ids:
        return _p5_ids[s]
    v = None
    try:
        m = chem.MolFromSmiles(s)
        if m is not None:
            comp = {}
            for a in m.GetAtoms():
                if a.GetSymbol() != 'H':
                    comp[a.GetSymbol()] = comp.get(a.GetSymbol(), 0) + 1
            chem.RemoveStereochemistry(m)
            k = chem.MolToInchiKey(taut.Canonicalize(m))[:14]
            if k:
                v = (tuple(sorted(comp.items())), k)
    except Exception:
        v = None
    _p5_ids[s] = v
    return v


def _p5_tail(raw, b5, ident, cap=_P5_CAP):
    """One molecule: parent semicolon list + P5 Engine 1 rows [(smiles, is_new)] in Engine 1 order -> (new list string,
    [(final 1-based position, smiles)] inserted). Tail rank of a row = 2 + its position among the rows whose identity is not
    one of the parent's top 2; a new row is inserted at that rank when it is <= cap, its identity is computable and not in the
    list yet. Parent guesses keep their order, the list is cut at cap, ranks 1-2 never move."""
    toks = raw.split(';')
    if len(toks) < 2 or any(not t.strip() for t in toks):
        return raw, []
    last = max((i for i, (_, n) in enumerate(b5) if n), default=-1)
    if last < 0:                      # no new row: nothing to insert (identities not needed)
        return raw, []
    top = {ident(t) for t in toks[:2]} - {None}
    have = None                       # identities of the parent list, computed at the first possible insertion
    out, ins, j = list(toks), [], 0
    for smi, is_new in b5[:last + 1]:
        k = ident(smi)
        if k is not None and k in top:
            continue
        j += 1
        rank = 2 + j
        if rank > cap:
            break
        if not is_new or k is None:
            continue
        if have is None:
            have = {ident(t) for t in toks} - {None}
        if k in have:
            continue
        pos = min(rank, len(out) + 1)
        out.insert(pos - 1, smi)
        have.add(k)
        ins.append((pos, smi))
    if not ins:
        return raw, []
    return ';'.join(out[:cap]), ins


def _p5_check(old, new, ins, allowed, ident, cap=_P5_CAP):
    """Per-molecule rules: ranks 1-2 = parent bytes; inserted guesses at their positions (>= 3, increasing), each a new P5 row
    with a computable identity found once in the list; removing them gives a prefix of the parent list; length rule."""
    og, ng = old.split(';'), new.split(';')
    assert len(og) >= 2 and ng[:2] == og[:2], 'p5tail: rank 1-2 changed'
    assert 0 < len(ng) <= cap and all(t.strip() for t in ng), 'p5tail: list length or empty guess'
    pos = [p for p, _ in ins]
    assert ins and pos == sorted(set(pos)) and pos[0] >= 3 and pos[-1] <= len(ng), 'p5tail: insertion positions'
    assert all(ng[p - 1] == s and s in allowed for p, s in ins), 'p5tail: inserted guess is not a new P5 row at its position'
    rest = [t for i, t in enumerate(ng, 1) if i not in set(pos)]
    assert rest == og[:len(rest)], 'p5tail: parent guesses reordered'
    assert len(ng) == min(cap, len(og) + len(ins)), 'p5tail: list length differs'
    ks = [ident(t) for t in ng]
    for _, s in ins:
        k = ident(s)
        assert k is not None and ks.count(k) == 1, 'p5tail: inserted identity duplicated'


def _p5_read(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(_p5_csv.DictReader(f))
    assert rows and all(list(r) == ['molecule_id', 'smiles'] and r['smiles'] is not None for r in rows), \
        'p5tail: unexpected submission columns or a malformed row'
    ids = [r['molecule_id'] for r in rows]
    assert len(ids) == len(set(ids)), 'p5tail: duplicate molecule_id'
    assert all(r['smiles'].strip() for r in rows), 'p5tail: empty guess list'
    return ids, {r['molecule_id']: r['smiles'] for r in rows}


def _p5_write(path, ids, lists):
    """Same writer as the FR 3-25 cell (csv, header molecule_id,smiles, LF); returns the temp path."""
    tmp = str(path) + '.p5'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        wr = _p5_csv.writer(f, lineterminator='\n')
        wr.writerow(['molecule_id', 'smiles'])
        for m in ids:
            wr.writerow([m, lists[m]])
    return tmp


def _p5_runner_defs():
    """The embedded runner's definitions (its main() only runs as __main__)."""
    ns = {'__name__': 'p5tail_runner_defs'}
    exec(compile(_P5_RUNNER, 'p5tail_runner', 'exec'), ns)
    return ns


def _p5_selftest(ident):
    """Merge, check and P5-order invariants on fixed inputs (identities = official_metric with RDKit 2026.03.3)."""
    assert ident('CCO') == ident('OCC') == ((('C', 2), ('O', 1)), 'LFQSCWFLJHTTHZ'), 'p5tail selftest: identity'
    raw = 'CCO;CCN;CCC;CCCC;CCCCC'
    b5 = [('CCN', False), ('c1ccccc1', True), ('OCC', True), ('CCC', False), ('CC(C)C', True), ('CCCl', False)]
    new, ins = _p5_tail(raw, b5, ident)
    assert (new, ins) == ('CCO;CCN;c1ccccc1;CCC;CC(C)C;CCCC;CCCCC', [(3, 'c1ccccc1'), (5, 'CC(C)C')]), (new, ins)
    _p5_check(raw, new, ins, {'c1ccccc1', 'OCC', 'CC(C)C'}, ident)
    full = ';'.join('C' * i for i in range(1, 26))
    new, ins = _p5_tail(full, [('c1ccccc1', True)], ident)
    assert ins == [(3, 'c1ccccc1')] and new.split(';')[:3] == ['C', 'CC', 'c1ccccc1'] and len(new.split(';')) == 25 \
        and new.split(';')[-1] == 'C' * 24, 'p5tail selftest: cap'
    _p5_check(full, new, ins, {'c1ccccc1'}, ident)
    far = [('C' * i + 'O', False) for i in range(1, 24)] + [('c1ccccc1', True)]
    assert _p5_tail(full, far, ident) == (full, []), 'p5tail selftest: rank beyond 25'
    assert _p5_tail(raw, [('CCCC', True), ('C1CC', True), ('[CH2]', False)], ident) == (raw, []), 'present / no identity'
    assert _p5_tail('CCO', [('c1ccccc1', True)], ident) == ('CCO', []), 'p5tail selftest: short list'
    assert _p5_tail('CCO;CCN', [('c1ccccc1', True)], ident) == ('CCO;CCN;c1ccccc1', [(3, 'c1ccccc1')]), 'short append'
    for o, n, i, a in ((raw, 'CCN;CCO;c1ccccc1;CCC;CCCC', [(3, 'c1ccccc1')], {'c1ccccc1'}),
                       (raw, 'CCO;CCN;c1ccccc1;CCC;CCCC;CCCCC', [(3, 'c1ccccc1')], set()),
                       (raw, 'CCO;CCN;c1ccccc1;CCCC;CCC;CCCCC', [(3, 'c1ccccc1')], {'c1ccccc1'}),
                       (raw, 'CCO;CCN;OCC;CCC;CCCC;CCCCC', [(3, 'OCC')], {'OCC'}),
                       (raw, 'CCO;c1ccccc1;CCN;CCC;CCCC;CCCCC', [(2, 'c1ccccc1')], {'c1ccccc1'})):
        try:
            _p5_check(o, n, i, a, ident)
        except AssertionError:
            continue
        raise AssertionError('p5tail selftest: a broken merge passed the check')
    rd = _p5_runner_defs()
    an = [(1, .9, 0, 0), (2, .8, 0, 0), (3, .7, 0, 0), (4, .6, 0, 0), (5, .5, 0, 0), (6, .4, 0, 0), (7, .35, 0, 0), (8, .32, 0, 0),
          (9, .2, 0, 0)]
    order, p6, p5, n_tr = rd['p5_order'](an, 0.3, 6, lambda a: a[0] in (3, 7, 8, 9))
    assert [a[0] for a in order] == [3, 7, 8, 1, 2, 4, 5, 6, 9] and p6 == [1, 2, 3, 4, 5, 6] and p5 == [3, 7, 8, 1, 2, 4] \
        and n_tr == 3, 'p5tail selftest: P5 order'
    assert rd['new_keys']([['a', 's', 3], ['b', 's', 7], ['c', 's', 8]], p6) == {'b', 'c'}, 'p5tail selftest: new keys'
    return 'passed'


def _p5_rerun(deadline, root):
    """Engine 1 P5 rerun in its own process (group); killed at the deadline. Returns the runner's JSON."""
    root = _P5_Path(root)
    code, out, log = root / 'p5tail_runner.py', root / 'p5tail_e1.json', root / 'p5tail_runner.log'
    work = _P5_Path('/tmp') / f'p5tail_e1_{_p5_os.getpid()}_{int(_p5_time.time())}'
    assert not out.exists() and not work.exists(), 'p5tail: Engine 1 output or work folder exists already'
    code.write_bytes(_P5_RUNNER.encode('utf-8'))
    assert _p5_hashlib.sha256(code.read_bytes()).hexdigest() == _P5_RUNNER_SHA256, 'p5tail: runner source differs'
    left = deadline - _p5_time.monotonic()
    if left < 120:
        raise TimeoutError('p5tail: no time left for the Engine 1 rerun')
    env = {**_p5_os.environ, 'PYTHONHASHSEED': '0', 'PYTHONUNBUFFERED': '1'}
    env.pop('INC_PANEL', None)
    try:
        with open(log, 'w') as fh:
            kw = dict(start_new_session=True) if _p5_os.name == 'posix' else {}
            proc = _p5_sp.Popen([_p5_sys.executable, '-B', str(code), str(FROZEN), FROZEN_SHA256, str(work), str(out)],
                                cwd=str(root), env=env, stdout=fh, stderr=_p5_sp.STDOUT, **kw)
            try:
                rc = proc.wait(timeout=left)
            except _p5_sp.TimeoutExpired:
                try:
                    if hasattr(_p5_os, 'killpg'):
                        _p5_os.killpg(proc.pid, _p5_signal.SIGKILL)
                    else:
                        proc.kill()
                finally:
                    proc.wait()
                raise TimeoutError('p5tail: Engine 1 rerun passed its deadline (process group killed)')
    finally:
        _p5_shutil.rmtree(work, ignore_errors=True)
    if rc != 0:
        raise RuntimeError(f'p5tail: Engine 1 rerun exit code {rc} (log {log})')
    res = _p5_json.loads(out.read_text(encoding='utf-8'))
    assert res.get('runner_sha256') == _P5_RUNNER_SHA256 and res.get('frozen_sha256') == FROZEN_SHA256, \
        'p5tail: runner output provenance differs'
    assert res.get('molecules') == len(res.get('molecules_data') or {}) and \
        (res['cfg'].get('gen_n_analog'), res['cfg'].get('gen_max_total')) == (6, 150), 'p5tail: runner output incomplete'
    return res


def _p5_select(mids, raw, e1, ident, deadline=None):
    """Merge every molecule with its Engine 1 rows (molecules without rows stay as they are); returns (lists, counts)."""
    data = e1['molecules_data']
    out, n = {}, dict(molecules=len(mids), with_rerun=0, new_rows=0, parents_changed=0, molecules_changed=0, inserted=0,
                      inserted_rank3=0, inserted_rank4_10=0, inserted_rank11_25=0, max_inserted=0)
    for m in mids:
        if deadline is not None and _p5_time.monotonic() > deadline:
            raise TimeoutError('p5tail: time budget exceeded in the merge')
        d = data.get(m)
        if d is None:
            out[m] = raw[m]
            continue
        rows = d['base']
        assert isinstance(rows, list) and all(isinstance(r, list) and len(r) == 4 for r in rows), 'p5tail: malformed Engine 1 rows'
        b5 = [(str(r[0]), bool(r[3])) for r in rows]
        allowed = {str(r[0]) for r in rows if r[3]}
        n['with_rerun'] += 1
        n['new_rows'] += len(allowed)
        n['parents_changed'] += int(list(d.get('p6') or [])[:6] != list(d.get('p5') or [])[:6])
        x, ins = _p5_tail(raw[m], b5, ident)
        if ins:
            _p5_check(raw[m], x, ins, allowed, ident)
            n['molecules_changed'] += 1
            n['inserted'] += len(ins)
            n['inserted_rank3'] += sum(1 for p, _ in ins if p == 3)
            n['inserted_rank4_10'] += sum(1 for p, _ in ins if 4 <= p <= 10)
            n['inserted_rank11_25'] += sum(1 for p, _ in ins if p >= 11)
            n['max_inserted'] = max(n['max_inserted'], len(ins))
        else:
            assert x == raw[m], 'p5tail: unchanged list differs'
        out[m] = x
    n['identities'] = len(_p5_ids)
    return out, n


# ---- run (everything above is definitions) ----
_p5_audit = dict(item='H-A-130 s5 P5 tail fix (new generated candidates on ranks 3-25 only)', cell_version=_P5_VERSION,
                 status='not started', budget_s=_P5_BUDGET_S, rdkit=None, runner_sha256=_P5_RUNNER_SHA256)
globals().pop('_p5_parent_bytes', None)
_p5_t0 = _p5_time.monotonic()
_p5_root = _P5_Path(globals().get('ROOT', '/kaggle/working'))
_p5_sub = _p5_root / 'submission.csv'
try:
    _p5_f3 = globals().get('_f3_audit')
    _p5_audit['fr3to25_status'] = _p5_f3.get('status') if isinstance(_p5_f3, dict) else None
    _p5_chem, _p5_taut, _p5_audit['rdkit'] = _p5_rdkit()
    _p5_ident = lambda s: _p5_identity(s, _p5_chem, _p5_taut)
    _p5_audit['selftest'] = _p5_selftest(_p5_ident)
    _p5_mids, _p5_raw = _p5_read(_p5_sub)
    _p5_audit['molecules'] = len(_p5_mids)
    _p5_session_left = None
    if isinstance(globals().get('NB_T0'), (int, float)):
        _p5_session_left = _P5_SESSION_S - (_p5_time.time() - NB_T0)
    if globals().get('PIPELINE_DONE'):
        _p5_parent_bytes = _p5_sub.read_bytes()
        _p5_audit['input_sha256'] = _p5_hashlib.sha256(_p5_parent_bytes).hexdigest()
        _p5_allow = _P5_BUDGET_S if _p5_session_left is None else min(_P5_BUDGET_S, _p5_session_left)
        _p5_audit['seconds_allowed'] = round(_p5_allow, 1)
        if _p5_allow < 600:
            raise TimeoutError('p5tail: session-time guard')
        _p5_deadline = _p5_t0 + _p5_allow
        _p5_e1 = _p5_rerun(_p5_deadline - _P5_MERGE_S, _p5_root)
        _p5_audit['rerun'] = {k: _p5_e1.get(k) for k in ('molecules', 'new_rows', 'parents_changed', 'n_err', 'is_rerun', 'dev',
                                                         'wall_s', 'timings')}
        assert set(_p5_e1['molecules_data']) == set(_p5_mids), 'p5tail: Engine 1 rerun molecules differ from the submission'
        assert bool(_p5_e1.get('is_rerun')) == bool(globals().get('IS_RERUN')), 'p5tail: Engine 1 rerun mode differs'
        _p5_new, _p5_audit['counts'] = _p5_select(_p5_mids, _p5_raw, _p5_e1, _p5_ident, _p5_deadline)
        if _p5_audit['counts']['molecules_changed']:
            _p5_tmp = _p5_write(_p5_sub, _p5_mids, _p5_new)
            _p5_mids2, _p5_back = _p5_read(_p5_tmp)
            assert _p5_mids2 == _p5_mids and _p5_back == _p5_new, 'p5tail: written file differs'
            _p5_tmp_bytes = _P5_Path(_p5_tmp).read_bytes()
            if _p5_time.monotonic() > _p5_deadline:
                raise TimeoutError('p5tail: time budget exceeded before the file replace')
            _p5_os.replace(_p5_tmp, _p5_sub)
            assert _p5_sub.read_bytes() == _p5_tmp_bytes, 'p5tail: replaced file differs'
        _p5_audit.update(status='applied' if _p5_audit['counts']['molecules_changed'] else 'applied: nothing to insert, file untouched',
                         output_sha256=_p5_hashlib.sha256(_p5_sub.read_bytes()).hexdigest())
    elif not globals().get('IS_RERUN'):
        _p5_before = _p5_sub.read_bytes()
        _p5_allow = _P5_FAST_BUDGET_S if _p5_session_left is None else min(_P5_FAST_BUDGET_S, _p5_session_left)
        _p5_audit['seconds_allowed'] = round(_p5_allow, 1)
        if _p5_allow < 600:
            raise TimeoutError('p5tail: session-time guard (fast commit)')
        _p5_deadline = _p5_t0 + _p5_allow
        _p5_e1 = _p5_rerun(_p5_deadline - 60, _p5_root)
        _p5_audit['rerun'] = {k: _p5_e1.get(k) for k in ('molecules', 'new_rows', 'parents_changed', 'n_err', 'is_rerun', 'dev',
                                                         'wall_s', 'timings')}
        _p5_sm = [m for m in _p5_mids if m in _p5_e1['molecules_data']]
        assert _p5_sm and len(_p5_sm) == _p5_e1['molecules'], 'p5tail: smoke molecules not in the placeholder'
        _p5_x, _p5_audit['selection'] = _p5_select(_p5_sm, _p5_raw, _p5_e1, _p5_ident, _p5_deadline)
        assert _p5_sub.read_bytes() == _p5_before, 'p5tail: fast commit changed submission.csv'
        _p5_audit.update(status='fast commit: self-test and selection only, submission.csv unchanged',
                         output_sha256=_p5_hashlib.sha256(_p5_before).hexdigest())
    else:
        _p5_audit['status'] = 'parent file kept: no pipeline answer in a scoring run'
except Exception as _p5_exc:
    _p5_tb.print_exc()
    _p5_audit.update(status='parent file kept after an error', exception=repr(_p5_exc)[:500])
    try:  # the parent's exact bytes if anything was replaced before the failure; never leave the temp file
        if '_p5_parent_bytes' in globals() and _p5_sub.read_bytes() != _p5_parent_bytes:
            _p5_sub.write_bytes(_p5_parent_bytes)
            _p5_audit['restored_parent_bytes'] = True
        if _p5_os.path.exists(str(_p5_sub) + '.p5'):
            _p5_os.remove(str(_p5_sub) + '.p5')
    except Exception as _p5_exc2:
        _p5_audit['restore_error'] = repr(_p5_exc2)[:300]
    print('P5TAIL FAILED', repr(_p5_exc)[:300], flush=True)
_p5_audit['total_s'] = round(_p5_time.monotonic() - _p5_t0, 1)
try:
    (_p5_root / 'p5tail_audit.json').write_text(_p5_json.dumps(_p5_audit, indent=1, default=str), encoding='utf-8')
except Exception:
    pass
try:
    print('[p5tail]', _p5_json.dumps({k: _p5_audit.get(k) for k in ('status', 'rdkit', 'fr3to25_status', 'selftest', 'rerun',
                                                                    'counts', 'selection', 'total_s', 'exception')}, default=str))
except Exception:
    pass
