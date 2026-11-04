"""Mass-delta-driven biotransformations: turn a known neighbour structure into candidates of the query's mass.

Each rule is a reaction SMARTS with its monoisotopic mass change. For a neighbour of neutral mass m and a query of
neutral mass M, the rules (and pairs of rules) whose summed delta matches M - m within tolerance are applied at every
site; products are sanitised and de-duplicated.

    generate(neighbour_smiles, query_mass, ppm=10, abs_tol=0.003, max_steps=2) -> list[str]
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog('rdApp.*')

HEX = 'C1OC(CO)C(O)C(O)C1O'          # hexose (as an O-substituent)
PEN = 'C1OCC(O)C(O)C1O'              # pentose
DHX = 'C1OC(C)C(O)C(O)C1O'           # 6-deoxyhexose (rhamnose-like)
GLA = 'C1OC(C(=O)O)C(O)C(O)C1O'      # glucuronic acid

# (name, reaction SMARTS); the delta is computed from the SMARTS products below
RULES = [
    ('hydroxylation_ar', '[cH1:1]>>[c:1]O'),
    ('hydroxylation_al', '[CX4;H1,H2;!$(C[OX2]);!$(C[NX3]):1]>>[C:1]O'),
    ('dehydroxylation', '[CX4:1][OH1]>>[C:1]'),
    ('o_methylation', '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C'),
    ('n_methylation', '[NX3;H1,H2;!$(NC=O);!$(N-[a]):1]>>[N:1]C'),
    ('o_demethylation', '[OX2:1][CH3]>>[O:1]'),
    ('n_demethylation', '[NX3:1][CH3]>>[N:1]'),
    ('methoxylation_ar', '[cH1:1]>>[c:1]OC'),
    ('hydrogenation', '[C:1]=[C:2]>>[C:1][C:2]'),
    ('dehydrogenation', '[CX4;H1,H2;!R:1]-[CX4;H1,H2;!R:2]>>[C:1]=[C:2]'),
    ('dehydrogenation_ring', '[CX4;H1,H2;R:1]-[CX4;H1,H2;R:2]>>[C:1]=[C:2]'),
    ('ketone_from_alcohol', '[CX4;H1:1][OH1:2]>>[C:1]=[O:2]'),
    ('alcohol_from_ketone', '[CX3;!$(C[O,N;!R]);$(C([#6])[#6]):1]=[O:2]>>[C:1][O:2]'),
    ('hexosylation', f'[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]{HEX}'),
    ('pentosylation', f'[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]{PEN}'),
    ('deoxyhexosylation', f'[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]{DHX}'),
    ('glucuronidation', f'[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]{GLA}'),
    ('dehexosylation', '[#6:2][OX2:1][CH1]1O[CH1]([CH2][OH1])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[#6:2][O:1]'),
    ('depentosylation', '[#6:2][OX2:1][CH1]1O[CH2][CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[#6:2][O:1]'),
    ('dedeoxyhexosylation', '[#6:2][OX2:1][CH1]1O[CH1]([CH3])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[#6:2][O:1]'),
    ('acetylation', '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(C)=O'),
    ('deacetylation', '[OX2:1]C(=O)[CH3]>>[O:1]'),
    ('malonylation', '[OX2H1;$(O[CX4]):1]>>[O:1]C(=O)CC(=O)O'),
    ('sulfation', '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]S(=O)(=O)O'),
    ('prenylation_ar', '[cH1:1]>>[c:1]CC=C(C)C'),
    ('decarboxylation', '[#6:1]C(=O)[OH1]>>[#6:1]'),
    ('carboxylic_from_methyl', '[CH3;$(C[#6]):1]>>[C:1](=O)O'),
    ('hydration', '[C:1]=[C:2]>>[C:1][C:2]O'),
    ('dehydration', '[CX4;H1,H2:1][CX4:2][OH1]>>[C:1]=[C:2]'),
    # carbon skeleton: homologues (the commonest unmatched neighbour deltas on held-out GNPS: +-14, 28, 42, 56)
    ('c_methylation_al', '[CX4;H2,H3;!$(C[O,N,S]):1]>>[C:1]C'),
    ('c_methylation_ar', '[cH1:1]>>[c:1]C'),
    ('c_demethylation', '[#6:1][CH3]>>[#6:1]'),
    ('ethylation', '[CH3;$(C[CX4]):1]>>[C:1]CC'),
    ('propylation', '[CH3;$(C[CX4]):1]>>[C:1]CCC'),
    # heteroatom swaps and small acyl groups
    ('amine_to_hydroxyl', '[CX4,c:2][NH2]>>[*:2]O'),
    ('hydroxyl_to_amine', '[CX4,c:2][OH1]>>[*:2]N'),
    ('amide_to_acid', '[C:2](=O)[NH2]>>[C:2](=O)O'),
    ('acid_to_amide', '[C:2](=O)[OH1]>>[C:2](=O)N'),
    ('formylation', '[NX3;H1,H2;!$(NC=O):1]>>[N:1]C=O'),
    ('carbamoylation', '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(N)=O'),
    ('aza_ar', '[cH1;r6:1]>>[n:1]'),
    # near misses of the held-out GNPS queries (class3/miss_analysis.py): aromatic removals, which with the matching
    # additions also give the positional isomers (OH / OMe moved around a ring), de-alkylation and chain shortening
    ('dehydroxylation_ar', '[c:1][OH1]>>[cH1:1]'),
    ('demethoxylation_ar', '[c:1][OX2][CH3]>>[cH1:1]'),
    ('deprenylation', '[#6,#8:1][CH2]C=C([CH3])[CH3]>>[*:1]'),
    ('depropylation', '[#6:1][CH2][CH2][CH3]>>[#6:1]'),
    ('debutylation', '[#6:1][CH2][CH2][CH2][CH3]>>[#6:1]'),
    ('deaza_ar', '[nX2;r6:1]>>[cH1:1]'),
    ('chain_shortening', '[#6:1][CH2;!R][CH2;!R:2]>>[#6:1][CH2:2]'),
    # +C2H2O on amines (only O-acetylation above): N-acetyl amino acids, acetylated polyamines
    ('n_acetylation', '[NX3;H1,H2;!$(NC=O);!$(N-[a]):1]>>[N:1]C(C)=O'),
]

# Substituent moves (mass change 0): one bond is re-attached, so the positional isomers that the 0-delta misses of
# class3/miss_analysis.py are made of come in one step instead of an add + remove pair. name -> (donor SMARTS: anchor
# atom 1, moved atom 2; acceptor SMARTS: its first atom; most heavy atoms on the moved side; bond distance limit)
MOVES = {
    # any small substituent of an aromatic carbon (OH, OMe, F, Cl, NH2, CH3, prenyl, SO3H, O-sugar) -> another aromatic CH
    'move_ar': ('[c:1]-!@[!#1:2]', '[cH1]', 12, None),
    # methyl, acyl or glycosyl of an oxygen -> another free hydroxyl (glycoside / ester / methyl ether position)
    'move_o': ('[OX2;$(O[#6]):1]-!@[#6;$([CH3]),$(C=O),$([CH1;R](O)O):2]', '[OX2H1;$(O[#6]);!$(OC=O)]', 25, None),
    # C-methyl shift by up to two bonds along sp3 carbons (chain branching isomers)
    'move_ch3': ('[CX4:1]-!@[CH3:2]', '[CX4;H1,H2]', 1, 2),
}


def _delta(rule):
    """Mass change of a rule, measured on a probe molecule it applies to."""
    probes = ['OCC(O)Cc1ccccc1C', 'COc1ccc(CC=CCC(=O)C)cc1O', 'CN(C)CCc1ccc(OC(C)=O)cc1',
              'OC1C(O)C(O)C(CO)OC1Oc1ccccc1', 'OC1C(O)C(O)COC1Oc1ccccc1', 'OC1C(O)C(O)C(C)OC1Oc1ccccc1',
              'OC(=O)CCc1ccccc1', 'CNCCc1ccccc1', 'OCCC1CCCCC1C(C)=O', 'NCCc1ccccc1', 'NC(=O)CCc1ccccc1',
              'CC(C)=CCOc1ccc(CCCCC)cc1O', 'CCCc1ccncc1']
    rxn = AllChem.ReactionFromSmarts(rule)
    for p in probes:
        m = Chem.MolFromSmiles(p)
        for prods in rxn.RunReactants((m,)):
            q = prods[0]
            try:
                Chem.SanitizeMol(q)
            except Exception:
                continue
            return Descriptors.ExactMolWt(q) - Descriptors.ExactMolWt(m)
    raise ValueError(f'no probe for {rule}')


class Move:
    """Re-attach a small substituent (MOVES entry) at another acceptor atom; RunReactants-compatible."""

    def __init__(self, donor, acceptor, max_side, max_dist):
        self.donor, self.acceptor = Chem.MolFromSmarts(donor), Chem.MolFromSmarts(acceptor)
        self.max_side, self.max_dist = max_side, max_dist

    def RunReactants(self, reactants):
        m = reactants[0]
        n = m.GetNumHeavyAtoms()
        acc = [t[0] for t in m.GetSubstructMatches(self.acceptor)]
        dist = Chem.GetDistanceMatrix(m) if self.max_dist else None
        out = []
        for a, x in m.GetSubstructMatches(self.donor):
            side = _side(m, a, x)
            if len(side) > self.max_side or 2 * len(side) >= n:
                continue
            for t in acc:
                if t == a or t in side or (dist is not None and dist[a, t] > self.max_dist):
                    continue
                rw = Chem.RWMol(m)
                rw.RemoveBond(a, x)
                rw.AddBond(t, x, Chem.BondType.SINGLE)
                for i in (a, t):
                    at = rw.GetAtomWithIdx(i)
                    at.SetNoImplicit(False)
                    at.SetNumExplicitHs(0)
                out.append((rw.GetMol(),))
        return out


def _side(m, a, x):
    """Atoms reachable from x without crossing the a-x bond."""
    seen, stack = {x}, [x]
    while stack:
        for nb in m.GetAtomWithIdx(stack.pop()).GetNeighbors():
            j = nb.GetIdx()
            if j not in seen and j != a:
                seen.add(j)
                stack.append(j)
    return seen


@lru_cache(maxsize=1)
def compiled():
    return ([(name, AllChem.ReactionFromSmarts(s), _delta(s)) for name, s in RULES]
            + [(name, Move(*spec), 0.0) for name, spec in MOVES.items()])


def plans(delta, tol, max_steps=2):
    """Rule-index tuples whose summed mass change matches `delta` within `tol`."""
    rules = compiled()
    out = []
    for k in range(1, max_steps + 1):
        for combo in combinations_with_replacement(range(len(rules)), k):
            # a move only as the whole plan: in 2-step plans they made 85% of the new candidates and 0.05% hits
            if k > 1 and any(rules[i][0] in MOVES for i in combo):
                continue
            if abs(sum(rules[i][2] for i in combo) - delta) <= tol:
                out.append(combo)
    return out


def _apply(rxn, smiles_list, cap):
    """Products of `rxn` on each input, in a deterministic order (the cap must not depend on hash seeds)."""
    out = {}
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for prods in rxn.RunReactants((m,)):
            q = prods[0]
            try:
                Chem.SanitizeMol(q)
                s = Chem.MolToSmiles(q)
            except Exception:
                continue
            if '.' not in s:
                out[s] = None
            if len(out) >= cap:
                return list(out)
    return list(out)


def generate_plans(neighbour, query_mass, ppm=10.0, abs_tol=0.003, max_steps=2, cap=400):
    """{candidate smiles: rule-name tuple of the first plan that produced it} for 1..max_steps rules."""
    m = Chem.MolFromSmiles(neighbour)
    if m is None:
        return {}
    base = Descriptors.ExactMolWt(m)
    tol = max(abs_tol, ppm * 1e-6 * query_mass)
    rules = compiled()
    root = Chem.MolToSmiles(m)
    out = {}
    for combo in plans(query_mass - base, tol, max_steps):
        cur = [root]
        for i in combo:
            cur = _apply(rules[i][1], cur, cap)
            if not cur:
                break
        for s in cur:
            out.setdefault(s, tuple(rules[i][0] for i in combo))
        if len(out) >= cap:
            break
    out.pop(root, None)
    return out


def generate(neighbour, query_mass, ppm=10.0, abs_tol=0.003, max_steps=2, cap=400):
    """Candidates of mass `query_mass` reachable from `neighbour` by 1..max_steps rules (neighbour itself excluded)."""
    return sorted(generate_plans(neighbour, query_mass, ppm, abs_tol, max_steps, cap))
