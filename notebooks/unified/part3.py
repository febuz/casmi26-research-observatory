# Cells 30-45: M7 (generative engine), M8 and M9 (slots)
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# =============================================================== M7 (30-37)
md(r"""
## M7 Generative Chemical Space Engine (cells 30-37)
**Multidimensional constraint-driven molecular discovery**, not feature engineering. Every candidate, retrieved or generated,
is evaluated on six constraint dimensions and each dimension returns a status:

| Dim | Constraint | Source of evidence |
|---|---|---|
| `chem` | elements, formula/mass window, valence (RDKit sanitisation), charge, topology (one fragment) | M1 mass error, RDKit |
| `phys` | conformers, MMFF energy proxy, protonation/adduct plausibility, solvation/pH hooks | M6 |
| `quant` | electrons, spin, orbitals, bond-dissociation | xtb hook; **UNKNOWN** when absent |
| `struct` | ring strain, unspecified stereocentres, structural variants | RDKit |
| `biosyn` | biosynthetic and taxonomic plausibility | M3 (+ BIO lane) |
| `spec` | precursor and fragment agreement | M1, M5 |

Statuses `HARD_PASS`, `HARD_FAIL`, `SOFT_PENALTY`, `UNKNOWN` are preserved. Combination rule: any `HARD_FAIL` wins, then
`SOFT_PENALTY`, then `HARD_PASS`; `UNKNOWN` never fails a candidate. M7 works with M5 and M6 (through `upstream`) and hands its
candidates to Atlas Fusion (cells 50-53). Generation: formula/mass-constrained biochemical tailoring operators applied to seed
molecules. This is a proposed architecture; its real-data value is **not yet validated**.
""")
code(r"""
# Cell 31: constraint algebra and dimension registry
DIM_FUNCS: Dict[str, Callable] = {}
def dimension(name):
    def deco(fn): DIM_FUNCS[name] = fn; return fn
    return deco
def col(res, name):
    return res.X[:, res.names.index(name)].toarray().ravel() if res is not None and name in res.names else None
def unknown_dim(P): return np.zeros(P, np.int8), np.zeros(P, np.float32)
ALLOWED_ELEMENTS = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Se", "B", "Si"}
""")
code(r"""
# Cell 32: chemical validity dimension
@dimension("chem")
def dim_chem(pairs, upstream):
    P = len(pairs); st = np.full(P, int(Status.HARD_PASS), np.int8); pen = np.zeros(P, np.float32)
    ppm_err = col(upstream.get("M1"), "abs_ppm")
    for i, key in enumerate(pairs.mol_key):
        m = MOL[key]["mol"]
        bad = (len(Chem.GetMolFrags(m)) != 1                                   # topology: single connected component
               or sum(a.GetFormalCharge() for a in m.GetAtoms()) != 0         # net charge of the neutral
               or any(a.GetSymbol() not in ALLOWED_ELEMENTS for a in m.GetAtoms()))
        if bad or (ppm_err is not None and ppm_err[i] > CFG["ppm_hard"]): st[i] = Status.HARD_FAIL
        elif ppm_err is None: st[i] = Status.UNKNOWN
    return st, pen
""")
code(r"""
# Cell 33: physical and quantum dimensions
@dimension("phys")
def dim_phys(pairs, upstream):
    r = upstream.get("M6")
    if r is None: return unknown_dim(len(pairs))
    ok, conf = col(r, "adduct_ok"), col(r, "conf_ok"); st = np.where(ok == 0, int(Status.SOFT_PENALTY), np.where(conf == 0, int(Status.UNKNOWN), int(Status.HARD_PASS))).astype(np.int8)
    return st, (ok == 0).astype(np.float32)

@dimension("quant")
def dim_quant(pairs, upstream):
    if not QUANTUM_AVAILABLE: return unknown_dim(len(pairs))          # declared UNKNOWN, never guessed
    raise NotImplementedError("map quantum_descriptors() (gap, spin, BDE) to statuses once xtb integration exists")
""")
code(r"""
# Cell 34: structural, biosynthetic and spectrometric dimensions
_SMALL_RING = Chem.MolFromSmarts("[r3,r4]")
@dimension("struct")
def dim_struct(pairs, upstream):
    P = len(pairs); st = np.zeros(P, np.int8); pen = np.zeros(P, np.float32)
    for i, key in enumerate(pairs.mol_key):
        n = len(MOL[key]["mol"].GetSubstructMatches(_SMALL_RING))
        if n > 4: st[i] = Status.SOFT_PENALTY; pen[i] = min(n / 8.0, 1.0)            # strained polycycles
    return st, pen

@dimension("biosyn")
def dim_biosyn(pairs, upstream):
    r = upstream.get("M3")
    return unknown_dim(len(pairs)) if r is None else (r.status.copy(), r.penalty.copy())

@dimension("spec")
def dim_spec(pairs, upstream):
    sts = [upstream[m] for m in ("M1", "M5") if m in upstream]
    if not sts: return unknown_dim(len(pairs))
    st = combine_status(np.stack([s.status for s in sts])); st[st == Status.HARD_FAIL] = Status.SOFT_PENALTY   # hard mass failure is charged to `chem`
    return st, np.maximum.reduce([s.penalty for s in sts])
""")
code(r"""
# Cell 35: generation operators (biochemical tailoring as reaction SMARTS)
OPS = {
 "hydroxylation_aromatic": "[cH:1]>>[c:1]O",
 "hydroxylation_aliphatic": "[CX4;H2,H3:1]>>[C:1]O",
 "O_methylation": "[OX2H:1]>>[O:1]C",
 "N_methylation": "[NX3;H2,H1;!$(NC=O):1]>>[N:1]C",
 "O_acetylation": "[OX2H:1]>>[O:1]C(C)=O",
 "O_glucosylation": "[OX2H:1]>>[O:1]C1OC(CO)C(O)C(O)C1O",
 "O_demethylation": "[OX2:1][CH3]>>[OH:1]",
 "deacetylation": "[OX2:1]C(C)=O>>[OH:1]",
}
_RXN = {k: AllChem.ReactionFromSmarts(v) for k, v in OPS.items()}
GENERATED: Dict[str, Tuple[str, tuple]] = {}            # key -> (seed key, operator chain)

def apply_ops(key):
    out = []
    for name, rxn in _RXN.items():
        seen = set()
        for prods in rxn.RunReactants((MOL[key]["mol"],)):
            try:
                p = prods[0]; Chem.SanitizeMol(p); s = Chem.MolToSmiles(p)
            except Exception: continue
            if s in seen: continue
            seen.add(s); out.append((name, s))
    return out
""")
code(r"""
# Cell 36: generate-and-filter loop under a mass constraint (budgeted, deterministic)
def generate(seed_keys, target_mass, tol_ppm=None, max_steps=2, max_frontier=300):
    tol = CFG["ppm_hard"] if tol_ppm is None else tol_ppm
    frontier = [(k, ()) for k in sorted(set(seed_keys))]; visited = set(seed_keys); hits = []
    for _ in range(max_steps):
        nxt = []
        for k, chain in frontier:
            for op, smi in apply_ops(k):
                m = Chem.MolFromSmiles(smi)
                if m is None: continue
                nk = register_molecule(smi)
                if nk is None or nk in visited: continue
                visited.add(nk); nxt.append((nk, chain + (op,)))
                if abs(ppm(MOL[nk]["mass"], target_mass)) <= tol:
                    hits.append(nk); GENERATED.setdefault(nk, (k, chain + (op,)))
        frontier = sorted(nxt)[:max_frontier]
    return sorted(set(hits))

def expand_pairs(pairs, upstream_m1=None, n_seeds=3, max_new=10):
    # add generated candidates to every list (label from truth_key when known)
    rows = []
    for sid in pairs.spectra():
        ix = np.where(pairs.spec_id == sid)[0]; rec = SPECTRA[sid]; tm = neutral_mass(rec.precursor_mz, rec.adduct)
        have = set(pairs.mol_key[ix].tolist())
        seeds = sorted(have, key=lambda k: abs(MOL[k]["mass"] - tm))[:n_seeds]
        new = [k for k in generate(seeds, tm) if k not in have][:max_new]
        truth = pairs.truth_key[ix[0]] if pairs.truth_key is not None else None
        rows += [(sid, k, int(k == truth) if truth is not None else 0, truth) for k in new]
    if not rows: return pairs
    df = pd.DataFrame(rows, columns=["spec_id", "mol_key", "label", "truth_key"])
    cat = lambda a, b: np.concatenate([a, b.astype(object)])
    out = PairTable(cat(pairs.spec_id, df.spec_id.values), cat(pairs.mol_key, df.mol_key.values),
                    np.concatenate([pairs.label, df.label.values]) if pairs.label is not None else None,
                    cat(pairs.truth_key, df.truth_key.values) if pairs.truth_key is not None else None)
    o = np.argsort(out.spec_id.astype(str), kind="stable"); return out.take(o)
""")
code(r"""
# Cell 37: M7 module (assembles all dimensions) + self-test of dimensions and generator
class M7Constraints(Module):
    name = "M7"; DIMS = ("chem", "phys", "quant", "struct", "biosyn", "spec")
    def feature_names(self): return [f"c_{d}_pen" for d in self.DIMS] + ["n_dims_fail", "n_dims_soft", "generated", "n_stereo_unspec"]
    def transform(self, pairs, upstream=None):
        upstream = upstream or {}; P = len(pairs); sts, pens = [], []
        for d in self.DIMS:
            s, p = DIM_FUNCS[d](pairs, upstream); sts.append(s); pens.append(p)
        S = np.stack(sts); Pn = np.stack(pens)
        stereo = np.array([len(Chem.FindMolChiralCenters(MOL[k]["mol"], includeUnassigned=True, useLegacyImplementation=False)) for k in pairs.mol_key], np.float32)
        gen = np.array([k in GENERATED for k in pairs.mol_key], np.float32)
        F = np.column_stack([Pn.T, (S == Status.HARD_FAIL).sum(0), (S == Status.SOFT_PENALTY).sum(0), gen, stereo])
        return make_result(self.name, F, self.feature_names(), combine_status(S), Pn.max(0),
                           dim_status={d: S[i].tolist() for i, d in enumerate(self.DIMS)} if P <= 5 else None, real_assets=False)
register(M7Constraints())

def upstream_for(pairs, fit_pairs=None):
    up = {}
    for n in ("M1", "M3", "M5", "M6"):
        m = copy.deepcopy(MODULES[n]); m = m.fit(fit_pairs) if fit_pairs is not None else m; up[n] = m.transform(pairs)
    return up
if DATA:
    up = upstream_for(SPLIT[1]); rep, r = run_selftest(MODULES["M7"], *SPLIT, upstream=up); print(rep)
    print("signal:", {k: v for k, v in list_percentile(r, SPLIT[1]).items() if k in ("c_chem_pen", "c_phys_pen", "c_biosyn_pen", "c_spec_pen", "n_dims_fail")})
    # generator: a methylation of 4-(hydroxymethyl)phenol must be recoverable from its mass
    seed = register_molecule("Oc1ccc(CO)cc1"); want = register_molecule("COc1ccc(CO)cc1")
    got = generate([seed], MOL[want]["mass"], tol_ppm=5, max_steps=1)
    assert want in got and GENERATED[want][1] == ("O_methylation",), (want, got[:5]); print("generator ok:", len(got), "mass-matched products, includes", MOL[want]["smiles"])
    # hard-fail algebra: unreachable mass must be HARD_FAIL on `chem`
    assert Status.HARD_FAIL in set(r.status.tolist())
""")

# =============================================================== M8 (38-41)
md(r"""
## M8 Analogue support via spectral neighbours (cells 38-41)
Definition from the project monograph (ch. 120 section 4, ch. 122): per query take the top-k **spectral neighbours among the training library**
(cosine on sqrt-intensity fragment + neutral-loss bins; the query is never its own neighbour; held-out identities are masked) and score each candidate by its
structural similarity to those neighbours: `snas_w` (cosine²-weighted mean Tanimoto), `snas_max`, and `snas_rule` (best `s*T` among neighbours whose formula
difference is a mined biotransformation rule, Delta != 0, top-200 rules from library pairs with T >= 0.4; rules are mined with all dev identities excluded).
No licence risk: the source is already in the competition data. Status `UNKNOWN` (evidence only).

**Open naming question:** the repository also calls the later *automatic decision layer* (routing/abstention) "M8". That is a policy over finished rankings, not a feature
module, and is not implemented here. Please confirm which meaning governs the name M8.
""")
code(r"""
# Cell 39: PendingModule (slot mechanism for modules whose definition does not exist yet) and formula-difference helpers
class PendingModule(Module):
    defined = False
    def __init__(self, name, note): self.name = name; self.note = note
    def feature_names(self): return []
    def transform(self, pairs, upstream=None):
        P = len(pairs); return ModuleResult(self.name, sparse.csr_matrix((P, 0), dtype=np.float32), [], np.zeros(P, np.int8), np.zeros(P, np.float32),
                                            dict(pending=True, note=self.note)).validate(P)
_FORMULA = re.compile(r"([A-Z][a-z]?)(\d*)")
_FC: Dict[str, dict] = {}
def formula_counts(key):
    if key not in _FC: _FC[key] = {e: int(n or 1) for e, n in _FORMULA.findall(MOL[key]["formula"])}
    return _FC[key]
def formula_delta(a, b):
    ca, cb = formula_counts(a), formula_counts(b); return tuple(sorted((e, ca.get(e, 0) - cb.get(e, 0)) for e in set(ca) | set(cb) if ca.get(e, 0) != cb.get(e, 0)))
RULES: set = set()
def mine_rules(n_sample=2000, exclude=frozenset()):
    # library-vs-library neighbours (never dev identities): most frequent non-zero formula differences between related pairs (T >= snas_rule_tani)
    ok = np.where(exclusion_mask(exclude))[0]; Vok = LIB.V[ok]; pos = {int(j): n for n, j in enumerate(ok)}
    rng = np.random.default_rng(SEED); pick = rng.choice(ok, size=min(n_sample, len(ok)), replace=False); cnt = collections.Counter()
    for i in pick:
        sim = Vok @ LIB.V[i].T.toarray().ravel(); sim[pos[int(i)]] = -1; nn = ok[np.argsort(-sim)[: CFG["snas_k"]]]
        T = tanimoto_csr(LIB.B[i], LIB.B[nn])[0]
        for n_, t in zip(nn, T):
            if t >= CFG["snas_rule_tani"] and LIB.keys[n_] != LIB.keys[i]:
                d = formula_delta(LIB.keys[i], LIB.keys[n_])
                if d: cnt[d] += 1
    return {d for d, _ in cnt.most_common(CFG["snas_rule_top"])}, cnt.most_common(8)
""")
code(r"""
# Cell 40: M8 module (SNAS) and rule mining with all dev identities excluded
class M8AnalogSupport(Module):
    name = "M8"; _names = ["snas_w", "snas_max", "snas_rule", "n_neighbours", "top_neighbour_sim"]
    def __init__(self): self.exclude = frozenset()
    def feature_names(self): return self._names
    def fit(self, pairs): self.exclude = exclusion_for(pairs); return self
    def transform(self, pairs, upstream=None):
        F = np.zeros((len(pairs), 5), np.float32); nb = {}
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            if sid not in nb: idx, sims = get_neighbours(sid, self.exclude); nb[sid] = (idx, sims, LIB.keys[idx], LIB.B[idx])
            idx, sims, nkeys, nB = nb[sid]
            if not len(idx): continue
            T = tanimoto_csr(fp_counts(key), nB)[0]; w = sims ** 2
            rule = max([float(s * t) for s, t, nk in zip(sims, T, nkeys) if formula_delta(key, nk) in RULES] or [0.0])
            F[i] = [float((w * T).sum() / w.sum()), float(T.max()), rule, len(idx), float(sims[0])]
        return make_result(self.name, F, self._names, real_assets=True)
register(M8AnalogSupport())
_t = time.time(); RULES, _top = mine_rules(exclude=DEV_KEYS); print(f"{len(RULES)} biotransformation rules mined in {time.time()-_t:.0f}s; most frequent:", _top[:5])
""")
code(r"""
# Cell 41: M8 self-test + leakage guard (neighbours of test queries never contain test identities, nor the query itself)
rep, r = run_selftest(MODULES["M8"], *SPLIT); print(rep); print("signal:", list_percentile(r, SPLIT[1]))
_ex = exclusion_for(SPLIT[0]); _test_truth = set(SPLIT[1].truth_key.tolist())
for _q in SPLIT[1].spectra()[:25]:
    _idx, _ = get_neighbours(_q, _ex); _nk = set(LIB.keys[_idx].tolist()); assert not (_nk & _test_truth), "held-out identity leaked into neighbours"; assert _q not in _nk
print("neighbour leakage check passed on", min(25, len(SPLIT[1].spectra())), "held-out queries")
""")

# =============================================================== M9 (42-45)
md(r"""
## M9 (cells 42-45): **definition pending**
No reliable definition of M9 exists in the material I could read, so I do not invent one. Slot mechanism (`PendingModule`, cell 39), plus
`define_module()`: the hot-swap that proves a future module is absorbed by the integration layer, the ablation harness and the
audit without code changes elsewhere. Cell 45 demonstrates that with a throw-away dummy module, then restores the empty slot.
""")
code(r"""
# Cell 43: M9 slot
register(PendingModule("M9", "definition not provided; slot is neutral"))
print({n: ("defined" if m.defined else "PENDING") for n, m in MODULES.items()})
""")
code(r"""
# Cell 44: define_module(): contract check + registration for the owner's future M8 / M9 implementations
DEFINITIONS: Dict[str, dict] = {}
def check_module_contract(mod, fit_pairs, test_pairs, upstream=None):
    for a in ("fit", "transform", "feature_names", "ablate"): assert callable(getattr(mod, a, None)), f"missing {a}"
    rep, _ = run_selftest(mod, fit_pairs, test_pairs, upstream); return rep
def define_module(name, mod, note=""):
    assert name in ("M8", "M9") or name in MODULES, "unknown slot"; assert mod.name == name, "module name must equal slot name"
    if DATA: check_module_contract(mod, *SPLIT)
    MODULES[name] = mod; DEFINITIONS[name] = dict(class_=type(mod).__name__, note=note, time=time.strftime("%Y-%m-%dT%H:%M:%S")); return mod
""")
code(r"""
# Cell 45: M9 self-test: dummy module is absorbed and removed again
class _Dummy(Module):
    name = "M9"
    def feature_names(self): return ["dummy_mass_frac"]
    def transform(self, pairs, upstream=None):
        return make_result(self.name, np.array([[MOL[k]["mass"] % 1.0] for k in pairs.mol_key]), self.feature_names())
if DATA:
    _slot = MODULES["M9"]; define_module("M9", _Dummy(), note="throw-away contract demo"); assert MODULES["M9"].defined
    rep, _ = run_selftest(MODULES["M9"], *SPLIT); print(rep)
    MODULES["M9"] = _slot; DEFINITIONS.pop("M9"); assert not MODULES["M9"].defined; print("M9 slot restored (pending)")
""")
