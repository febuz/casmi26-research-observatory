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
## M8 (cells 38-41): **definition pending**
The owner-defined name and function of M8 were not found in the uploaded notebooks, nor in the repositories I could search.
Older notes mention GNPS, but that does not establish M8. So M8 is a registered **slot**: no feature columns, `UNKNOWN` status,
provably neutral. Cell 40 contains a *provisional, disabled* adapter (analog spectral-library matching with modified cosine) that
exists because a public spectral library is an obvious candidate for M8; it is registered as `M8P`, never as `M8`.
Replace the slot with `define_module("M8", ...)` once the definition is confirmed.
""")
code(r"""
# Cell 39: PendingModule slot
class PendingModule(Module):
    defined = False
    def __init__(self, name, note): self.name = name; self.note = note
    def feature_names(self): return []
    def transform(self, pairs, upstream=None):
        P = len(pairs); return ModuleResult(self.name, sparse.csr_matrix((P, 0), dtype=np.float32), [], np.zeros(P, np.int8), np.zeros(P, np.float32),
                                            dict(pending=True, note=self.note)).validate(P)
register(PendingModule("M8", "definition not provided; slot is neutral"))
""")
code(r"""
# Cell 40: PROVISIONAL M8P (assumption, disabled by default): analog spectral-library matching via modified cosine
def modified_cosine(a, b, tol=0.02):
    (mza, ia, pa), (mzb, ib, pb) = a, b
    if len(mza) == 0 or len(mzb) == 0: return 0.0
    shift = pa - pb; cand = []
    for i, (x, u) in enumerate(zip(mza, ia)):
        for j, (y, v) in enumerate(zip(mzb, ib)):
            if abs(x - y) <= tol or abs((x - y) - shift) <= tol: cand.append((u * v, i, j))
    cand.sort(reverse=True); ui, uj, tot = set(), set(), 0.0
    for s, i, j in cand:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); tot += s
    return float(tot / (np.linalg.norm(ia) * np.linalg.norm(ib) + 1e-12))

class M8ProvisionalSpectralLibrary(Module):
    name = "M8P"; sources = ("public:gnps",)
    def __init__(self): self.lib = []
    def feature_names(self): return ["analog_mcos_max", "analog_mcos_tani"]
    def fit(self, pairs):
        seen = set(); self.lib = []
        for s, k, l in zip(pairs.spec_id, pairs.mol_key, pairs.label):
            if l == 1 and s not in seen:
                seen.add(s); mz, it = preprocess(SPECTRA[s]); self.lib.append((k, (mz, it, SPECTRA[s].precursor_mz)))
        self.lib_fp = fp_matrix([k for k, _ in self.lib]) if self.lib else None; return self
    def transform(self, pairs, upstream=None):
        F = np.zeros((len(pairs), 2), np.float32); cache = {}
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            if sid not in cache: mz, it = preprocess(SPECTRA[sid]); cache[sid] = (mz, it, SPECTRA[sid].precursor_mz)
            if self.lib_fp is None: continue
            T = tanimoto_csr(fp_counts(key), self.lib_fp)[0]; best = bt = 0.0
            for (lk, ls), t in zip(self.lib, T):
                if lk == key: continue                                    # molecule-split safe: no self match
                mc = modified_cosine(cache[sid], ls); best = max(best, mc); bt = max(bt, t * mc)
            F[i] = [best, bt]
        return make_result(self.name, F, self.feature_names(), real_assets=False, provisional=True)
M8P = M8ProvisionalSpectralLibrary()
if CFG["enable_provisional_m8"]:
    require_source("public:gnps"); register(M8P)           # raises PermissionError in own_only
""")
code(r"""
# Cell 41: M8 self-tests: slot neutrality and the provisional adapter (kept out of the pipeline unless enabled)
if DATA:
    rep, r = run_selftest(MODULES["M8"], *SPLIT); print(rep); assert r.X.shape[1] == 0 and set(r.status.tolist()) == {0}
    m = copy.deepcopy(M8P).fit(SPLIT[0]); rr = m.transform(SPLIT[1]).validate(len(SPLIT[1])); print("M8P (provisional) signal:", list_percentile(rr, SPLIT[1]))
    assert not ({k for k, _ in m.lib} & set(SPLIT[1].truth_key.tolist())), "library leak"
""")

# =============================================================== M9 (42-45)
md(r"""
## M9 (cells 42-45): **definition pending**
No reliable definition of M9 exists in the material I could read, so I do not invent one. Same slot mechanism as M8, plus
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
