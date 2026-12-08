# Cells 30-45: M7 (generative engine), M8 and M9 (slots)
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# =============================================================== M7 (30-37)
md(r"""
## M7 Generative Chemical Space Engine (cells 30-37)
**Constraint-driven molecular discovery**: generate candidate graphs inside a declared domain and reduce that domain with seven frameworks.
Every concrete test has **one rule ID in exactly one framework**, so no test is counted twice (the frameworks overlap conceptually; the rules do not).

| # | Framework | Rules here (hard = may remove a candidate) |
|---|---|---|
| 1 | chemical | CHEM-1 sanitisation/valence, CHEM-2 one component, CHEM-3 net-neutral parent, CHEM-4 allowed elements (all hard) |
| 2 | physical | PHYS-1 3D embeddable (hard, failure = UNKNOWN), PHYS-2 adduct/protonation plausibility (soft) |
| 3 | quantum-mechanical | QM-1 GFN2-xTB HOMO-LUMO gap below `qm_min_gap_ev` (soft); no tblite, over budget, no embedding or no SCF convergence = UNKNOWN |
| 4 | electronic-structure | EL-1 no unpaired electrons in a neutral parent (hard) |
| 5 | stoichiometric | STOICH-1 neutral mass within `ppm_hard` of the query (hard), STOICH-2 isotope pattern (NOT_APPLICABLE: no MS1 in the data) |
| 6 | stability/energy | STAB-1 strained small-ring load (soft) |
| 7 | spectral consistency | SPEC-1 fragment explanation, SPEC-2 neutral-loss support (soft: incomplete fragmentation must never become FAIL) |

Statuses: `HARD_PASS`, `HARD_FAIL`, `SOFT_PENALTY`, `UNKNOWN`, `NOT_APPLICABLE`. Only an applicable hard `HARD_FAIL` removes a candidate.
Biosynthetic/taxonomic plausibility stays in M3 (not repeated here, to avoid double counting).

**Reduction measurement (cell 37).** One population at a time: N0 = its unique (query, structure) pairs; Nj = N(j-1) ∩ Cj in a fixed order.
Reported: per-framework FAIL counts, sequential Nj with conditional survival Nj/N(j-1) (undefined when the denominator is 0), union F = N0 - N7,
unresolved U (no FAIL but an applicable hard rule UNKNOWN), reduction R = 100(1 - N7/N0)% and the deterministic range [F/N0, (F+U)/N0]
(not a confidence interval), order dependence of marginal attribution, and the symmetric 1/k (Shapley) attribution of the union.
Populations are never mixed: retrieved catalogue lists and generated candidates are reported separately, with truth retention where truth is known.
""")
code(r"""
# Cell 31: rule registry (one rule ID -> one framework) and evaluation
FRAMEWORKS = ("chem", "phys", "quantum", "electronic", "stoich", "stability", "spectral")
M7_RULES: Dict[str, dict] = {}
def rule(rule_id, framework, hard):
    assert framework in FRAMEWORKS
    def deco(fn):
        assert rule_id not in M7_RULES, "duplicate rule id"; M7_RULES[rule_id] = dict(framework=framework, hard=hard, fn=fn); return fn
    return deco
def col(res, name):
    return res.X[:, res.names.index(name)].toarray().ravel() if res is not None and name in res.names else None
def const(P, st, pen=0.0): return np.full(P, int(st), np.int8), np.full(P, pen, np.float32)
def evaluate_rules(pairs, upstream):
    ids = list(M7_RULES); S, Pn = [], []
    for rid in ids:
        st, pen = M7_RULES[rid]["fn"](pairs, upstream or {})
        if not M7_RULES[rid]["hard"]: assert not (st == int(Status.HARD_FAIL)).any(), f"soft rule {rid} returned HARD_FAIL"
        S.append(st); Pn.append(pen)
    return ids, np.stack(S), np.stack(Pn)
ALLOWED_ELEMENTS = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Se", "B", "Si"}
""")
code(r"""
# Cell 32: chemical and electronic-structure rules (hard)
def _per_mol(pairs, test):
    st = np.array([int(Status.HARD_FAIL) if test(MOL[k]["mol"]) else int(Status.HARD_PASS) for k in pairs.mol_key], np.int8); return st, np.zeros(len(st), np.float32)
def _sanitize_fails(m):
    try: Chem.SanitizeMol(Chem.Mol(m)); return False
    except Exception: return True
rule("CHEM-1-sanitize-valence", "chem", True)(lambda p, u: _per_mol(p, _sanitize_fails))
rule("CHEM-2-single-component", "chem", True)(lambda p, u: _per_mol(p, lambda m: len(Chem.GetMolFrags(m)) != 1))
rule("CHEM-3-net-neutral", "chem", True)(lambda p, u: _per_mol(p, lambda m: sum(a.GetFormalCharge() for a in m.GetAtoms()) != 0))
rule("CHEM-4-allowed-elements", "chem", True)(lambda p, u: _per_mol(p, lambda m: any(a.GetSymbol() not in ALLOWED_ELEMENTS for a in m.GetAtoms())))
rule("EL-1-no-unpaired-electrons", "electronic", True)(lambda p, u: _per_mol(p, lambda m: Descriptors.NumRadicalElectrons(m) > 0))
""")
code(r"""
# Cell 33: physical, quantum-mechanical and stability rules
@rule("PHYS-1-3d-embeddable", "phys", True)
def _phys1(pairs, up):
    r = up.get("M6")
    if r is None: return const(len(pairs), Status.UNKNOWN)
    ok = col(r, "conf_ok"); return np.where(ok > 0, int(Status.HARD_PASS), int(Status.UNKNOWN)).astype(np.int8), np.zeros(len(pairs), np.float32)   # an embedding failure is UNKNOWN, never FAIL
@rule("PHYS-2-adduct-protonation", "phys", False)
def _phys2(pairs, up):
    r = up.get("M6")
    if r is None: return const(len(pairs), Status.UNKNOWN)
    ok = col(r, "adduct_ok"); return np.where(ok > 0, int(Status.HARD_PASS), int(Status.SOFT_PENALTY)).astype(np.int8), (ok == 0).astype(np.float32)
@rule("QM-1-gfn2-homo-lumo-gap", "quantum", False)
def _qm1(pairs, up):
    # soft: a near-degenerate frontier gap is unusual for a stable closed-shell neutral parent, but not proof of impossibility
    q = quantum_batch(pairs.mol_key.tolist()); st = np.zeros(len(pairs), np.int8); pen = np.zeros(len(pairs), np.float32)
    for i, k in enumerate(pairs.mol_key):
        d = q.get(k)
        if d is None or d.get("gap_ev") is None: continue
        if d["gap_ev"] < CFG["qm_min_gap_ev"]: st[i] = Status.SOFT_PENALTY; pen[i] = 1.0 - d["gap_ev"] / CFG["qm_min_gap_ev"]
        else: st[i] = Status.HARD_PASS
    return st, pen
_SMALL_RING = Chem.MolFromSmarts("[r3,r4]")
@rule("STAB-1-small-ring-strain", "stability", False)
def _stab1(pairs, up):
    n = np.array([len(MOL[k]["mol"].GetSubstructMatches(_SMALL_RING)) for k in pairs.mol_key])
    return np.where(n > 4, int(Status.SOFT_PENALTY), int(Status.HARD_PASS)).astype(np.int8), np.minimum(n / 8.0, 1.0).astype(np.float32) * (n > 4)
""")
code(r"""
# Cell 34: stoichiometric and spectral-consistency rules
@rule("STOICH-1-precursor-mass", "stoich", True)
def _st1(pairs, up):
    e = col(up.get("M1"), "abs_ppm")
    if e is None: return const(len(pairs), Status.UNKNOWN)
    return np.where(e > CFG["ppm_hard"], int(Status.HARD_FAIL), int(Status.HARD_PASS)).astype(np.int8), np.zeros(len(pairs), np.float32)
rule("STOICH-2-isotope-pattern", "stoich", True)(lambda p, u: const(len(p), Status.NOT_APPLICABLE))   # no MS1 isotope pattern in the competition data
@rule("SPEC-1-fragment-explanation", "spectral", False)
def _sp1(pairs, up):
    r = up.get("M5")
    if r is None: return const(len(pairs), Status.UNKNOWN)
    st = r.status.copy(); st[st == int(Status.HARD_FAIL)] = int(Status.SOFT_PENALTY); return st, r.penalty.copy()
@rule("SPEC-2-neutral-loss-support", "spectral", False)
def _sp2(pairs, up):
    u = col(up.get("M5"), "loss_unsupported")
    if u is None: return const(len(pairs), Status.UNKNOWN)
    return np.where(u >= 2, int(Status.SOFT_PENALTY), np.where(col(up["M5"], "loss_observed") > 0, int(Status.HARD_PASS), int(Status.UNKNOWN))).astype(np.int8), np.minimum(u / 3.0, 1.0).astype(np.float32)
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
# Cell 37: M7 module, seven-framework reduction funnel, self-test and generator check
class M7Constraints(Module):
    name = "M7"
    def feature_names(self): return [f"fw_{f}_pen" for f in FRAMEWORKS] + ["n_hard_fail_rules", "n_soft_rules", "n_unknown_hard", "generated", "n_stereo_unspec"]
    def transform(self, pairs, upstream=None):
        ids, S, Pn = evaluate_rules(pairs, upstream); hard = np.array([M7_RULES[r]["hard"] for r in ids])
        fw = np.array([M7_RULES[r]["framework"] for r in ids]); pen = np.stack([Pn[fw == f].max(0) if (fw == f).any() else np.zeros(len(pairs)) for f in FRAMEWORKS])
        stereo = np.array([len(Chem.FindMolChiralCenters(MOL[k]["mol"], includeUnassigned=True, useLegacyImplementation=False)) for k in pairs.mol_key], np.float32)
        gen = np.array([k in GENERATED for k in pairs.mol_key], np.float32)
        F = np.column_stack([pen.T, (S == Status.HARD_FAIL).sum(0), (S == Status.SOFT_PENALTY).sum(0), ((S == Status.UNKNOWN) & hard[:, None]).sum(0), gen, stereo])
        return make_result(self.name, F, self.feature_names(), combine_status(S), Pn.max(0), real_assets=True)
register(M7Constraints())

def funnel_from_fails(fail, unknown, order=FRAMEWORKS):
    # fail: {framework: bool[P]} (any hard rule of that framework FAILs); unknown: bool[P] (an applicable hard rule is UNKNOWN). Pure arithmetic.
    P = len(unknown); anyf = np.zeros(P, bool); alive = np.ones(P, bool); seq = []
    for f in order: anyf |= fail[f]
    for f in order:
        prev = int(alive.sum()); alive &= ~fail[f]; now = int(alive.sum())
        seq.append(dict(framework=f, removed_here=prev - now, N=now, conditional_survival=(now / prev if prev else None)))
    k = sum(fail[f].astype(int) for f in order); F = int(anyf.sum()); U = int((~anyf & unknown).sum())
    return dict(N0=P, N7=P - F, F=F, U=U, reduction_pct=(100 * F / P if P else None),
                reduction_range_pct=((100 * F / P, 100 * (F + U) / P) if P else None), excluded_abs=F,
                marginal_fail={f: int(fail[f].sum()) for f in order}, sequential=seq,
                shapley_1_over_k={f: float((fail[f] / np.maximum(k, 1)).sum()) for f in order})

def funnel(pairs, upstream, label):
    ids, S, _ = evaluate_rules(pairs, upstream); hard = [M7_RULES[r]["hard"] for r in ids]
    fail = {f: np.zeros(len(pairs), bool) for f in FRAMEWORKS}; unk = np.zeros(len(pairs), bool)
    for r, h, st in zip(ids, hard, S):
        if not h: continue
        fail[M7_RULES[r]["framework"]] |= st == int(Status.HARD_FAIL); unk |= st == int(Status.UNKNOWN)
    out = funnel_from_fails(fail, unk); rev = funnel_from_fails(fail, unk, order=FRAMEWORKS[::-1])
    assert rev["N7"] == out["N7"], "the union cannot depend on order"
    out.update(population=label, unique_structures=len(set(pairs.mol_key.tolist())), queries=len(set(pairs.spec_id.tolist())),
               order_dependence={f"{a['framework']}": (a["removed_here"], b["removed_here"]) for a in out["sequential"] for b in rev["sequential"] if a["framework"] == b["framework"]})
    if pairs.label is not None and pairs.label.sum():
        t = pairs.label == 1; anyf = np.zeros(len(pairs), bool)
        for f in FRAMEWORKS: anyf |= fail[f]
        out["truth_pairs"] = int(t.sum()); out["truth_retained"] = int((t & ~anyf).sum())
    return out

def upstream_for(pairs, fit_pairs=None):
    up = {}
    for n in ("M1", "M3", "M5", "M6"):
        m = copy.deepcopy(MODULES[n]); m = m.fit(fit_pairs) if fit_pairs is not None else m; up[n] = m.transform(pairs)
    return up

M7_FUNNEL = {}
if DATA:
    up = upstream_for(SPLIT[1], SPLIT[0]); rep, r = run_selftest(MODULES["M7"], *SPLIT, upstream=up); print(rep)
    # population A: retrieved catalogue lists of the held-out queries (truth known)
    M7_FUNNEL["retrieved"] = funnel(SPLIT[1], up, "retrieved catalogue candidates (held-out dev queries)")
    # population B: ONLY the newly generated structures for a subset of held-out queries (never mixed with A)
    qs = SPLIT[1].spectra()[: CFG.get("m7_funnel_queries", 200)]; sub = SPLIT[1].take(np.where(np.isin(SPLIT[1].spec_id, qs))[0])
    orig = set(zip(sub.spec_id.tolist(), sub.mol_key.tolist())); ex = expand_pairs(sub)
    gi = np.array([(s_, k_) not in orig for s_, k_ in zip(ex.spec_id.tolist(), ex.mol_key.tolist())])
    if gi.any():
        gp = ex.take(np.where(gi)[0]); M7_FUNNEL["generated"] = funnel(gp, upstream_for(gp, SPLIT[0]), "generated candidates only")
    for k_, v_ in M7_FUNNEL.items(): print(k_, {x: v_[x] for x in ("N0", "N7", "F", "U", "reduction_pct", "reduction_range_pct", "truth_retained", "truth_pairs") if x in v_})
    (WORK / "m7_funnel.json").write_text(json.dumps(M7_FUNNEL, indent=1, default=str))
# generator check on real molecules: a methylation of 4-(hydroxymethyl)phenol must be recoverable from its mass
_seed = register_molecule("Oc1ccc(CO)cc1"); _want = register_molecule("COc1ccc(CO)cc1")
assert _want in generate([_seed], MOL[_want]["mass"], tol_ppm=5, max_steps=1) and GENERATED[_want][1] == ("O_methylation",)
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
