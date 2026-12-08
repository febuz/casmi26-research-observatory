# Cells 6-29: M1..M6 (four cells each: spec, implementation, real-data adapter, self-test)
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# =============================================================== M1 (6-9)
md(r"""
## M1 Spectral Intelligence (cells 6-9)
MS/MS preprocessing, precursor neutral mass from the adduct, candidate mass error, spectrum-level quality features.
**Status rule:** mass error above `ppm_hard` is `HARD_FAIL`, below `ppm_tol` is `HARD_PASS`, in between `SOFT_PENALTY`.
Inputs: `SpectrumRec`. Output: `ModuleResult` (6 columns). Independent of every other module.
""")
code(r"""
# Cell 7: M1 implementation. SPECTRA holds one merged record per QUERY (see merge_query in cell 5).
SPECTRA: Dict[str, SpectrumRec] = dict(DATA["spectra"])

def preprocess(rec: SpectrumRec):
    keep = rec.mz <= rec.precursor_mz + 0.5
    mz, it = rec.mz[keep], rec.inten[keep]
    if len(it) == 0: return mz, it
    it = it / it.max(); k = it >= CFG["min_rel_int"]; mz, it = mz[k], it[k]
    if len(it) > CFG["topn_peaks"]:
        top = np.sort(np.argsort(-it)[:CFG["topn_peaks"]]); mz, it = mz[top], it[top]
    return mz, np.sqrt(it)

def spectral_entropy(it):
    p = it / max(it.sum(), 1e-12); p = p[p > 0]
    return float(-(p * np.log(p)).sum())

class M1Spectral(Module):
    name = "M1"; _names = ["abs_ppm", "log1p_abs_ppm", "n_peaks", "entropy", "precursor_rel_int", "polarity", "n_spectra"]
    def feature_names(self): return self._names
    def transform(self, pairs, upstream=None):
        cache, F, st, pen = {}, np.zeros((len(pairs), 7), np.float32), np.zeros(len(pairs), np.int8), np.zeros(len(pairs), np.float32)
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            rec = SPECTRA[sid]
            if sid not in cache:
                mz, it = preprocess(rec); nm = neutral_mass(rec.precursor_mz, rec.adduct)
                j = np.argmin(np.abs(mz - rec.precursor_mz)) if len(mz) else None
                prel = float(it[j]) if j is not None and abs(mz[j] - rec.precursor_mz) < 0.02 else 0.0
                cache[sid] = (nm, len(mz), spectral_entropy(it) if len(it) else 0.0, prel, polarity(rec.adduct), rec.meta.get("n_spectra", 1))
            nm, npk, ent, prel, pol, nsp = cache[sid]; err = abs(ppm(MOL[key]["mass"], nm))
            F[i] = [err, math.log1p(err), npk, ent, prel, pol, nsp]
            if err > CFG["ppm_hard"]: st[i] = Status.HARD_FAIL
            elif err <= CFG["ppm_tol"]: st[i] = Status.HARD_PASS
            else: st[i] = Status.SOFT_PENALTY; pen[i] = (err - CFG["ppm_tol"]) / (CFG["ppm_hard"] - CFG["ppm_tol"])
        return make_result(self.name, F, self._names, st, pen, real_assets=True)
register(M1Spectral())
""")
code(r"""
# Cell 8: M1 input provenance (the loader is cell 5; the hidden test exists only inside Kaggle's rerun, so test queries use the same merge_query())
print("M1 inputs:", DATA["input_sha256"], "| queries:", len(SPECTRA), "| mean spectra/query:", round(float(np.mean([r.meta["n_spectra"] for r in SPECTRA.values()])), 2))
def spectra_for_test(test_df):
    # Rerun path: test.parquet rows (molecule_id, spectrum_id, adduct, precursor_mz, ms2_mzs, ms2_normalized_intensities) -> one record per molecule_id
    for qid, g in test_df.groupby("molecule_id", sort=True):
        q = merge_query(str(qid), g.to_dict("records"))
        if q is not None: SPECTRA[str(qid)] = q
    return len(SPECTRA)
""")
code(r"""
# Cell 9: M1 self-test + shared helpers for the other self-tests
def holdout_split(pairs, frac=0.5, seed=SEED):
    keys = sorted(set(pairs.truth_key.tolist())); rng = np.random.default_rng(seed); rng.shuffle(keys)
    test_keys = set(keys[: int(len(keys) * frac)])
    te = np.array([k in test_keys for k in pairs.truth_key])
    tr_p, te_p = pairs.take(np.where(~te)[0]), pairs.take(np.where(te)[0])
    assert not (set(tr_p.truth_key.tolist()) & set(te_p.truth_key.tolist())), "molecule leak between train and test"
    return tr_p, te_p
def list_percentile(res, pairs):
    # per feature: mean within-list percentile of the true candidate (0.5 = no signal; >0.5 = higher value helps)
    out = {}; D = res.X.toarray(); sid = pairs.spec_id
    for j, n in enumerate(res.names):
        ps = []
        for s in dict.fromkeys(sid.tolist()):
            ix = np.where(sid == s)[0]; t = ix[pairs.label[ix] == 1]
            if len(t) != 1 or D[ix, j].std() == 0: continue
            ps.append((D[ix, j] < D[t[0], j]).mean() + 0.5 * ((D[ix, j] == D[t[0], j]).sum() - 1) / len(ix))
        out[n] = round(float(np.mean(ps)), 3) if ps else None
    return out
SPLIT = holdout_split(DATA["pairs"])
rep, r = run_selftest(MODULES["M1"], *SPLIT); print(rep); print("signal:", list_percentile(r, SPLIT[1]))
""")

# =============================================================== M2 (10-13)
md(r"""
## M2 Molecular Representation (cells 10-13)
Molecule registry keyed by `metric_key`, RDKit descriptors and Morgan count fingerprints as **sparse uint16 CSR**.
Candidate-side only; library similarity is M8's job (a candidate-by-library Tanimoto at 2.4M scale is not computed here).
Status: unparsable structure is `HARD_FAIL`, otherwise `UNKNOWN` (representation is evidence, not a verdict).
""")
code(r"""
# Cell 11: M2 implementation
_DESC: Dict[str, np.ndarray] = {}
def descriptors(key):
    if key not in _DESC:
        m = MOL[key]["mol"]; n = max(m.GetNumHeavyAtoms(), 1)
        _DESC[key] = np.array([Descriptors.ExactMolWt(m), Descriptors.MolLogP(m), rdMolDescriptors.CalcTPSA(m),
            rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m), rdMolDescriptors.CalcNumRings(m),
            rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcFractionCSP3(m), n,
            (fp_counts(key) > 0).sum() / CFG["fp_bits"]], np.float32)
    return _DESC[key]

class M2Molecular(Module):
    name = "M2"; _names = ["mass", "logp", "tpsa", "hbd", "hba", "rings", "rotatable", "sp3", "heavy", "fp_density"]
    def feature_names(self): return self._names
    def transform(self, pairs, upstream=None):
        F = np.array([descriptors(k) for k in pairs.mol_key], np.float32)
        return make_result(self.name, F, self._names, np.zeros(len(pairs), np.int8), real_assets=True)
register(M2Molecular())
""")
code(r"""
# Cell 12: shared reference library = every TRAIN identity (metric_key x polarity), vector layout of monograph ch.120 section 4.1.
# Used by M3 (neighbour kingdom agreement), M4 (ridge baseline) and M8 (analogue support). Fold safety: rows of held-out identities are masked.
@dataclass
class Library:
    keys: np.ndarray; pol: np.ndarray; V: sparse.csr_matrix; B: sparse.csr_matrix         # B: binary Morgan bits per identity
def build_library(train_df, max_identities=None):
    keys, pols, rows, fps = [], [], [], []
    pol_col = train_df.adduct.map(lambda a: ADDUCTS[a][1] if a in ADDUCTS else 0).values
    d = train_df.assign(_pol=pol_col); d = d[d._pol != 0]
    for n, ((k, p), g) in enumerate(d.groupby(["metric_key", "_pol"], sort=True)):
        if max_identities and n >= max_identities: break
        v = np.zeros(VEC_DIM, np.float32)
        for mz, it, pm in zip(g.ms2_mzs.values, g.ms2_normalized_intensities.values, g.precursor_mz.values): v += spec_vec_dense(mz, it, pm)
        nz = np.linalg.norm(v)
        if nz == 0: continue
        if register_molecule(g.normalized_smiles.iloc[0]) is None: continue
        keys.append(k); pols.append(p); rows.append(sparse.csr_matrix(v / nz)); fps.append(fp_counts(k))
    return Library(np.array(keys, object), np.array(pols, np.int8), sparse.vstack(rows).tocsr(), (sparse.vstack(fps) > 0).astype(np.float32).tocsr())
t0 = time.time(); LIB = build_library(DATA["train"], CFG["library_max_identities"])
print(f"library: {LIB.V.shape[0]} identity-polarity vectors, {LIB.V.nnz} nnz, {time.time()-t0:.0f}s")

DEV_KEYS = frozenset(DATA["pairs"].truth_key.tolist())
def exclusion_for(fit_pairs):
    # identities that must be invisible to a model fitted on `fit_pairs`: every dev identity not in its training set (plus aliases collapse via metric_key)
    return frozenset(DEV_KEYS - set(fit_pairs.truth_key.tolist())) if fit_pairs is not None and fit_pairs.truth_key is not None else frozenset()
_EXMASK: Dict[int, np.ndarray] = {}
def exclusion_mask(exclude):
    h = hash(exclude)
    if h not in _EXMASK: _EXMASK[h] = ~np.isin(LIB.keys, list(exclude)) if exclude else np.ones(len(LIB.keys), bool)
    return _EXMASK[h]
_NBR_CACHE: Dict[tuple, tuple] = {}
def get_neighbours(qid, exclude, k=None):
    # top-k spectral neighbours of query `qid` among allowed library identities of the same polarity; the query is never its own neighbour
    k = k or CFG["snas_k"]; ck = (qid, hash(exclude), k)
    if ck in _NBR_CACHE: return _NBR_CACHE[ck]
    rec = SPECTRA[qid]; q = spec_vec_dense(rec.mz, rec.inten, rec.precursor_mz); q = q / max(np.linalg.norm(q), 1e-12)
    sim = LIB.V @ q; ok = (LIB.pol == polarity(rec.adduct)) & (LIB.keys != qid) & exclusion_mask(exclude)
    sim = np.where(ok, sim, -1.0); idx = np.argpartition(-sim, min(k, len(sim) - 1))[:k]; idx = idx[np.argsort(-sim[idx])]; idx = idx[sim[idx] > 0]
    _NBR_CACHE[ck] = (idx, sim[idx]); return _NBR_CACHE[ck]
""")
code(r"""
# Cell 13: M2 self-test on a real molecule-grouped split (sparse uint16 CSR check)
fpm = fp_matrix(list(MOL)[:5]); assert sparse.issparse(fpm) and fpm.dtype == np.uint16
rep, r = run_selftest(MODULES["M2"], *SPLIT); print(rep)
""")

# =============================================================== M3 (14-17)
md(r"""
## M3 Taxonomic Intelligence (cells 14-17) = BIO1
Natural-product kingdom evidence for the candidate (V39 quantized NP library: `meta.parquet` + `kingdom_mask.npy`, bit mask `& 15`) and its
**agreement with the kingdoms of the query's spectral neighbours** (the query itself has no organism field in the competition data).
**Status:** neighbours with kingdom evidence and zero overlap with the candidate is `SOFT_PENALTY` (biosynthetic implausibility); overlap is `HARD_PASS`;
no evidence is `UNKNOWN`, never a fail.
""")
code(r"""
# Cell 15: M3 implementation
KINGDOM: Dict[str, int] = {}
class M3Taxonomic(Module):
    name = "M3"; sources = ("own:v39_assets",)
    _names = ["has_record", "n_kingdoms", "k_bit0", "k_bit1", "k_bit2", "k_bit3", "nbr_coverage", "nbr_agree"]
    def __init__(self): self.exclude = frozenset()
    def feature_names(self): return self._names
    def fit(self, pairs): self.exclude = exclusion_for(pairs); return self
    def transform(self, pairs, upstream=None):
        F = np.zeros((len(pairs), 8), np.float32); st = np.zeros(len(pairs), np.int8); pen = np.zeros(len(pairs), np.float32); nb = {}
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            if sid not in nb:
                idx, sims = get_neighbours(sid, self.exclude); w = sims ** 2; km = np.array([KINGDOM.get(k, 0) & 15 for k in LIB.keys[idx]], int) if len(idx) else np.zeros(0, int)
                nb[sid] = (w, km)
            w, km = nb[sid]; mc = KINGDOM.get(key, 0) & 15; has = km > 0
            cov = float(w[has].sum() / w.sum()) if len(w) and w.sum() > 0 else 0.0
            agree = float((w[has] * ((km[has] & mc) > 0)).sum() / w[has].sum()) if has.any() and w[has].sum() > 0 else 0.0
            F[i] = [mc > 0, bin(mc).count("1"), mc & 1, (mc >> 1) & 1, (mc >> 2) & 1, (mc >> 3) & 1, cov, agree]
            if mc > 0 and has.any(): st[i], pen[i] = (Status.HARD_PASS, 0.0) if agree > 0 else (Status.SOFT_PENALTY, 1.0)
        return make_result(self.name, F, self._names, st, pen, real_assets=True)
register(M3Taxonomic())
""")
code(r"""
# Cell 16: M3 real assets: V39 quantized NP library (own asset). Missing assets stop the run: BIO1 flag is on in BIO5-11100.
def load_np_kingdoms():
    require_source("own:v39_assets"); km_p = _find("kingdom_mask.npy"); mp = km_p.parent / "meta.parquet"
    if not mp.exists(): raise FileNotFoundError(f"{mp} missing next to kingdom_mask.npy")
    km = np.load(km_p).astype(np.uint8); keys = pd.read_parquet(mp, columns=["ik14"])["ik14"].tolist(); assert len(keys) == len(km)
    KINGDOM.update({k: int(v) for k, v in zip(keys, km.tolist()) if int(v) & 15}); return len(KINGDOM)
print("M3 NP records with kingdom evidence:", load_np_kingdoms())
""")
code(r"""
# Cell 17: M3 self-test (real split; neighbours of held-out identities never include held-out identities)
rep, r = run_selftest(MODULES["M3"], *SPLIT); print(rep); print("signal:", list_percentile(r, SPLIT[1]))
""")

# =============================================================== M4 (18-21)
md(r"""
## M4 Deep Molecular Embeddings (cells 18-21)
Pluggable backends behind one interface: DreaMS / UltraMS / FPNet (gated by profile, licence and assets) and an always-available
**baseline**: a primal ridge map from the shared spectral vector (cell 5) to the molecular fingerprint bits, fitted on the **whole masked training library**
(not just the dev queries). Features per backend: cosine, soft Tanimoto, bit log-likelihood between predicted and candidate fingerprint. Status `UNKNOWN` (soft evidence).
""")
code(r"""
# Cell 19: M4 implementation
class BackendUnavailable(RuntimeError): pass
_RIDGE: Dict[int, "RidgeFPBackend"] = {}
class RidgeFPBackend:
    name = "baseline_ridge"
    def fit_library(self, exclude):
        h = hash(exclude)
        if h in _RIDGE: self.__dict__.update(_RIDGE[h].__dict__); return self
        ok = exclusion_mask(exclude); V, B = LIB.V[ok], LIB.B[ok]
        ymean = np.asarray(B.mean(0)).ravel(); XtX = (V.T @ V).toarray() + CFG["ridge_lambda"] * np.eye(VEC_DIM, dtype=np.float32)
        XtY = (V.T @ B).toarray() - np.outer(np.asarray(V.sum(0)).ravel(), ymean)
        self.W = np.linalg.solve(XtX, XtY).astype(np.float32); self.ymean = ymean.astype(np.float32); _RIDGE[h] = self; return self
    def predict_bits(self, qid):
        rec = SPECTRA[qid]; q = spec_vec_dense(rec.mz, rec.inten, rec.precursor_mz); q = q / max(np.linalg.norm(q), 1e-12)
        return np.clip(q @ self.W + self.ymean, 0.01, 0.99)

def load_backend(name):
    if name == "baseline_ridge": return RidgeFPBackend()
    require_source("model:" + name)                      # licence/profile gate first
    raise BackendUnavailable(f"{name}: weights/assets not attached in this run")

class M4Embeddings(Module):
    name = "M4"; sources = ("model:dreams", "model:ultrams", "model:fpnet")
    def __init__(self, backends=("baseline_ridge",)): self.backends = tuple(backends); self.fitted = {}
    def feature_names(self): return [f"{b}.{s}" for b in self.backends for s in ("cos", "soft_tani", "loglik")]
    def fit(self, pairs):
        ex = exclusion_for(pairs); self.fitted = {b: load_backend(b).fit_library(ex) for b in self.backends}; return self
    def transform(self, pairs, upstream=None):
        F = np.zeros((len(pairs), 3 * len(self.backends)), np.float32); cache = {}
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            bits = (fp_counts(key) > 0).toarray()[0].astype(np.float32)
            for j, b in enumerate(self.backends):
                if (b, sid) not in cache: cache[(b, sid)] = self.fitted[b].predict_bits(sid)
                p = cache[(b, sid)]
                F[i, 3 * j: 3 * j + 3] = [float(p @ bits / (np.linalg.norm(p) * np.linalg.norm(bits) + 1e-9)),
                                          float(np.minimum(p, bits).sum() / (np.maximum(p, bits).sum() + 1e-9)),
                                          float((bits * np.log(p) + (1 - bits) * np.log(1 - p)).mean())]
        return make_result(self.name, F, self.feature_names(), real_assets=True)
register(M4Embeddings())
""")
code(r"""
# Cell 20: M4 external backends are gated; unavailable ones report it instead of being faked
for _b in ("dreams", "ultrams", "fpnet"):
    try: load_backend(_b)
    except BackendUnavailable as e: print("M4 backend not available:", e)
    except PermissionError as e: print("M4 backend blocked by profile:", e)
""")
code(r"""
# Cell 21: M4 self-test
rep, r = run_selftest(MODULES["M4"], *SPLIT); print(rep); print("signal:", list_percentile(r, SPLIT[1]))
""")

# =============================================================== M5 (22-25)
md(r"""
## M5 Fragmentation Intelligence (cells 22-25)
Fragment matching against predicted fragment ions, and **neutral-loss support**: a loss peak (precursor minus 18.0106, 43.9898, ...)
only counts as explained if the candidate carries the matching substructure. The in-notebook predictor is a single-bond-cleavage
heuristic; ICEBERG / GLACIER / CFM-ID style scorers plug in through `register_external_scorer` (licence-gated).
**Status:** well explained (>=50% of intensity) is `HARD_PASS`; almost nothing explained, or several unsupported losses, is `SOFT_PENALTY`.
""")
code(r"""
# Cell 23: M5 implementation
LOSS_SMARTS = {"H2O": "[OX2H]", "NH3": "[NX3;H2,H1;!$(NC=O)]", "CO": "[CX3]=O", "CO2": "[CX3](=O)[OX2H1]",
               "CH3OH": "[OX2][CH3]", "HCOOH": "[CX3](=O)[OX2H1]", "C6H10O5": "[OX2]C1OC(CO)C(O)C(O)C1O"}
_LOSS_PATS = {k: Chem.MolFromSmarts(v) for k, v in LOSS_SMARTS.items()}
EXTERNAL_SCORERS: Dict[str, Tuple[Callable, str]] = {}
def register_external_scorer(name, fn, source_id):
    require_source(source_id); EXTERNAL_SCORERS[name] = (fn, source_id)    # fn(spec_id, mol_key) -> float

def _match(peaks, ions, tol_ppm):
    if len(ions) == 0: return np.zeros(len(peaks), bool)
    j = np.clip(np.searchsorted(ions, peaks), 1, len(ions) - 1)
    d = np.minimum(np.abs(peaks - ions[j - 1]), np.abs(peaks - ions[j]))
    return d <= peaks * tol_ppm * 1e-6

class M5Fragmentation(Module):
    name = "M5"; sources = ("model:iceberg_glacier",)
    _base = ["explained_int", "matched_frac", "n_matched", "loss_observed", "loss_supported_frac", "loss_unsupported"]
    def feature_names(self): return self._base + [f"ext_{n}" for n in EXTERNAL_SCORERS]
    def transform(self, pairs, upstream=None):
        F = np.zeros((len(pairs), len(self.feature_names())), np.float32); st = np.zeros(len(pairs), np.int8); pen = np.zeros(len(pairs), np.float32)
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            rec = SPECTRA[sid]; mz, it = preprocess(rec); pol = polarity(rec.adduct)
            sel = np.abs(mz - rec.precursor_mz) > 1.5; mz, it = mz[sel], it[sel]            # fragments only
            ions = frag_ions(key, pol); hit = _match(mz, ions, CFG["frag_ppm"]) if len(mz) else np.zeros(0, bool)
            expl = float(it[hit].sum() / it.sum()) if len(it) and it.sum() > 0 else 0.0
            obs = sup = 0
            for ln, lm in CFG["neutral_losses"].items():
                if np.any(np.abs(mz - (rec.precursor_mz - lm)) <= rec.precursor_mz * CFG["frag_ppm"] * 1e-6):
                    obs += 1; sup += int(MOL[key]["mol"].HasSubstructMatch(_LOSS_PATS[ln]))
            F[i, :6] = [expl, hit.mean() if len(hit) else 0.0, hit.sum(), obs, sup / obs if obs else 0.0, obs - sup]
            for j, (n, (fn, _)) in enumerate(EXTERNAL_SCORERS.items()): F[i, 6 + j] = float(fn(sid, key))
            if len(mz) >= 5 and expl >= 0.5: st[i] = Status.HARD_PASS
            elif (len(mz) >= 5 and expl < 0.05) or obs - sup >= 2: st[i] = Status.SOFT_PENALTY; pen[i] = 1.0 - min(expl / 0.5, 1.0)
        return make_result(self.name, F, self.feature_names(), st, pen, real_assets=bool(EXTERNAL_SCORERS))
register(M5Fragmentation())
""")
code(r"""
# Cell 24: M5 external scorer hook (ICEBERG/GLACIER and similar). Nothing is loaded here; profile gate demonstrated.
try:
    register_external_scorer("demo_blocked", lambda s, k: 0.0, "model:iceberg_glacier")
    print("external scorer registered ->", PROFILE); EXTERNAL_SCORERS.pop("demo_blocked", None); USED_SOURCES.discard("model:iceberg_glacier")
except PermissionError as e:
    print("external scorer blocked by profile (expected in own_only):", e)
""")
code(r"""
# Cell 25: M5 self-test
if DATA:
    rep, r = run_selftest(MODULES["M5"], *SPLIT); print(rep); print("signal:", list_percentile(r, SPLIT[1]))
""")

# =============================================================== M6 (26-29)
md(r"""
## M6 Thermodynamics & 3D Geometry (cells 26-29)
ETKDG conformers + MMFF94 energies (cached per molecule), Boltzmann conformer entropy, radius of gyration, PMI shape descriptors,
and protonation-state plausibility for the observed adduct (basic/acidic sites). **MMFF energies are a proxy, not Gibbs energies**.
Cell 28 adds GFN2-xTB single points (tblite) on the lowest MMFF conformer: total energy, HOMO-LUMO gap and SCF convergence, used by M7 rule QM-1
under a per-call budget. Without tblite, or beyond the budget, the quantum evidence stays `UNKNOWN`.
**Status:** adduct not plausible for the structure is `SOFT_PENALTY`; conformer generation failure is `UNKNOWN`.
""")
code(r"""
# Cell 27: M6 implementation

_BASIC = [Chem.MolFromSmarts(s) for s in ("[NX3;!$(NC=O);!$(N-a);!$(N-S(=O)=O);!$(N=*)]", "[nX2]", "[NX2]=[CX3]-[NX3]", "[NX3]-a")]
_ACID = [Chem.MolFromSmarts(s) for s in ("[CX3](=O)[OX2H1]", "[OX2H]-c", "[SX4](=O)(=O)[OX2H]", "c1nn[nH]n1")]
_CONF: Dict[str, np.ndarray] = {}
def conformer_stats(key):
    if key in _CONF: return _CONF[key]
    m = Chem.AddHs(MOL[key]["mol"]); out = np.zeros(8, np.float32)       # emin/heavy, spread, entropy, rg, npr1, npr2, ok, n_conf
    try:
        ps = AllChem.ETKDGv3(); ps.randomSeed = SEED
        cids = list(AllChem.EmbedMultipleConfs(m, CFG["n_conf"], ps))
        if cids:
            res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=500); E = np.array([e for _, e in res], float)
            w = np.exp(-(E - E.min()) / 0.593); w /= w.sum(); heavy = max(MOL[key]["mol"].GetNumHeavyAtoms(), 1)
            c0 = int(np.argmin(E)); rg = rdMolDescriptors.CalcRadiusOfGyration(m, confId=cids[c0])
            out = np.array([E.min() / heavy, E.max() - E.min(), float(-(w * np.log(w + 1e-12)).sum()), rg,
                            rdMolDescriptors.CalcNPR1(m, confId=cids[c0]), rdMolDescriptors.CalcNPR2(m, confId=cids[c0]), 1.0, len(cids)], np.float32)
    except Exception:
        pass
    _CONF[key] = out; return out

class M6Thermo3D(Module):
    name = "M6"; _names = ["mmff_emin_per_heavy", "mmff_spread", "conf_entropy", "rg", "npr1", "npr2", "conf_ok", "n_conf", "n_basic", "n_acidic", "adduct_ok"]
    def feature_names(self): return self._names
    def transform(self, pairs, upstream=None):
        F = np.zeros((len(pairs), 11), np.float32); st = np.zeros(len(pairs), np.int8); pen = np.zeros(len(pairs), np.float32)
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            m = MOL[key]["mol"]; cs = conformer_stats(key); pol = polarity(SPECTRA[sid].adduct)
            nb = sum(len(m.GetSubstructMatches(p)) for p in _BASIC); na = sum(len(m.GetSubstructMatches(p)) for p in _ACID)
            het = sum(a.GetSymbol() in ("N", "O") for a in m.GetAtoms())
            ok = float((nb > 0 or het > 0) if pol > 0 else (na > 0 or het > 0))
            F[i] = np.concatenate([cs, [nb, na, ok]])
            if ok == 0: st[i] = Status.SOFT_PENALTY; pen[i] = 1.0
            elif cs[6] == 0: st[i] = Status.UNKNOWN
            else: st[i] = Status.HARD_PASS
        return make_result(self.name, F, self._names, st, pen, real_assets=True)
register(M6Thermo3D())
""")
code(r"""
# Cell 28: GFN2-xTB single points via tblite (budgeted). Missing package, failed embedding or non-convergence -> None (UNKNOWN), never a guess.
try:
    from tblite.interface import Calculator as _XTBCalc; QUANTUM_AVAILABLE = True; require_source("software:tblite")
except ImportError:
    QUANTUM_AVAILABLE = False
BOHR = 0.52917721092; HARTREE_EV = 27.211386245988
QM_CACHE: Dict[str, Optional[dict]] = {}
def quantum_descriptors(key):
    if key in QM_CACHE: return QM_CACHE[key]
    out = None; m0 = MOL[key]["mol"]
    if QUANTUM_AVAILABLE and m0.GetNumHeavyAtoms() <= CFG["qm_max_heavy"]:
        try:
            m = Chem.AddHs(m0); ps = AllChem.ETKDGv3(); ps.randomSeed = SEED
            if AllChem.EmbedMolecule(m, ps) == 0:
                AllChem.MMFFOptimizeMolecule(m, maxIters=500)
                num = np.array([a.GetAtomicNum() for a in m.GetAtoms()]); xyz = m.GetConformer().GetPositions() / BOHR
                n_el = int(num.sum() - sum(a.GetFormalCharge() for a in m.GetAtoms()))
                calc = _XTBCalc(CFG["qm_method"], num, xyz, charge=float(sum(a.GetFormalCharge() for a in m.GetAtoms())), uhf=n_el % 2)
                calc.set("verbosity", 0); r = calc.singlepoint()
                e, occ = np.asarray(r.get("orbital-energies")), np.asarray(r.get("orbital-occupations")) > 1e-3
                out = dict(energy_eh=float(r.get("energy")), energy_per_heavy=float(r.get("energy")) / max(m0.GetNumHeavyAtoms(), 1),
                           gap_ev=float((e[~occ].min() - e[occ].max()) * HARTREE_EV) if occ.any() and (~occ).any() else None, n_electrons=n_el)
        except Exception:
            out = None                                    # includes SCF non-convergence
    QM_CACHE[key] = out; return out
def quantum_batch(keys, budget=None):
    # compute at most `budget` new molecules (sorted order: deterministic); the rest stay UNKNOWN for this call
    budget = CFG["qm_budget_per_call"] if budget is None else budget; todo = [k for k in sorted(set(keys)) if k not in QM_CACHE][:budget]
    for k in todo: quantum_descriptors(k)
    return {k: QM_CACHE.get(k) for k in keys}
print("GFN2-xTB (tblite):", "available" if QUANTUM_AVAILABLE else "absent -> QM-1 stays UNKNOWN")
""")
code(r"""
# Cell 29: M6 self-test
if DATA:
    rep, r = run_selftest(MODULES["M6"], *SPLIT); print(rep); print("signal:", {k: v for k, v in list_percentile(r, SPLIT[1]).items() if k in ("adduct_ok", "conf_entropy", "mmff_spread")})
""")
