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
# Cell 7: M1 implementation
SPECTRA: Dict[str, SpectrumRec] = dict(DATA["spectra"]) if DATA else {}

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
    name = "M1"; _names = ["abs_ppm", "log1p_abs_ppm", "n_peaks", "entropy", "precursor_rel_int", "polarity"]
    def feature_names(self): return self._names
    def transform(self, pairs, upstream=None):
        cache, F, st, pen = {}, np.zeros((len(pairs), 6), np.float32), np.zeros(len(pairs), np.int8), np.zeros(len(pairs), np.float32)
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            rec = SPECTRA[sid]
            if sid not in cache:
                mz, it = preprocess(rec); nm = neutral_mass(rec.precursor_mz, rec.adduct)
                j = np.argmin(np.abs(mz - rec.precursor_mz)) if len(mz) else None
                prel = float(it[j]) if j is not None and abs(mz[j] - rec.precursor_mz) < 0.02 else 0.0
                cache[sid] = (nm, len(mz), spectral_entropy(it) if len(it) else 0.0, prel, polarity(rec.adduct))
            nm, npk, ent, prel, pol = cache[sid]
            err = abs(ppm(MOL[key]["mass"], nm))
            F[i] = [err, math.log1p(err), npk, ent, prel, pol]
            if err > CFG["ppm_hard"]: st[i] = Status.HARD_FAIL
            elif err <= CFG["ppm_tol"]: st[i] = Status.HARD_PASS
            else: st[i] = Status.SOFT_PENALTY; pen[i] = (err - CFG["ppm_tol"]) / (CFG["ppm_hard"] - CFG["ppm_tol"])
        return make_result(self.name, F, self._names, st, pen, real_assets=(DATA_MODE == "real"))
register(M1Spectral())
""")
code(r"""
# Cell 8: M1 real-data adapter (UNTESTED_REAL: no competition inputs in this session; schema is a contract, not a discovery)
def load_real_spectra(df: "pd.DataFrame"):
    # Expected columns: spec_id, precursor_mz, adduct, mz (list[float]), intensity (list[float]); optional organism_*.
    need = {"spec_id", "precursor_mz", "adduct", "mz", "intensity"}
    missing = need - set(df.columns)
    if missing: raise ValueError(f"spectra frame lacks {sorted(missing)}; map the competition schema onto this contract first")
    for r in df.itertuples(index=False):
        SPECTRA[str(r.spec_id)] = SpectrumRec(str(r.spec_id), float(r.precursor_mz), str(r.adduct),
                                              np.asarray(r.mz, float), np.asarray(r.intensity, float))
    return len(SPECTRA)
if DATA_MODE == "real":
    _t = next(INPUT.rglob("test.parquet")); print("M1 real input:", _t, "sha256", sha256_file(_t)[:16])
else:
    print("M1 real adapter registered (not exercised in synthetic mode)")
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
SPLIT = holdout_split(DATA["pairs"]) if DATA else None
if DATA:
    rep, r = run_selftest(MODULES["M1"], *SPLIT); print(rep); print("signal:", list_percentile(r, SPLIT[1]))
""")

# =============================================================== M2 (10-13)
md(r"""
## M2 Molecular Representation (cells 10-13)
Molecule registry (InChIKey14, stereo stripped), RDKit descriptors, Morgan count fingerprints as **sparse uint16 CSR**,
and an analog-similarity feature against a *training-fold-only* molecule library (molecule-split safe: a candidate never
matches itself). Status: unparsable structure is `HARD_FAIL`, otherwise `UNKNOWN` (representation is evidence, not a verdict).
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
    name = "M2"; _names = ["mass", "logp", "tpsa", "hbd", "hba", "rings", "rotatable", "sp3", "heavy", "fp_density", "analog_sim_max", "analog_sim_top3"]
    def __init__(self): self.lib_keys, self.lib_fp = [], None
    def feature_names(self): return self._names
    def fit(self, pairs):
        if pairs.label is not None:
            self.lib_keys = sorted({k for k, l in zip(pairs.mol_key, pairs.label) if l == 1})
            self.lib_fp = fp_matrix(self.lib_keys) if self.lib_keys else None
        return self
    def transform(self, pairs, upstream=None):
        ukeys = sorted(set(pairs.mol_key.tolist())); ix = {k: i for i, k in enumerate(ukeys)}
        sims = np.zeros((len(ukeys), 2), np.float32)
        if self.lib_fp is not None and len(self.lib_keys):
            T = tanimoto_csr(fp_matrix(ukeys), self.lib_fp)
            for i, k in enumerate(ukeys):                      # a molecule is never its own analog (leak guard)
                if k in self.lib_keys: T[i, self.lib_keys.index(k)] = 0.0
            sims[:, 0] = T.max(1); sims[:, 1] = np.sort(T, 1)[:, -3:].mean(1)
        F = np.array([np.concatenate([descriptors(k), sims[ix[k]]]) for k in pairs.mol_key], np.float32)
        return make_result(self.name, F, self._names, np.zeros(len(pairs), np.int8), real_assets=(DATA_MODE == "real"))
register(M2Molecular())
""")
code(r"""
# Cell 12: M2 real-data adapter: V39-style zero-trust library (manifest + SHA-256) -> molecule registry (UNTESTED_REAL)
def load_reference_library(directory):
    require_source("own:v39_assets")
    man = verify_manifest(directory)                       # raises on any hash mismatch
    ref = pd.read_parquet(next(Path(directory).rglob("references.parquet")))
    if "smiles" not in ref.columns: raise ValueError("references.parquet needs a 'smiles' column")
    n = sum(register_molecule(s) is not None for s in ref["smiles"].astype(str).unique())
    return dict(manifest_files=len(man["files"]), registered=n)
if DATA_MODE == "real":
    _lib = next(INPUT.rglob("library_manifest.json")).parent; print(load_reference_library(_lib))
else:
    print("M2 real adapter registered (not exercised in synthetic mode)")
""")
code(r"""
# Cell 13: M2 self-test (sparse uint16 CSR check, analog leak guard)
fpm = fp_matrix(list(MOL)[:5]); assert sparse.issparse(fpm) and fpm.dtype == np.uint16
if DATA:
    rep, r = run_selftest(MODULES["M2"], *SPLIT); print(rep); print("signal:", {k: v for k, v in list_percentile(r, SPLIT[1]).items() if k.startswith("analog")})
    m2 = copy.deepcopy(MODULES["M2"]).fit(SPLIT[0]); assert not (set(m2.lib_keys) & set(SPLIT[1].truth_key.tolist())), "library contains test molecules"
""")

# =============================================================== M3 (14-17)
md(r"""
## M3 Taxonomic Intelligence (cells 14-17) = BIO1
LOTUS / NPAtlas / COCONUT-style occurrence knowledge: which taxa are known to produce which molecule, matched against the
organism of the spectrum. Features: kingdom/family/genus match, record count. **Status:** no kingdom overlap with known
producers is `SOFT_PENALTY` (biosynthetic implausibility); a molecule without records is `UNKNOWN`, never a fail.
""")
code(r"""
# Cell 15: M3 implementation
class TaxonIndex:
    def __init__(self, records): self.rec = {k: list(v) for k, v in records.items()}          # key -> [(kingdom, family, genus)]
    def lookup(self, key): return self.rec.get(key, [])
TAXON = TaxonIndex(DATA["np_records"]) if DATA else TaxonIndex({})

class M3Taxonomic(Module):
    name = "M3"; sources = ("public:lotus", "public:npatlas", "public:coconut")
    _names = ["has_records", "organism_known", "kingdom_match", "family_match", "genus_match", "log_n_records"]
    def feature_names(self): return self._names
    def transform(self, pairs, upstream=None):
        F = np.zeros((len(pairs), 6), np.float32); st = np.zeros(len(pairs), np.int8); pen = np.zeros(len(pairs), np.float32)
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            org = SPECTRA[sid].meta.get("organism"); recs = TAXON.lookup(key)
            km = fm = gm = 0.0
            if org and recs:
                km = float(any(r[0] == org[0] for r in recs)); fm = float(any(r[1] == org[1] for r in recs)); gm = float(any(r[2] == org[2] for r in recs))
            F[i] = [bool(recs), org is not None, km, fm, gm, math.log1p(len(recs))]
            if recs and org:
                if km == 0: st[i] = Status.SOFT_PENALTY; pen[i] = 1.0
                elif fm or gm: st[i] = Status.HARD_PASS
        return make_result(self.name, F, self._names, st, pen, real_assets=(DATA_MODE == "real"))
register(M3Taxonomic())
""")
code(r"""
# Cell 16: M3 real-data adapter (UNTESTED_REAL). Builds the TaxonIndex from LOTUS/NPAtlas-like tables.
def load_taxon_table(df: "pd.DataFrame", source_id="public:lotus"):
    require_source(source_id)
    need = {"smiles", "kingdom", "family", "genus"}
    if need - set(df.columns): raise ValueError(f"taxon table lacks {sorted(need - set(df.columns))}")
    rec = collections.defaultdict(list)
    for r in df.itertuples(index=False):
        k = register_molecule(str(r.smiles))
        if k: rec[k].append((r.kingdom, r.family, r.genus))
    TAXON.rec.update(rec); return len(rec)
print("M3 real adapter registered; sources gated by profile:", [s for s in M3Taxonomic.sources if PROFILE in SOURCES[s]["profiles"]])
""")
code(r"""
# Cell 17: M3 self-test
if DATA:
    rep, r = run_selftest(MODULES["M3"], *SPLIT); print(rep); print("signal:", list_percentile(r, SPLIT[1]))
""")

# =============================================================== M4 (18-21)
md(r"""
## M4 Deep Molecular Embeddings (cells 18-21)
Pluggable backends behind one interface: DreaMS / UltraMS / FPNet (gated by licence and assets) and an always-available
**baseline**: a kernel-ridge map from binned spectrum (+ neutral-loss spectrum) to the molecular fingerprint bits.
Features per backend: cosine, soft Tanimoto, bit log-likelihood between predicted and candidate fingerprint.
Status is always `UNKNOWN` (soft evidence only). The baseline is fitted on training-fold spectra only.
""")
code(r"""
# Cell 19: M4 implementation
class BackendUnavailable(RuntimeError): pass

def spec_vector(rec):
    mz, it = preprocess(rec); nb, w = CFG["embed_bins"], CFG["embed_bin_width"]; v = np.zeros(2 * nb, np.float32)
    for m, x in zip(mz, it):
        b = int(m // w)
        if b < nb: v[b] += x
        nl = int((rec.precursor_mz - m) // w)
        if 0 <= nl < nb: v[nb + nl] += x
    n = np.linalg.norm(v); return v / n if n > 0 else v

class RidgeFPBackend:
    name = "baseline_ridge"
    def fit(self, spec_ids, keys):
        X = np.stack([spec_vector(SPECTRA[s]) for s in spec_ids]); Y = np.stack([(fp_counts(k) > 0).toarray()[0] for k in keys]).astype(np.float32)
        self.X = X; self.alpha = np.linalg.solve(X @ X.T + CFG["ridge_lambda"] * np.eye(len(X)), Y - Y.mean(0)); self.mean = Y.mean(0); return self
    def predict_bits(self, spec_id):
        return np.clip(spec_vector(SPECTRA[spec_id]) @ self.X.T @ self.alpha + self.mean, 0.01, 0.99)

def load_backend(name):
    if name == "baseline_ridge": return RidgeFPBackend()
    require_source("model:" + name)                      # licence/profile gate first
    raise BackendUnavailable(f"{name}: weights/assets not attached in this session (UNTESTED_REAL)")

class M4Embeddings(Module):
    name = "M4"; sources = ("model:dreams", "model:ultrams", "model:fpnet")
    def __init__(self, backends=("baseline_ridge",)): self.backends = tuple(backends); self.fitted = {}
    def feature_names(self): return [f"{b}.{s}" for b in self.backends for s in ("cos", "soft_tani", "loglik")]
    def fit(self, pairs):
        pos = [(s, k) for s, k, l in zip(pairs.spec_id, pairs.mol_key, pairs.label) if l == 1]
        if len(pos) < 5: raise ValueError("M4 needs >= 5 training positives")
        self.fitted = {b: load_backend(b).fit([p[0] for p in pos], [p[1] for p in pos]) for b in self.backends}; return self
    def transform(self, pairs, upstream=None):
        F = np.zeros((len(pairs), 3 * len(self.backends)), np.float32); cache = {}
        for i, (sid, key) in enumerate(zip(pairs.spec_id, pairs.mol_key)):
            bits = (fp_counts(key) > 0).toarray()[0].astype(np.float32)
            for j, b in enumerate(self.backends):
                if (b, sid) not in cache: cache[(b, sid)] = self.fitted[b].predict_bits(sid)
                p = cache[(b, sid)]
                cos = float(p @ bits / (np.linalg.norm(p) * np.linalg.norm(bits) + 1e-9))
                soft = float(np.minimum(p, bits).sum() / (np.maximum(p, bits).sum() + 1e-9))
                ll = float((bits * np.log(p) + (1 - bits) * np.log(1 - p)).mean())
                F[i, 3 * j: 3 * j + 3] = [cos, soft, ll]
        return make_result(self.name, F, self.feature_names(), real_assets=False)
register(M4Embeddings())
""")
code(r"""
# Cell 20: M4 real backends: loading is gated; this session has no weights, so they report BackendUnavailable (UNTESTED_REAL)
for _b in ("dreams", "ultrams", "fpnet"):
    try: load_backend(_b)
    except BackendUnavailable as e: print("M4 backend not available:", e)
    except PermissionError as e: print("M4 backend blocked by profile:", e)
""")
code(r"""
# Cell 21: M4 self-test
if DATA:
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
and protonation-state plausibility for the observed adduct (basic/acidic sites). **MMFF energies are a proxy, not Gibbs energies**;
a GFN2-xTB hook is used only if an `xtb` binary exists, otherwise quantum/Gibbs terms stay `UNKNOWN`.
**Status:** adduct not plausible for the structure is `SOFT_PENALTY`; conformer generation failure is `UNKNOWN`.
""")
code(r"""
# Cell 27: M6 implementation
XTB = shutil.which("xtb")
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
        return make_result(self.name, F, self._names, st, pen, xtb_available=bool(XTB), real_assets=False)
register(M6Thermo3D())
""")
code(r"""
# Cell 28: M6 quantum hook. Without an xtb binary the quantum/Gibbs dimension stays UNKNOWN (declared, not faked).
QUANTUM_AVAILABLE = bool(XTB)
def quantum_descriptors(key):
    if not QUANTUM_AVAILABLE: return None                # M7 maps None -> Status.UNKNOWN
    raise NotImplementedError("xtb integration: write xyz from the lowest MMFF conformer, run `xtb --gfn 2 --alpb water`, parse energy/gap")
print("xtb binary:", XTB or "absent -> quantum constraints are UNKNOWN")
""")
code(r"""
# Cell 29: M6 self-test
if DATA:
    rep, r = run_selftest(MODULES["M6"], *SPLIT); print(rep); print("signal:", {k: v for k, v in list_percentile(r, SPLIT[1]).items() if k in ("adduct_ok", "conf_entropy", "mmff_spread")})
""")
