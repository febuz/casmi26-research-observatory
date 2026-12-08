# Cells 1-5 (platform) and 6-13 (M1, M2). Each entry: (kind, source)
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# ---------------------------------------------------------------- 1
md(r"""
# CASMI26 unified architecture: M1-M9 + BIO lane (60 cells)

One notebook, nine separately testable model domains, one candidate-generation and ranking architecture.

| Cells | Block |
|---|---|
| 1-5 | Platform, configuration, data contracts, source/licence gate |
| 6-29 | M1 Spectral, M2 Molecular, M3 Taxonomic, M4 Embeddings, M5 Fragmentation, M6 Thermo/3D (4 cells each) |
| 30-37 | M7 constraint-driven generative engine |
| 38-45 | M8, M9: **slots, not yet defined by the owner** (see below) |
| 46-49 | Cross-module integration (BIO lane, feature matrix, status aggregation) |
| 50-53 | Atlas Fusion / LambdaRank |
| 54-55 | GPU batching and memory management |
| 56-58 | Independent validation and ablation |
| 59-60 | MLflow, submission, audit |

## Two lines that must stay separate until they meet in the ranker
* **Computational MS/MS line** (M1-M7): spectra, fingerprints, embeddings, fragmentation, thermodynamics, generation.
* **Biological line** (`BIO1`-`BIO5`): taxonomy, enzyme orthology, AlphaFold, metabolic networks, cross-scale mapping.
  The older M1-M5 biological numbering is kept as `BIO1`-`BIO5` so it cannot collide with M1-M5 above.
  `BIO1` is an alias of M3 (same index, no duplicate columns). In the uploaded V39 code the active flag pattern is `BIO5-11100`
  (BIO1, BIO2, BIO3 on; BIO4, BIO5 off). That reading of the pattern is an inference.

## M8 and M9
Their definition was **not** found in the uploaded notebooks or the repositories. They are registered as `PendingModule` slots:
zero feature columns, status `UNKNOWN`, provably neutral for the ranking. `define_module()` swaps in a real implementation
(cell 44). A *provisional* spectral-library adapter (assumption: M8 might be GNPS-style library search) exists but is **disabled** by default.

## Build profiles (provenance and licences)
* `own_only`: only own, zero-trust assets. Any third-party source raises `PermissionError`.
* `trackb_public`: additionally allows the third-party Track B stack, **consumed as outputs** of the verbatim public notebooks
  (V66AG lineage, STRAT, analog fusion, MassGuard, neural rank-1 swap). Their code is not copied here. Several components are
  CC BY-NC-SA 4.0 / NC; per the Track B notebook the sanpier stack may be used in 1 of the 2 final submissions.

## Honesty rules
* Without Kaggle inputs the notebook runs in `synthetic` mode. Synthetic numbers are plumbing checks, **never CASMI scores**.
* The 0.70+ target is an experimental goal. Cell 58 reports it as `NOT_PROVEN` unless real held-out data support it.
* Modules whose real assets were not available in this session are marked `UNTESTED_REAL` in the audit.
""")

# ---------------------------------------------------------------- 2
code(r"""
# Cell 2: configuration, profile and data mode
import os, sys, json, hashlib, time, math, random, warnings, copy, enum, itertools, collections, re, shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable
import numpy as np, pandas as pd
from scipy import sparse

PROFILE = os.environ.get("CASMI_PROFILE", "own_only")          # own_only | trackb_public
assert PROFILE in ("own_only", "trackb_public"), PROFILE
ON_KAGGLE = Path("/kaggle/input").exists()
DATA_MODE = os.environ.get("CASMI_DATA_MODE", "real" if ON_KAGGLE else "synthetic")
assert DATA_MODE in ("real", "synthetic")
SEED = 26
random.seed(SEED); np.random.seed(SEED)
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working" if ON_KAGGLE else "./casmi_work")); WORK.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")

CFG = dict(
    ppm_tol=10.0, ppm_hard=20.0, frag_ppm=20.0, topn_peaks=50, min_rel_int=0.005,
    fp_bits=2048, fp_radius=2, n_conf=5, ridge_lambda=1.0, embed_bins=500, embed_bin_width=2.0,
    neutral_losses={"H2O": 18.010565, "NH3": 17.026549, "CO": 27.994915, "CO2": 43.989830,
                    "CH3OH": 32.026215, "HCOOH": 46.005479, "C6H10O5": 162.052824},
    soft_penalty_weight=1.0, primary_metric="mrr25", target_score=0.70,
    enable_provisional_m8=False, use_trackb=False, trackb_dir=None, bio_flags="11100",
    cv_folds=4, inner_folds=3, pinned_rdkit="2026.03.3",
)
try:
    import rdkit
    from rdkit import Chem, RDLogger, DataStructs
    from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator, AllChem
    RDLogger.DisableLog("rdApp.*")
    HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False
if DATA_MODE == "real":
    assert HAVE_RDKIT and rdkit.__version__ == CFG["pinned_rdkit"], "real mode needs pinned RDKit " + CFG["pinned_rdkit"]
elif HAVE_RDKIT and rdkit.__version__ != CFG["pinned_rdkit"]:
    warnings.warn(f"RDKit {rdkit.__version__} != pinned {CFG['pinned_rdkit']} (allowed in synthetic mode only)")
print(json.dumps(dict(profile=PROFILE, data_mode=DATA_MODE, rdkit=getattr(rdkit, "__version__", None), work=str(WORK))))
""")

# ---------------------------------------------------------------- 3
code(r"""
# Cell 3: data contracts shared by every module
class Status(enum.IntEnum):
    UNKNOWN = 0; HARD_PASS = 1; SOFT_PENALTY = 2; HARD_FAIL = 3

def combine_status(stack):
    # stack: (n_sources, P). Worst wins: HARD_FAIL > SOFT_PENALTY > HARD_PASS > UNKNOWN (UNKNOWN never fails a candidate).
    s = np.atleast_2d(np.asarray(stack)); out = np.zeros(s.shape[1], np.int8)
    for st in (Status.HARD_PASS, Status.SOFT_PENALTY, Status.HARD_FAIL):
        out[(s == int(st)).any(0)] = int(st)
    return out

@dataclass
class SpectrumRec:
    spec_id: str; precursor_mz: float; adduct: str; mz: np.ndarray; inten: np.ndarray
    meta: dict = field(default_factory=dict)          # e.g. {"organism": (kingdom, family, genus)}

@dataclass
class PairTable:
    # One row per (spectrum, candidate). truth_key/label exist only for training data.
    spec_id: np.ndarray; mol_key: np.ndarray
    label: Optional[np.ndarray] = None; truth_key: Optional[np.ndarray] = None
    def __len__(self): return len(self.spec_id)
    def take(self, idx):
        idx = np.asarray(idx)
        g = lambda a: None if a is None else a[idx]
        return PairTable(g(self.spec_id), g(self.mol_key), g(self.label), g(self.truth_key))
    def spectra(self): return list(dict.fromkeys(self.spec_id.tolist()))

@dataclass
class ModuleResult:
    module: str; X: sparse.csr_matrix; names: List[str]
    status: np.ndarray; penalty: np.ndarray; provenance: dict = field(default_factory=dict)
    def validate(self, P):
        assert self.X.shape == (P, len(self.names)), (self.module, self.X.shape, len(self.names))
        assert self.status.shape == (P,) and self.penalty.shape == (P,)
        assert np.isfinite(self.X.data).all(), self.module + ": non-finite feature"
        assert set(np.unique(self.status)).issubset({int(s) for s in Status})
        return self

def make_result(module, dense, names, status=None, penalty=None, **prov):
    dense = np.asarray(dense, np.float32).reshape(len(dense), -1)
    P = dense.shape[0]
    status = np.zeros(P, np.int8) if status is None else np.asarray(status, np.int8)
    penalty = np.zeros(P, np.float32) if penalty is None else np.asarray(penalty, np.float32)
    return ModuleResult(module, sparse.csr_matrix(dense), list(names), status, penalty, prov).validate(P)

class Module:
    name = "BASE"; sources: tuple = (); defined = True
    def fit(self, pairs): return self
    def transform(self, pairs, upstream=None): raise NotImplementedError
    def feature_names(self): raise NotImplementedError
    def ablate(self, pairs):                      # neutral result with the same column layout
        n = len(self.feature_names())
        return make_result(self.name, np.zeros((len(pairs), n)), self.feature_names(), ablated=True)

MODULES: Dict[str, Module] = {}
def register(mod: Module):
    MODULES[mod.name] = mod; return mod

# Chemistry constants and helpers shared by all modules
PROTON = 1.007276466622; H_ATOM = 1.00782503223; ELECTRON = 0.000548579909
ADDUCTS = {"[M+H]+": (PROTON, +1), "[M+Na]+": (22.98921677, +1), "[M+K]+": (38.9631579, +1),
           "[M+NH4]+": (18.033823, +1), "[M-H]-": (-PROTON, -1), "[M+Cl]-": (34.969402 + ELECTRON, -1)}
def neutral_mass(precursor_mz, adduct): return precursor_mz - ADDUCTS[adduct][0]
def polarity(adduct): return ADDUCTS[adduct][1]
def ppm(a, b): return 1e6 * (a - b) / b
""")

# ---------------------------------------------------------------- 4
code(r"""
# Cell 4: source registry and licence gate. verified=False means "to be confirmed by the owner", not "known bad".
SOURCES = {
 "own:v39_assets":   dict(kind="own", profiles=("own_only", "trackb_public"), license="own (zero-trust, SHA-256 manifests)", verified=True),
 "own:synthetic":    dict(kind="own", profiles=("own_only", "trackb_public"), license="generated in this notebook", verified=True),
 "public:coconut":   dict(kind="data", profiles=("own_only", "trackb_public"), license="CC0 (source tag 'coconut_cc0_2026_11' in V39)", verified=False),
 "public:lotus":     dict(kind="data", profiles=("own_only", "trackb_public"), license="verify (believed CC0)", verified=False),
 "public:npatlas":   dict(kind="data", profiles=("own_only", "trackb_public"), license="verify (believed CC BY 4.0)", verified=False),
 "public:gnps":      dict(kind="data", profiles=("trackb_public",), license="per-library, verify before use", verified=False),
 "model:dreams":     dict(kind="model", profiles=("trackb_public",), license="verify", verified=False),
 "model:ultrams":    dict(kind="model", profiles=("trackb_public",), license="verify", verified=False),
 "model:fpnet":      dict(kind="model", profiles=("trackb_public",), license="verify", verified=False),
 "model:iceberg_glacier": dict(kind="model", profiles=("trackb_public",), license="verify (used as public inputs in Track B)", verified=False),
 "thirdparty:trackb_v66ag_stack": dict(kind="code-output", profiles=("trackb_public",),
        license="mixed; several components CC BY-NC-SA 4.0 / NC (see Track B source registry)", verified=True,
        note="sanpier stack allowed in 1 of 2 final submissions (owner exception 07-12)"),
}
USED_SOURCES: set = set()
def require_source(sid):
    s = SOURCES[sid]
    if PROFILE not in s["profiles"]:
        raise PermissionError(f"source {sid!r} ({s['license']}) is not allowed in profile {PROFILE!r}")
    USED_SOURCES.add(sid); return s

def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()

def verify_manifest(directory, manifest_name="library_manifest.json"):
    # Same idea as the V39 zero-trust blocks: every file listed in the manifest must hash to its recorded sha256.
    d = Path(directory); man = json.loads((d / manifest_name).read_text())
    for name, item in man["files"].items():
        assert sha256_file(d / name) == item["sha256"], f"hash mismatch: {d / name}"
    return man

require_source("own:synthetic" if DATA_MODE == "synthetic" else "own:v39_assets")
print("allowed sources:", sorted(k for k, v in SOURCES.items() if PROFILE in v["profiles"]))
""")

# ---------------------------------------------------------------- 5
code(r"""
# Cell 5: chemistry utilities, module test harness, synthetic data (isomer families, so mass alone cannot solve a list)
assert HAVE_RDKIT, "RDKit is required"
MOL: Dict[str, dict] = {}                      # molecule registry: key (InChIKey14, stereo stripped) -> record
def _mol(smiles):
    m = Chem.MolFromSmiles(smiles)
    return m
def register_molecule(smiles):
    m = _mol(smiles)
    if m is None: return None
    Chem.RemoveStereochemistry(m)
    ik = Chem.MolToInchiKey(m)
    if not ik: return None
    k = ik[:14]
    if k not in MOL:
        MOL[k] = dict(key=k, smiles=Chem.MolToSmiles(m), mol=m, formula=rdMolDescriptors.CalcMolFormula(m), mass=Descriptors.ExactMolWt(m))
    return k

_FRAG_CACHE: Dict[str, np.ndarray] = {}
def frag_ions(key, pol):
    # Heuristic single-bond-cleavage fragment ions (acyclic bonds). A cheap baseline, not a CFM-ID/ICEBERG replacement.
    ck = f"{key}|{pol}"
    if ck in _FRAG_CACHE: return _FRAG_CACHE[ck]
    m = MOL[key]["mol"]; masses = set()
    for b in m.GetBonds():
        if b.IsInRing(): continue
        em = Chem.RWMol(m); em.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        try:
            for f in Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True):
                masses.add(round(Descriptors.ExactMolWt(f), 5))
        except Exception:
            continue
    offs = (PROTON, -(H_ATOM + ELECTRON), -ELECTRON) if pol > 0 else (-PROTON, ELECTRON)
    arr = np.unique(np.array([f + o for f in masses for o in offs if f + o > 20.0]))
    _FRAG_CACHE[ck] = arr; return arr

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=CFG["fp_radius"], fpSize=CFG["fp_bits"])
_FP_CACHE: Dict[str, sparse.csr_matrix] = {}
def fp_counts(key):
    if key not in _FP_CACHE:
        a = _FP_GEN.GetCountFingerprintAsNumPy(MOL[key]["mol"]).astype(np.uint16)
        _FP_CACHE[key] = sparse.csr_matrix(a.reshape(1, -1))
    return _FP_CACHE[key]
def fp_matrix(keys): return sparse.vstack([fp_counts(k) for k in keys]).tocsr()
def tanimoto_csr(A, B):
    # binary Tanimoto between rows of two CSR matrices -> dense (nA, nB)
    A = (A > 0).astype(np.float32); B = (B > 0).astype(np.float32)
    inter = (A @ B.T).toarray(); na = np.asarray(A.sum(1)); nb = np.asarray(B.sum(1)).T
    return inter / np.maximum(na + nb - inter, 1e-9)

# ---- generic module self-test: shape, finiteness, determinism, ablation layout
SELFTESTS: Dict[str, dict] = {}
def run_selftest(mod, fit_pairs, test_pairs, upstream=None):
    mod = copy.deepcopy(mod).fit(fit_pairs)
    r1 = mod.transform(test_pairs, upstream); r2 = mod.transform(test_pairs, upstream)
    r1.validate(len(test_pairs))
    assert (r1.X != r2.X).nnz == 0, mod.name + ": non-deterministic transform"
    ab = mod.ablate(test_pairs); ab.validate(len(test_pairs)); assert ab.names == r1.names, "ablate layout differs"
    assert abs(ab.X).sum() == 0
    rep = dict(module=mod.name, n_features=len(r1.names), nnz_frac=round(r1.X.nnz / max(1, r1.X.shape[0] * max(1, r1.X.shape[1])), 3),
               status_counts={Status(k).name: int(v) for k, v in zip(*np.unique(r1.status, return_counts=True))},
               real_assets=r1.provenance.get("real_assets", False))
    SELFTESTS[mod.name] = rep; return rep, r1

# ---- synthetic data
SYN_FAMILIES = {
 "C9H10O2":  ["CC(=O)Oc1ccccc1C", "COC(=O)Cc1ccccc1", "CCC(=O)c1ccccc1O", "C=CCOc1ccccc1O", "COc1cc(C=C)ccc1O", "CC(O)C(=O)c1ccccc1"],
 "C10H12O2": ["C=CCc1ccc(O)c(OC)c1", "CC=Cc1ccc(O)c(OC)c1", "CC(=O)Oc1ccc(C)cc1C", "COC(=O)Cc1ccccc1C", "CC(C)C(=O)c1ccccc1O", "CCC(=O)c1ccc(OC)cc1"],
 "C15H10O5": ["O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
              "O=C1C(=Cc2ccc(O)cc2)Oc2cc(O)cc(O)c12", "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O"],
 "C15H10O6": ["O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
              "O=c1c(-c2ccc(O)c(O)c2)coc2cc(O)cc(O)c12", "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(O)c(O)c12"],
 "C7H8O2":   ["COc1ccccc1O", "Oc1ccc(CO)cc1", "Cc1ccc(O)c(O)c1", "OCc1ccccc1O", "Cc1cc(O)cc(O)c1", "COc1ccc(O)cc1"],
 "C10H14O":  ["Cc1ccc(C(C)C)c(O)c1", "Cc1ccc(C(C)C)cc1O", "CC(C)(C)c1ccc(O)cc1", "CCCCc1ccc(O)cc1", "CC(C)Cc1ccc(O)cc1", "CCc1ccc(O)c(C)c1C"],
}
TAXA = {"Plantae": {"Fabaceae": ["Glycine", "Trifolium"], "Lamiaceae": ["Thymus", "Salvia"]},
        "Fungi": {"Aspergillaceae": ["Aspergillus", "Penicillium"]}, "Bacteria": {"Streptomycetaceae": ["Streptomyces"]}}
LINEAGES = [(k, f, g) for k, fs in TAXA.items() for f, gs in fs.items() for g in gs]

def build_synthetic(seed=SEED, spectra_per_mol=2, n_off_formula=3):
    rng = np.random.default_rng(seed)
    fam_keys = {fam: [k for k in (register_molecule(s) for s in sm) if k] for fam, sm in SYN_FAMILIES.items()}
    all_keys = [k for v in fam_keys.values() for k in v]
    np_records = {}                                              # key -> list of lineages (the taxonomic knowledge base)
    for k in all_keys:
        if rng.random() < 0.8: np_records[k] = [LINEAGES[i] for i in rng.choice(len(LINEAGES), size=rng.integers(1, 3), replace=False)]
    spectra, rows = [], []
    for fam, keys in fam_keys.items():
        for truth in keys:
            for r in range(spectra_per_mol):
                sid = f"S{len(spectra):04d}"; ad = "[M+H]+" if rng.random() < 0.75 else "[M-H]-"; pol = polarity(ad)
                nm = MOL[truth]["mass"]; prec = (nm + ADDUCTS[ad][0]) * (1 + rng.normal(0, 1.5e-6))
                fr = frag_ions(truth, pol); k = min(len(fr), 6)
                mz = list(rng.choice(fr, size=k, replace=False)) if k else []
                it = list(rng.uniform(0.15, 1.0, size=len(mz)))
                for nl in rng.choice(list(CFG["neutral_losses"].values()), size=rng.integers(0, 3), replace=False):
                    mz.append(prec - nl); it.append(rng.uniform(0.2, 0.9))
                mz += list(rng.uniform(50, prec, size=8)); it += list(rng.uniform(0.01, 0.2, size=8))
                mz.append(prec); it.append(1.0)
                mz = np.array(mz) * (1 + rng.normal(0, 2e-6, size=len(mz))); it = np.array(it)
                o = np.argsort(mz); org = np_records[truth][0] if (truth in np_records and rng.random() < 0.75) else LINEAGES[rng.integers(len(LINEAGES))]
                spectra.append(SpectrumRec(sid, float(prec), ad, mz[o], it[o], dict(organism=org)))
                others = [k2 for k2 in all_keys if k2 not in keys]
                cands = list(keys) + list(rng.choice(others, size=n_off_formula, replace=False))
                for c in cands: rows.append((sid, c, int(c == truth), truth))
    df = pd.DataFrame(rows, columns=["spec_id", "mol_key", "label", "truth_key"])
    pairs = PairTable(df.spec_id.values.astype(object), df.mol_key.values.astype(object), df.label.values, df.truth_key.values.astype(object))
    return dict(spectra={s.spec_id: s for s in spectra}, pairs=pairs, np_records=np_records)

if DATA_MODE == "synthetic":
    DATA = build_synthetic()
else:
    DATA = None   # real mode: load competition inputs in the per-module real-data adapters
if DATA:
    print(f"synthetic: {len(DATA['spectra'])} spectra, {len(DATA['pairs'])} pairs, {len(MOL)} molecules  [SYNTHETIC, not CASMI data]")
""")
